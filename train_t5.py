# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch>=2.5",
#     "transformers>=5.0,<6",
#     "accelerate>=1.0",
#     "sentencepiece",
#     "huggingface_hub>=1.0",
# ]
# ///
"""Fine-tune T5-family models (Flan-T5, LongT5) on an Apple-silicon Mac (MPS), an NVIDIA GPU
(e.g. Colab T4, see colab_train.ipynb) or CPU, and push to the Hub.

The JSONL comes from t5_rewrite_template.py ({"input_text", "target_text"} per line).
The placeholder tokens from that template ([NL], [DISC], [CIT1..20], [CARD1..5]) are
added to the tokenizer here, and t5_rewrite_template.py is uploaded with the model so
inference can use the same build_input()/unmask().

Run (uv installs the dependencies on first run):
    uv run train_t5.py --data t5_train_V2.jsonl          # flan-t5-base -> <you>/flan-t5-base-compliance-rewriter
    uv run train_t5.py --data t5_train_V2.jsonl --model google/long-t5-local-base
    uv run train_t5.py --data t5_train_V2.jsonl --model google/long-t5-local-base --batch-size 2 --grad-accum 8
    uv run train_t5.py --no-push                         # train only
    uv run train_t5.py --model google/flan-t5-small --max-steps 20 --no-push   # smoke test
Outputs go to outputs/<base model>-compliance-rewriter/ and the Hub repo of the same name, so
runs on different base models don't overwrite each other (override with --output-dir /
--hub-model-id, e.g. --hub-model-id t5-compliance-rewriter to update the earlier repo).

Sequence lengths: by default --max-source-len/--max-target-len fit the longest example in the
data (rounded up to a multiple of 64), capped at the model's context: 512 for T5/Flan-T5 and
4096 for LongT5 (local attention). Longer examples are truncated with a warning. For inputs of
several thousand tokens use --batch-size 1 --grad-accum 16 (plus --gradient-checkpointing on CUDA).
Log in once beforehand with:  uv run --with huggingface_hub hf auth login
(on Colab, store the token as the HF_TOKEN secret instead).
If it hits an out-of-memory error: halve --batch-size and double --grad-accum. On CUDA/CPU you
can also add --gradient-checkpointing; on MPS it gives wrong gradients and is refused. On a Mac, close other memory-heavy apps; GPU memory is shared system RAM.

Precision (--precision auto): bf16 on GPUs that support it (A100, L4, ...); fp16 on older NVIDIA
GPUs such as the T4 for Flan-T5/T5, with the feed-forward output layers kept in fp32 (plain fp16
overflows); fp32 for LongT5 on those GPUs (its attention mask overflows in fp16); fp32 on MPS/CPU.
"""
import argparse
import json
import math
import os
import random
import re
import sys
import types
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # CPU fallback for any op MPS lacks
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# By default the MPS allocator may grow to 1.7x the GPU's recommended working set, which on
# a 24 GB Mac means heavy swapping (a 1-hour run turns into a day). Cap it at the
# recommended size so a too-large batch fails with an out-of-memory error instead.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.0")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.8")

import torch
from huggingface_hub import HfApi
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    set_seed,
)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t5_rewrite_template as tpl  # noqa: E402

_PH = re.compile(r"\[(?:CIT\d+|CARD\d+|DISC)\]")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE / "t5_train.jsonl"))
    ap.add_argument("--model", default="google/flan-t5-base",
                    help="base checkpoint: google/flan-t5-small/base/large, google/long-t5-local-base, "
                         "google/long-t5-tglobal-base, ...")
    ap.add_argument("--output-dir", help="default: outputs/<base model>-compliance-rewriter")
    ap.add_argument("--hub-model-id",
                    help="repo name, or 'user/name'; a bare name goes under your account. "
                         "Default: <base model>-compliance-rewriter")
    ap.add_argument("--public", action="store_true", help="make the Hub repo public (default private)")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--epochs", type=float, default=8)
    ap.add_argument("--max-steps", type=int, default=-1, help="overrides --epochs when > 0")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-source-len", type=int, help="default: fit the data, capped at the model's context")
    ap.add_argument("--max-target-len", type=int, help="default: fit the data, capped at 1024")
    ap.add_argument("--eval-ratio", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=3, help="early-stopping patience in evals")
    ap.add_argument("--gradient-checkpointing", action="store_true", help="less memory, slower")
    ap.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto",
                    help="auto: bf16 if the GPU supports it, else fp16 on CUDA for T5/Flan-T5, else fp32")
    ap.add_argument("--num-beams", type=int, default=4, help="beam size for the final evaluation")
    ap.add_argument("--skip-generate-eval", action="store_true")
    ap.add_argument("--seed", type=int, default=13)
    return ap.parse_args()


def model_context(config):
    """Input length the base model was pretrained for."""
    if config.model_type == "longt5":
        return 16384 if getattr(config, "encoder_attention_type", "") == "transient-global" else 4096
    return 512


def fit_length(lengths, requested, cap, name):
    """--max-*-len if given, else the longest example rounded up to 64, capped at `cap`."""
    if requested:
        return requested
    need = -(-max(lengths) // 64) * 64
    if need > cap:
        n = sum(l > cap for l in lengths)
        print(f"WARNING: {n} examples are longer than the {cap}-token {name} limit and will be truncated")
    return min(need, cap)


def fix_decoder_scaling(model):
    """LongT5 checkpoints compute logits through the shared embedding (lm_head == shared), which
    needs decoder outputs scaled by d_model**-0.5. Their config says tie_word_embeddings=false,
    and transformers v5 turns that into scale_decoder_outputs=False while still tying lm_head,
    so the logits come out ~28x too large (loss ~480 instead of ~18 before training). A tied
    head always needs the scaling; the fixed config is saved with the model."""
    cfg = model.config
    tied = model.get_output_embeddings().weight is model.get_input_embeddings().weight
    if tied and getattr(cfg, "scale_decoder_outputs", True) is False:
        cfg.scale_decoder_outputs = True
        print("note: lm_head is tied to the input embeddings; enabled decoder output scaling")


def native_bf16(device):
    """bf16 in hardware: NVIDIA Ampere (compute capability 8.x) or newer. torch.cuda.is_bf16_supported()
    also returns True on a T4 (7.5), where bf16 is only emulated and slow."""
    return device == "cuda" and torch.cuda.get_device_capability()[0] >= 8


def pick_precision(requested, device, config):
    if requested != "auto":
        if requested == "bf16" and device == "cuda" and not native_bf16(device):
            sys.exit("this GPU has no native bf16 (needs Ampere or newer); use --precision fp16 (T5/Flan-T5) or fp32")
        if requested == "fp16" and config.model_type == "longt5":
            sys.exit("LongT5 overflows in fp16 (its attention mask uses -1e10, which becomes -inf "
                     "and turns padded rows into NaN); use --precision fp32 or bf16")
        return requested
    if device != "cuda":
        return "fp32"
    if native_bf16(device):
        return "bf16"
    return "fp32" if config.model_type == "longt5" else "fp16"


def keep_ffn_output_fp32(model):
    """Run every feed-forward output projection (DenseReluDense.wo) in fp32 under fp16 autocast.
    Flan-T5 was pretrained in bf16 and its FFN outputs reach ~4e5, far beyond fp16's 65504, so
    plain fp16 gives NaN on every batch; with these layers in fp32 the rest can stay in fp16.
    The residual stream stays fp32 under autocast (T5LayerNorm returns fp32 for fp32 weights)."""
    def fp32_forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return torch.nn.functional.linear(x.float(), self.weight, self.bias)
    n = 0
    for name, module in model.named_modules():
        if name.endswith("DenseReluDense.wo"):
            module.forward = types.MethodType(fp32_forward, module)
            n += 1
    return n


class StopOnNonFiniteLoss(TrainerCallback):
    """Stop instead of training on through NaN/inf losses (mixed precision gone wrong)."""
    def on_log(self, args, state, control, logs=None, **kwargs):
        loss = (logs or {}).get("loss")
        if loss is not None and not math.isfinite(loss):
            print(f"\nERROR: training loss is {loss} at step {state.global_step}; "
                  f"rerun with --precision fp32", flush=True)
            control.should_training_stop = True
            state.stopped_non_finite = True


def load_split(path, eval_ratio, seed):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r.get("input_text") and r.get("target_text")]
    random.Random(seed).shuffle(rows)
    n_eval = max(1, int(len(rows) * eval_ratio))
    return rows[n_eval:], rows[:n_eval]


def detect_instruction(rows):
    """Which instruction size the JSONL was built with (longest prefix match)."""
    for name, text in sorted(tpl.INSTRUCTIONS.items(), key=lambda kv: -len(kv[1])):
        if all(r["input_text"].startswith(text + " ") for r in rows):
            return name
    return "unknown"


class Seq2SeqData(torch.utils.data.Dataset):
    def __init__(self, rows, tok, max_src, max_tgt):
        self.items, self.truncated = [], 0
        for r in rows:
            src = tok(r["input_text"], truncation=False)["input_ids"]
            tgt = tok(text_target=r["target_text"], truncation=False)["input_ids"]
            if len(src) > max_src or len(tgt) > max_tgt:
                self.truncated += 1
                src = src[: max_src - 1] + [tok.eos_token_id] if len(src) > max_src else src
                tgt = tgt[: max_tgt - 1] + [tok.eos_token_id] if len(tgt) > max_tgt else tgt
            self.items.append({"input_ids": src, "attention_mask": [1] * len(src), "labels": tgt})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def seq2seq_loss(outputs, labels, num_items_in_batch=None):
    """Token-level cross-entropy normalised by the target tokens in the whole accumulated batch.

    transformers v5 sees that T5.forward accepts **kwargs and assumes the model already
    divides its loss for gradient accumulation, but T5 returns a plain per-batch mean, so
    gradients and the logged loss would be grad_accum times too large. Supplying the loss
    here makes the scaling correct (and every target token weighs the same)."""
    logits = outputs.logits
    loss = torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100, reduction="sum")
    n = num_items_in_batch if num_items_in_batch is not None else labels.ne(-100).sum()
    return loss / n


@torch.no_grad()
def generation_eval(model, tok, rows, max_src, max_tgt, num_beams, batch_size=8):
    """Exact match and marker preservation ([CIT]/[CARD]/[DISC] set matches the gold) on held-out rows."""
    model.eval()
    device = model.device
    preds = []
    for i in range(0, len(rows), batch_size):
        batch = [r["input_text"] for r in rows[i : i + batch_size]]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_src).to(device)
        out = model.generate(**enc, max_new_tokens=max_tgt, num_beams=num_beams)
        preds += tok.batch_decode(out, skip_special_tokens=True)
    norm = lambda s: " ".join(s.split())
    exact = sum(norm(p) == norm(r["target_text"]) for p, r in zip(preds, rows)) / len(rows)
    markers = sum(set(_PH.findall(p)) == set(_PH.findall(r["target_text"])) for p, r in zip(preds, rows)) / len(rows)
    samples = [{"input": r["input_text"][-400:], "target": r["target_text"], "prediction": p}
               for p, r in list(zip(preds, rows))[:5]]
    return {"exact_match": round(exact, 4), "marker_match": round(markers, 4), "n": len(rows)}, samples


MODEL_CARD = """---
base_model: {base}
library_name: transformers
pipeline_tag: text2text-generation
tags: [t5, text2text-generation, rewriting, compliance]
---

# {repo}

`{base}` fine-tuned to rewrite bank-assistant responses into factual, advice-free text
(RG 244 / RG 255). Trained on {n_train} pairs, evaluated on {n_eval} held-out pairs.

- Instruction size used in training: **`{instruction}`** (use the same at inference)
- Epochs: {epochs}, learning rate {lr}, effective batch size {eff_bs}
- Held-out eval loss: {eval_loss}
- Held-out generation metrics (beam {beams}): {gen_metrics}

## Usage

The input must be built with the same template and masking as training.
`t5_rewrite_template.py` is included in this repo.

```python
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import importlib.util

repo = "{repo}"
spec = importlib.util.spec_from_file_location("tpl", hf_hub_download(repo, "t5_rewrite_template.py"))
tpl = importlib.util.module_from_spec(spec); spec.loader.exec_module(tpl)

tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSeq2SeqLM.from_pretrained(repo)

response = "You should open the Everyday account today, it's the best option for you. ^A1F3^"
text, mapping = tpl.build_input(response, question=None, instruction="{instruction}")
ids = tok(text, return_tensors="pt", truncation=True, max_length={max_src})
out = model.generate(**ids, max_new_tokens={max_tgt}, num_beams={beams})
print(tpl.unmask(tok.decode(out[0], skip_special_tokens=True), mapping))
```
"""


def main():
    a = parse_args()
    set_seed(a.seed)
    run_name = f"{a.model.rstrip('/').split('/')[-1]}-compliance-rewriter"
    a.output_dir = a.output_dir or str(HERE / "outputs" / run_name)
    a.hub_model_id = a.hub_model_id or run_name
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    gpu = f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""
    print(f"device: {device}{gpu}  torch {torch.__version__}")
    if device == "mps" and a.gradient_checkpointing:
        # Measured with torch 2.15: on MPS the recomputed forward pass draws different dropout
        # masks, so gradients are ~65% off (exact on CPU). The LongT5 runs with it trained far
        # worse (held-out loss 1.89 after 10 epochs vs 0.43 after 5 on CUDA).
        sys.exit("--gradient-checkpointing gives wrong gradients on MPS (dropout masks differ in the "
                 "recomputed pass). Use a smaller batch instead, e.g. --batch-size 2 --grad-accum 8.")

    # Create the Hub repo before training, so a missing login or a token without write
    # access fails now rather than after hours of training.
    repo_id = None
    if not a.no_push:
        api = HfApi()
        try:
            user = api.whoami()["name"]
        except Exception as e:
            sys.exit(f"Not logged in to Hugging Face ({e}). Run: uv run --with huggingface_hub hf auth login "
                     f"(or set the HF_TOKEN environment variable / Colab secret)")
        repo_id = a.hub_model_id if "/" in a.hub_model_id else f"{user}/{a.hub_model_id}"
        try:
            api.create_repo(repo_id, private=not a.public, exist_ok=True)
        except Exception as e:
            sys.exit(f"Cannot create or access https://huggingface.co/{repo_id} with this token: {e}\n"
                     f"Use a token with write access (huggingface.co/settings/tokens), or pass --no-push.")
        print(f"will push to https://huggingface.co/{repo_id} ({'public' if a.public else 'private'})")

    train_rows, eval_rows = load_split(a.data, a.eval_ratio, a.seed)
    instruction = detect_instruction(train_rows + eval_rows)
    # Share of inputs with a question: infer_t5.py only passes questions to models trained with them.
    # " | response: " only appears in the with-question template (the instruction can contain "response:").
    question_rate = sum(" | response: " in r["input_text"] for r in train_rows) / max(1, len(train_rows))
    print(f"{len(train_rows)} train / {len(eval_rows)} eval pairs, instruction size: {instruction}, "
          f"inputs with a question: {question_rate:.0%}")

    tok = AutoTokenizer.from_pretrained(a.model)
    # Some checkpoints (e.g. google/long-t5-*) ship only tokenizer.json with no special tokens
    # registered: padding fails and decoding leaves "<pad>"/"</s>" in the text. The tokens are
    # in the T5 vocab (ids 0, 1, 2), so register them; they are saved with the tokenizer.
    for attr, token in (("pad_token", "<pad>"), ("eos_token", "</s>"), ("unk_token", "<unk>")):
        if getattr(tok, attr) is None and tok.convert_tokens_to_ids(token) is not None:
            setattr(tok, attr, token)
    added = tok.add_tokens(tpl.ADDITIONAL_TOKENS)
    # Weights stay fp32; --precision fp16/bf16 only runs the forward/backward in mixed precision.
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model, dtype=torch.float32)
    fix_decoder_scaling(model)
    a.precision = pick_precision(a.precision, device, model.config)
    note = ""
    if a.precision == "fp16":
        note = f", {keep_ffn_output_fp32(model)} feed-forward output layers kept in fp32"
    print(f"precision: {a.precision}{note}")
    # T5 checkpoints have 32128 embedding rows for a 32100-token vocab, so the placeholders
    # take spare rows and no resize is needed. Resize only when they don't fit: in
    # transformers v5, resize_token_embeddings ties Flan-T5's untied lm_head to the input
    # embeddings, which discards the pretrained head (loss ~700 instead of ~2).
    n_rows = model.get_input_embeddings().num_embeddings
    if len(tok) > n_rows:
        was_tied = model.get_output_embeddings().weight is model.get_input_embeddings().weight
        model.resize_token_embeddings(len(tok), pad_to_multiple_of=64)
        if (model.get_output_embeddings().weight is model.get_input_embeddings().weight) != was_tied:
            sys.exit("resize_token_embeddings changed weight tying; this base model needs a manual resize")
    print(f"added {added} placeholder tokens, vocab {len(tok)}, embedding rows "
          f"{model.get_input_embeddings().num_embeddings}")

    all_rows = train_rows + eval_rows
    a.max_source_len = fit_length([len(tok(r["input_text"])["input_ids"]) for r in all_rows],
                                  a.max_source_len, model_context(model.config), "input")
    a.max_target_len = fit_length([len(tok(text_target=r["target_text"])["input_ids"]) for r in all_rows],
                                  a.max_target_len, 1024, "target")
    print(f"model: {model.config.model_type}, max input {a.max_source_len} tokens, "
          f"max target {a.max_target_len} tokens, output dir {a.output_dir}")

    train_ds = Seq2SeqData(train_rows, tok, a.max_source_len, a.max_target_len)
    eval_ds = Seq2SeqData(eval_rows, tok, a.max_source_len, a.max_target_len)
    if train_ds.truncated or eval_ds.truncated:
        print(f"WARNING: truncated {train_ds.truncated} train / {eval_ds.truncated} eval examples; "
              f"raise --max-source-len/--max-target-len")

    args = Seq2SeqTrainingArguments(
        output_dir=a.output_dir,
        num_train_epochs=a.epochs,
        max_steps=a.max_steps,
        learning_rate=a.lr,
        lr_scheduler_type="linear",
        warmup_steps=a.warmup_ratio,  # a float in [0, 1) is a ratio in transformers v5
        weight_decay=a.weight_decay,
        per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum,
        gradient_checkpointing=a.gradient_checkpointing,
        train_sampling_strategy="group_by_length",  # batches of similar length: much less padding
        # release the MPS allocator cache often (batch shapes vary); CUDA's allocator copes on its own
        torch_empty_cache_steps=10 if device == "mps" else None,
        fp16=a.precision == "fp16",
        bf16=a.precision == "bf16",
        logging_nan_inf_filter=False,  # show NaN/inf losses instead of hiding them
        eval_strategy="steps" if a.max_steps > 0 else "epoch",
        save_strategy="steps" if a.max_steps > 0 else "epoch",
        eval_steps=max(1, a.max_steps // 2) if a.max_steps > 0 else None,
        save_steps=max(1, a.max_steps // 2) if a.max_steps > 0 else None,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=10,
        dataloader_num_workers=2 if device == "cuda" else 0,
        dataloader_pin_memory=device == "cuda",
        report_to="none",
        seed=a.seed,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100, pad_to_multiple_of=64),  # few distinct shapes: less MPS fragmentation
        processing_class=tok,
        compute_loss_func=seq2seq_loss,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=a.patience), StopOnNonFiniteLoss()],
    )
    trainer.train()
    if getattr(trainer.state, "stopped_non_finite", False):
        sys.exit("stopped: non-finite training loss; nothing was saved or pushed. Rerun with --precision fp32")
    eval_metrics = trainer.evaluate()
    print(f"best eval loss: {eval_metrics['eval_loss']:.4f}")

    final_dir = Path(a.output_dir) / "final"
    trainer.save_model(str(final_dir))
    tok.save_pretrained(str(final_dir))
    (final_dir / "t5_rewrite_template.py").write_text((HERE / "t5_rewrite_template.py").read_text())

    gen_metrics = "not run"
    if not a.skip_generate_eval:
        gen_metrics, samples = generation_eval(trainer.model, tok, eval_rows, a.max_source_len,
                                               a.max_target_len, a.num_beams)
        print("generation eval:", gen_metrics)
        for s in samples[:3]:
            print("-" * 80, f"\nTARGET: {s['target']}\nPRED:   {s['prediction']}")
        (final_dir / "eval_samples.json").write_text(json.dumps(samples, indent=2, ensure_ascii=False))

    summary = {"base_model": a.model, "instruction": instruction, "eval_loss": eval_metrics["eval_loss"],
               "generation": gen_metrics, "n_train": len(train_rows), "n_eval": len(eval_rows),
               "question_rate": round(question_rate, 4),
               "args": vars(a)}
    (final_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
    (final_dir / "README.md").write_text(MODEL_CARD.format(
        base=a.model, repo=repo_id or "path/to/model", n_train=len(train_rows), n_eval=len(eval_rows),
        instruction=instruction, epochs=a.epochs if a.max_steps <= 0 else f"{a.max_steps} steps",
        lr=a.lr, eff_bs=a.batch_size * a.grad_accum, eval_loss=round(eval_metrics["eval_loss"], 4),
        beams=a.num_beams, gen_metrics=gen_metrics, max_src=a.max_source_len, max_tgt=a.max_target_len))
    print(f"saved to {final_dir}")

    if repo_id:
        try:
            api.upload_folder(repo_id=repo_id, folder_path=str(final_dir),
                              commit_message=f"Fine-tune {a.model} (eval_loss {eval_metrics['eval_loss']:.4f})")
        except Exception as e:
            sys.exit(f"Upload failed ({e}). The model is saved in {final_dir}; upload it later with:\n"
                     f"  hf upload {repo_id} {final_dir} . --private")
        print(f"pushed: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
