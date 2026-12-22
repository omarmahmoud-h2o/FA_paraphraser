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
"""Instruction-tune T5Gemma (google/t5gemma-*) as the compliance rewriter.

Same data, split, outputs and Hub push as train_t5.py, so results compare with the Flan-T5
releases: the JSONL from t5_rewrite_template.py, 5% held out with seed 13 (the same 181 pairs
as data-v3/v3.1/v3.2), outputs/<base model>-compliance-rewriter/final with training_summary.json,
eval_samples.json and a copy of t5_rewrite_template.py.

Instruction tuning. Each example's input_text (instruction + response, exactly as built by
t5_rewrite_template.py) is the user turn of the model's chat template, so the encoder sees
    <start_of_turn>user\\n{instruction} response: {response}<end_of_turn>\\n<start_of_turn>model\\n
and the decoder learns to answer with the rewrite: labels are the target tokens + <eos>, and the
decoder starts from <bos> (config.decoder.bos_token_id), as in the -it checkpoints. Use an -it
checkpoint (google/t5gemma-s-s-prefixlm-it, -ul2-it); a checkpoint without a chat template
(the pretrained ones) gets the plain input_text (--prompt-format plain).

Differences from Flan-T5, all recorded in training_summary.json so inference can match:
  - Unmasked data (recommended): a JSONL built with t5_rewrite_template.py --no-mask (instruction
    concise_v2_raw) keeps ^ID^ citations, <card> blocks, <PROD_DISCLAIMER> and newlines exactly as
    written; Gemma's tokenizer has all of them. Detected from the data ("masking": "none").
  - Masked data (the Flan-T5 JSONLs): the [NL] placeholders in the response and target become real
    newlines (--keep-nl to keep [NL]); the instruction is left as written, so its own mention of
    "[NL]" survives ("nl_scope": "response"). [CIT1..20], [CARD1..5], [DISC] stay as plain text.
  - No tokens are added, so the 256k-row embeddings and the tied output layer are left as they are.
  - Length: T5Gemma is not limited to 512 input tokens, so by default the whole input fits
    (the longest example rounded up to 64, capped at --max-context, default 2048).
  - Attention is eager: T5Gemma has no SDPA kernel (attention softcapping), and Gemma 2 models
    are trained with eager attention.
  - Precision (--precision auto): bf16 on Ampere or newer GPUs (A100, L4, ...); fp32 elsewhere,
    including the Kaggle/Colab T4 and P100: Gemma models overflow in fp16.

Access: the T5Gemma repos are gated. Accept the Gemma licence on the model page with the Hugging
Face account whose token you use (approval is immediate), then log in:
    uv run --with huggingface_hub hf auth login      (or set HF_TOKEN, e.g. a Kaggle/Colab secret)

Run:
    uv run train_t5gemma.py --data t5_train_V3_concise_v2.jsonl          # google/t5gemma-s-s-prefixlm-it
    uv run train_t5gemma.py --data t5_train_V3_concise_v2.jsonl --model google/t5gemma-s-s-ul2-it
    uv run train_t5gemma.py --data ... --max-steps 20 --no-push           # smoke test
Out of memory: halve --batch-size and double --grad-accum, or add --gradient-checkpointing (CUDA).
"""
import argparse
import json
import math
import os
import random
import re
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.0")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.8")
# One GPU unless launched with torchrun / accelerate launch. On a machine with several GPUs (Kaggle's
# 2x T4) the Trainer would otherwise wrap the model in nn.DataParallel: the effective batch silently
# doubles, and evaluation crashes gathering T5Gemma's outputs from the GPUs.
_ONE_GPU = "LOCAL_RANK" not in os.environ and "," in os.environ.get("CUDA_VISIBLE_DEVICES", "0,")
if _ONE_GPU:
    os.environ["CUDA_VISIBLE_DEVICES"] = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0] or "0"

import torch
from huggingface_hub import HfApi
from transformers import (
    AutoConfig,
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
_NL = re.compile(r" ?\[NL\] ?")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(HERE / "t5_train_V3_concise_v2.jsonl"))
    ap.add_argument("--model", default="google/t5gemma-s-s-prefixlm-it",
                    help="google/t5gemma-s-s-prefixlm-it, google/t5gemma-s-s-ul2-it, google/t5gemma-b-b-*-it, ...")
    ap.add_argument("--output-dir", help="default: outputs/<base model>-compliance-rewriter")
    ap.add_argument("--hub-model-id", help="repo name or 'user/name'. Default: <base model>-compliance-rewriter")
    ap.add_argument("--public", action="store_true", help="make the Hub repo public (default private)")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--prompt-format", choices=["auto", "chat", "plain"], default="auto",
                    help="auto: the chat template if the tokenizer has one (-it models), else plain")
    ap.add_argument("--keep-nl", action="store_true", help="train on [NL] placeholders instead of newlines")
    ap.add_argument("--epochs", type=float, default=10)
    ap.add_argument("--max-steps", type=int, default=-1, help="overrides --epochs when > 0")
    ap.add_argument("--lr", type=float, default=1e-4,
                    help="AdamW learning rate (default 1e-4; Flan-T5 used 3e-4)")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--dropout", type=float, default=0.1,
                    help="dropout in encoder and decoder (the checkpoints ship 0.0)")
    ap.add_argument("--max-source-len", type=int, help="default: fit the data, capped at --max-context")
    ap.add_argument("--max-target-len", type=int, help="default: fit the data, capped at 1024")
    ap.add_argument("--max-context", type=int, default=2048, help="cap for the default input length")
    ap.add_argument("--eval-ratio", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=3, help="early-stopping patience in evals")
    ap.add_argument("--gradient-checkpointing", action="store_true", help="less memory, slower (not on MPS)")
    ap.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto",
                    help="auto: bf16 on Ampere or newer GPUs, else fp32 (fp16 tends to overflow with Gemma)")
    ap.add_argument("--num-beams", type=int, default=4, help="beam size for the final evaluation")
    ap.add_argument("--skip-generate-eval", action="store_true")
    ap.add_argument("--seed", type=int, default=13)
    return ap.parse_args()


def native_bf16(device):
    """bf16 in hardware: NVIDIA Ampere (compute capability 8.x) or newer."""
    return device == "cuda" and torch.cuda.get_device_capability()[0] >= 8


def pick_precision(requested, device):
    if requested == "bf16" and device == "cuda" and not native_bf16(device):
        sys.exit("this GPU has no native bf16 (needs Ampere or newer); use --precision fp32")
    if requested == "fp16":
        print("WARNING: Gemma models tend to overflow in fp16; training stops if the loss turns NaN/inf")
    if requested != "auto":
        return requested
    return "bf16" if native_bf16(device) else "fp32"


def fit_length(lengths, requested, cap, name):
    """--max-*-len if given, else the longest example rounded up to 64, capped at `cap`."""
    if requested:
        return requested
    need = -(-max(lengths) // 64) * 64
    if need > cap:
        print(f"WARNING: {sum(l > cap for l in lengths)} examples are longer than the {cap}-token {name} "
              f"limit and will be truncated")
    return min(need, cap)


class StopOnNonFiniteLoss(TrainerCallback):
    """Stop instead of training on through NaN/inf losses."""
    def on_log(self, args, state, control, logs=None, **kwargs):
        loss = (logs or {}).get("loss")
        if loss is not None and not math.isfinite(loss):
            print(f"\nERROR: training loss is {loss} at step {state.global_step}; rerun with --precision fp32",
                  flush=True)
            control.should_training_stop = True
            state.stopped_non_finite = True


def load_split(path, eval_ratio, seed):
    """Same split as train_t5.py: same seed, same held-out pairs."""
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r.get("input_text") and r.get("target_text")]
    random.Random(seed).shuffle(rows)
    n_eval = max(1, int(len(rows) * eval_ratio))
    return rows[n_eval:], rows[:n_eval]


def detect_instruction(rows):
    """Which instruction the JSONL was built with (longest prefix match), as in train_t5.py."""
    for name, text in sorted(tpl.INSTRUCTIONS.items(), key=lambda kv: -len(kv[1])):
        if all(r["input_text"].startswith(text + " ") for r in rows):
            return name
    return "unknown"


class Prompter:
    """Turns a template input_text / target_text into model text. Saved in training_summary.json
    (prompt_format, masking, newlines, nl_scope) so inference builds the same encoder input."""

    def __init__(self, tok, prompt_format, keep_nl, masked=True, instruction_text=""):
        if prompt_format == "auto":
            prompt_format = "chat" if getattr(tok, "chat_template", None) else "plain"
        if prompt_format == "chat" and not getattr(tok, "chat_template", None):
            sys.exit("--prompt-format chat, but this tokenizer has no chat template (use an -it checkpoint)")
        self.tok, self.format, self.keep_nl = tok, prompt_format, keep_nl
        self.masked, self.prefix = masked, instruction_text + " " if instruction_text else ""
        # Targets end the model turn as the -it checkpoints do: <end_of_turn><eos>. Only in chat
        # format, and only if the tokenizer has the token (else it would become <unk>).
        eot = tok.convert_tokens_to_ids("<end_of_turn>") if prompt_format == "chat" else None
        has_eot = isinstance(eot, int) and eot != tok.unk_token_id
        self.end_ids = ([eot] if has_eot else []) + [tok.eos_token_id]

    def text(self, s):
        """Target text: [NL] placeholders become newlines (masked data); unmasked text as written."""
        return s if self.keep_nl or not self.masked else _NL.sub("\n", s)

    def source_text(self, s):
        """Like text(), but the instruction is left alone: only the response part is converted."""
        if self.prefix and s.startswith(self.prefix):
            return self.prefix + self.text(s[len(self.prefix):])
        return self.text(s)

    def source(self, input_text):
        user = self.source_text(input_text)
        if self.format == "plain":
            return user
        return self.tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                            add_generation_prompt=True)

    def source_ids(self, input_text):
        # Chat: the template's text exactly, no specials added. T5Gemma's template has no <bos> (unlike
        # Gemma 2's), so the encoder input starts at <start_of_turn>, as in the model card's
        # apply_chat_template(..., tokenize=True). Plain text gets the tokenizer's own specials.
        return self.tok(self.source(input_text), add_special_tokens=self.format == "plain")["input_ids"]

    def target_ids(self, target_text):
        # No <bos> (the decoder starts from it); end with end_ids so the model learns to stop.
        return self.tok(self.text(target_text), add_special_tokens=False)["input_ids"] + self.end_ids


class Seq2SeqData(torch.utils.data.Dataset):
    def __init__(self, rows, prompter, max_src, max_tgt):
        self.items, self.truncated = [], 0
        end = prompter.end_ids
        for r in rows:
            src, tgt = prompter.source_ids(r["input_text"]), prompter.target_ids(r["target_text"])
            if len(src) > max_src or len(tgt) > max_tgt:
                self.truncated += 1
                src = src[:max_src]
                tgt = tgt[: max_tgt - len(end)] + end if len(tgt) > max_tgt else tgt
            self.items.append({"input_ids": src, "attention_mask": [1] * len(src), "labels": tgt})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def seq2seq_loss(outputs, labels, num_items_in_batch=None):
    """Cross-entropy summed over target tokens and divided by the target tokens in the whole
    accumulated batch, computed in fp32 (as in train_t5.py)."""
    logits = outputs.logits
    loss = torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100, reduction="sum")
    n = num_items_in_batch if num_items_in_batch is not None else labels.ne(-100).sum()
    return loss / n


def stop_token_ids(tok):
    """<eos>, plus <end_of_turn> if the tokenizer has it (what the -it checkpoints end a turn with)."""
    ids = [tok.eos_token_id]
    eot = tok.convert_tokens_to_ids("<end_of_turn>")
    if isinstance(eot, int) and eot != tok.unk_token_id:
        ids.append(eot)
    return ids


@torch.no_grad()
def generation_eval(model, prompter, rows, max_src, max_tgt, num_beams, batch_size=8):
    """Exact match and marker preservation (the set of citations/cards/disclaimer matches the gold:
    placeholders for masked data, the raw ^ID^ / <card> / <PROD_DISCLAIMER> markers otherwise)."""
    tok = prompter.tok
    model.eval()
    preds = []
    for i in range(0, len(rows), batch_size):
        batch = [{"input_ids": prompter.source_ids(r["input_text"])[:max_src]} for r in rows[i : i + batch_size]]
        enc = tok.pad(batch, return_tensors="pt").to(model.device)
        out = model.generate(**enc, max_new_tokens=max_tgt, num_beams=num_beams, eos_token_id=stop_token_ids(tok))
        preds += [p.strip() for p in tok.batch_decode(out, skip_special_tokens=True)]
    norm = lambda s: " ".join(s.split())
    gold = [prompter.text(r["target_text"]) for r in rows]
    exact = sum(norm(p) == norm(g) for p, g in zip(preds, gold)) / len(rows)
    found = (lambda t: set(_PH.findall(t))) if prompter.masked else (lambda t: set(tpl._markers(t)))
    markers = sum(found(p) == found(g) for p, g in zip(preds, gold)) / len(rows)
    samples = [{"input": r["input_text"][-400:], "target": g, "prediction": p}
               for p, g, r in list(zip(preds, gold, rows))[:5]]
    return {"exact_match": round(exact, 4), "marker_match": round(markers, 4), "n": len(rows)}, samples


MODEL_CARD = """---
base_model: {base}
library_name: transformers
pipeline_tag: text2text-generation
license: gemma
tags: [t5gemma, text2text-generation, rewriting, compliance]
---

# {repo}

`{base}` instruction-tuned to rewrite bank-assistant responses into factual, advice-free text
(RG 244 / RG 255). Trained on {n_train} pairs, evaluated on {n_eval} held-out pairs.

- Instruction used in training: **`{instruction}`**; prompt format **`{prompt_format}`**;
  masking **`{masking}`**; newlines **`{newlines}`** (use the same at inference; `infer_t5.py` reads
  them from `training_summary.json`)
- Epochs: {epochs}, learning rate {lr}, effective batch size {eff_bs}, dropout {dropout}
- Held-out eval loss: {eval_loss}
- Held-out generation metrics (beam {beams}): {gen_metrics}

## Usage

The input is built with the same template as training (`t5_rewrite_template.py` is included in
this repo), then wrapped as the user turn of the chat template. Or use `infer_t5.py --model {repo}`.

```python
import importlib.util, re
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

repo = "{repo}"
spec = importlib.util.spec_from_file_location("tpl", hf_hub_download(repo, "t5_rewrite_template.py"))
tpl = importlib.util.module_from_spec(spec); spec.loader.exec_module(tpl)
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSeq2SeqLM.from_pretrained(repo, attn_implementation="eager")

response = "You should open the Everyday account today, it's the best option for you. ^A1F3^"
masked = {masked}  # False: markers and newlines stay as written
text, mapping = tpl.build_input(response, question=None, instruction="{instruction}", masked=masked)
if masked:  # [NL] placeholders in the response become newlines (the instruction is left as written)
    prefix = tpl.INSTRUCTIONS["{instruction}"] + " "
    text = prefix + re.sub(r" ?\\[NL\\] ?", "\\n", text[len(prefix):])
prompt = tok.apply_chat_template([{{"role": "user", "content": text}}], tokenize=False, add_generation_prompt=True)
ids = tok(prompt, return_tensors="pt", add_special_tokens=False)
out = model.generate(**ids, max_new_tokens={max_tgt}, num_beams={beams})
output = tok.decode(out[0], skip_special_tokens=True).strip()
print(tpl.unmask(output, mapping) if masked else output)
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
    print(f"device: {device}{gpu}  torch {torch.__version__}"
          + (f"  (GPU {os.environ['CUDA_VISIBLE_DEVICES']} only; torchrun for several)" if device == "cuda" and _ONE_GPU else ""))
    if device == "mps" and a.gradient_checkpointing:
        sys.exit("--gradient-checkpointing gives wrong gradients on MPS (dropout masks differ in the "
                 "recomputed pass). Use a smaller batch instead, e.g. --batch-size 1 --grad-accum 16.")

    # Fail now, not after hours of training, on a missing login or a read-only token.
    repo_id, api = None, HfApi()
    if not a.no_push:
        try:
            user = api.whoami()["name"]
        except Exception as e:
            sys.exit(f"Not logged in to Hugging Face ({e}). Run: uv run --with huggingface_hub hf auth login "
                     f"(or set HF_TOKEN)")
        repo_id = a.hub_model_id if "/" in a.hub_model_id else f"{user}/{a.hub_model_id}"
        try:
            api.create_repo(repo_id, private=not a.public, exist_ok=True)
        except Exception as e:
            sys.exit(f"Cannot create or access https://huggingface.co/{repo_id} with this token: {e}\n"
                     f"Use a token with write access, or pass --no-push.")
        print(f"will push to https://huggingface.co/{repo_id} ({'public' if a.public else 'private'})")

    train_rows, eval_rows = load_split(a.data, a.eval_ratio, a.seed)
    instruction = detect_instruction(train_rows + eval_rows)
    # " | response: " only appears in the with-question template (the instruction can contain "response:").
    question_rate = sum(" | response: " in r["input_text"] for r in train_rows) / max(1, len(train_rows))
    print(f"{len(train_rows)} train / {len(eval_rows)} eval pairs, instruction: {instruction}, "
          f"inputs with a question: {question_rate:.0%}")

    try:
        tok = AutoTokenizer.from_pretrained(a.model)
    except OSError as e:
        if "gated" in str(e).lower() or "403" in str(e) or "401" in str(e):
            sys.exit(f"{a.model} is gated: accept the Gemma licence on https://huggingface.co/{a.model} with "
                     f"the account of your HF token, then rerun.\n{e}")
        raise
    if tok.pad_token is None:
        sys.exit("tokenizer has no pad token")
    # Masked (placeholders) or unmasked data: look at the responses and targets, not the instruction.
    instr_text = tpl.INSTRUCTIONS.get(instruction, "")
    placeholder = re.compile(r"\[(?:NL|CIT\d+|CARD\d+|DISC)\]")
    masked = any(placeholder.search(r["input_text"][len(instr_text):] + r["target_text"])
                 for r in train_rows + eval_rows)
    if not masked and instruction not in getattr(tpl, "RAW_INSTRUCTIONS", ()):
        print(f"WARNING: unmasked data but instruction '{instruction}' names placeholders; "
              f"build it with --instruction concise_v2_raw")
    prompter = Prompter(tok, a.prompt_format, a.keep_nl, masked, instr_text)
    print(f"prompt format: {prompter.format}, masking: {'placeholders' if masked else 'none (text as written)'}, "
          f"newlines: {'[NL] placeholders' if masked and a.keep_nl else 'native'}")

    a.precision = pick_precision(a.precision, device)
    # Weights stay fp32; bf16/fp16 only run the forward/backward in mixed precision.
    # Dropout lives in the encoder and decoder sub-configs (T5GemmaConfig copies its own value
    # into them only when constructed), so set it there before the modules are built.
    config = AutoConfig.from_pretrained(a.model)
    for c in (config, config.encoder, config.decoder):
        c.dropout_rate = a.dropout
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model, config=config, dtype=torch.float32,
                                                  attn_implementation="eager")
    model.generation_config.eos_token_id = stop_token_ids(tok)
    # No KV cache in training/eval forward passes: it is only for generate() (which reads
    # generation_config.use_cache), costs memory, and is switched back on before saving.
    model.config.use_cache = model.config.decoder.use_cache = False
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {model.config.model_type}, {n_params / 1e6:.0f}M parameters, precision {a.precision}, "
          f"dropout {a.dropout}")

    all_rows = train_rows + eval_rows
    a.max_source_len = fit_length([len(prompter.source_ids(r["input_text"])) for r in all_rows],
                                  a.max_source_len, a.max_context, "input")
    a.max_target_len = fit_length([len(prompter.target_ids(r["target_text"])) for r in all_rows],
                                  a.max_target_len, 1024, "target")
    print(f"max input {a.max_source_len} tokens, max target {a.max_target_len} tokens, output dir {a.output_dir}")

    train_ds = Seq2SeqData(train_rows, prompter, a.max_source_len, a.max_target_len)
    eval_ds = Seq2SeqData(eval_rows, prompter, a.max_source_len, a.max_target_len)
    if train_ds.truncated or eval_ds.truncated:
        print(f"WARNING: truncated {train_ds.truncated} train / {eval_ds.truncated} eval examples")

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
        train_sampling_strategy="group_by_length",
        torch_empty_cache_steps=10 if device == "mps" else None,
        fp16=a.precision == "fp16",
        bf16=a.precision == "bf16",
        logging_nan_inf_filter=False,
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
        data_collator=DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100, pad_to_multiple_of=64),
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
    trainer.model.config.use_cache = trainer.model.config.decoder.use_cache = True
    trainer.save_model(str(final_dir))
    tok.save_pretrained(str(final_dir))
    (final_dir / "t5_rewrite_template.py").write_text((HERE / "t5_rewrite_template.py").read_text())

    gen_metrics = "not run"
    if not a.skip_generate_eval:
        gen_metrics, samples = generation_eval(trainer.model, prompter, eval_rows, a.max_source_len,
                                               a.max_target_len, a.num_beams)
        print("generation eval:", gen_metrics)
        for s in samples[:3]:
            print("-" * 80, f"\nTARGET: {s['target']}\nPRED:   {s['prediction']}")
        (final_dir / "eval_samples.json").write_text(json.dumps(samples, indent=2, ensure_ascii=False))

    summary = {"base_model": a.model, "architecture": "t5gemma", "instruction": instruction,
               "prompt_format": prompter.format, "masking": "placeholders" if masked else "none",
               "newlines": "placeholder" if masked and a.keep_nl else "native", "nl_scope": "response",
               "eval_loss": eval_metrics["eval_loss"], "generation": gen_metrics,
               "n_train": len(train_rows), "n_eval": len(eval_rows), "question_rate": round(question_rate, 4),
               "n_params": n_params, "args": vars(a)}
    (final_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
    (final_dir / "README.md").write_text(MODEL_CARD.format(
        base=a.model, repo=repo_id or "path/to/model", n_train=len(train_rows), n_eval=len(eval_rows),
        instruction=instruction, prompt_format=prompter.format, newlines=summary["newlines"],
        masking=summary["masking"], masked=masked,
        epochs=a.epochs if a.max_steps <= 0 else f"{a.max_steps} steps", lr=a.lr,
        eff_bs=a.batch_size * a.grad_accum, dropout=a.dropout, eval_loss=round(eval_metrics["eval_loss"], 4),
        beams=a.num_beams, gen_metrics=gen_metrics, max_tgt=a.max_target_len))
    print(f"saved to {final_dir}")

    if repo_id:
        try:
            api.upload_folder(repo_id=repo_id, folder_path=str(final_dir),
                              commit_message=f"Instruction-tune {a.model} (eval_loss {eval_metrics['eval_loss']:.4f})")
        except Exception as e:
            sys.exit(f"Upload failed ({e}). The model is saved in {final_dir}; upload it later with:\n"
                     f"  hf upload {repo_id} {final_dir} . --private")
        print(f"pushed: https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
