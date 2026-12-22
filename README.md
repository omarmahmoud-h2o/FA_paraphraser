# FA_paraphraser

Fine-tunes Flan-T5 to rewrite bank-assistant responses into factual information with no
general or personal financial advice (RG 244 / RG 255), while keeping citation markers
(`^A1F3^`), `<card>` blocks, `<PROD_DISCLAIMER>` and line breaks intact.

| File | Purpose |
| --- | --- |
| `t5_rewrite_template.py` | Builds the T5 input/target template and masks markers as placeholder tokens; turns the CSV into `t5_train.jsonl` |
| `train_t5.py` | Fine-tunes on Apple-silicon (MPS), an NVIDIA GPU or CPU and optionally pushes to the Hugging Face Hub |
| `train_t5gemma.py` | Instruction-tunes T5Gemma (`google/t5gemma-*-it`) on the same data and split (experimental) |
| `infer_t5.py` | Rewrites a single response, an interactive session, or a whole CSV (Flan-T5, LongT5 and T5Gemma models) |
| `colab_train.ipynb` | Runs `train_t5.py` on a Colab GPU (T4, L4, A100) |
| `benchmark_infer.py` | Times inference on CPU vs GPU (greedy and beam search, normal and long inputs) |

All scripts are [uv](https://docs.astral.sh/uv/) scripts: `uv run <script>` installs the dependencies on first run.

## Download the model and data

The trained model and the data are attached to each release. The current one is
[v3.0.0](https://github.com/omarmahmoud-h2o/FA_paraphraser/releases/tag/v3.0.0):

| Asset | Contents |
| --- | --- |
| `t5-compliance-rewriter-v3-flan-t5-base.zip` | Best checkpoint, tokenizer with placeholder tokens, template copy, training summary |
| `fa-paraphraser-data-v3.zip` | `t5_train_V3.jsonl` (3,631 training pairs, same format and `short` instruction as V2) |
| `SHA256SUMS` | Checksums for both zips |

```bash
gh release download v3.0.0 -R omarmahmoud-h2o/FA_paraphraser
shasum -a 256 -c SHA256SUMS
mkdir -p outputs/t5-compliance-rewriter-v3 && unzip t5-compliance-rewriter-v3-flan-t5-base.zip -d outputs/t5-compliance-rewriter-v3
unzip fa-paraphraser-data-v3.zip      # optional, only needed to retrain
```

| Release | Data | Held-out marker match | Notes |
| --- | --- | --- | --- |
| [v3.1.0](https://github.com/omarmahmoud-h2o/FA_paraphraser/releases/tag/v3.1.0) | [data-v3.1](https://github.com/omarmahmoud-h2o/FA_paraphraser/releases/tag/data-v3.1): same pairs as v3.0.0 with the `concise` instruction, `google/flan-t5-base`, 10 epochs | 97% | Same held-out pairs as v3.0.0: drops `[CARD]` in 3 outputs (v3.0.0: 21); on unseen evaluation responses as good as or slightly better than v3.0.0 |
| [v3.0.0](https://github.com/omarmahmoud-h2o/FA_paraphraser/releases/tag/v3.0.0) | [data-v3](https://github.com/omarmahmoud-h2o/FA_paraphraser/releases/tag/data-v3): 3,450 train / 181 held-out pairs, `google/flan-t5-base`, 10 epochs | 86% | **Recommended.** On 159 unseen evaluation responses, leaves advice phrases in 14% of rewrites (v2.0.0: 50%) and adds numbers in 2% (v2.0.0: 16%) |
| [v2.0.0](https://github.com/omarmahmoud-h2o/FA_paraphraser/releases/tag/v2.0.0) | 3,848 train / 202 held-out pairs, cleaned and more varied | 99% | Previous default; often leaves advice in on unseen responses |
| [longt5-v4.0.0](https://github.com/omarmahmoud-h2o/FA_paraphraser/releases/tag/longt5-v4.0.0) | [data-v3](https://github.com/omarmahmoud-h2o/FA_paraphraser/releases/tag/data-v3): 3,450 train / 181 held-out pairs, `google/long-t5-local-base`, 10 epochs on Kaggle | 76% | Experimental prerelease, best LongT5 so far: drops `[CARD1]`/`[DISC]` about half as often as longt5-v3 |
| [longt5-v3.0.0](https://github.com/omarmahmoud-h2o/FA_paraphraser/releases/tag/longt5-v3.0.0) | Same as v2.0.0, `google/long-t5-local-base`, 8 epochs on Kaggle | 65% | Experimental prerelease: no better than longt5-v2 on markers (still drops `[CARD1]`/`[DISC]`); half as many loops, more extra `[CIT]` |
| [longt5-v2.0.0](https://github.com/omarmahmoud-h2o/FA_paraphraser/releases/tag/longt5-v2.0.0) | Same as v2.0.0, `google/long-t5-local-base`, 5 epochs on Colab | 65% | Experimental prerelease: swaps `[CARD1]`/`[DISC]` for `[CIT1]`, occasional copy errors |
| [longt5-v1.0.0](https://github.com/omarmahmoud-h2o/FA_paraphraser/releases/tag/longt5-v1.0.0) | Same as v2.0.0, `google/long-t5-local-base`, 10 epochs on a Mac | 38% | Experimental prerelease: trained with wrong gradients (MPS gradient checkpointing); loops, invents facts |
| [v0.1.0](https://github.com/omarmahmoud-h2o/FA_paraphraser/releases/tag/v0.1.0) | 1,946 train / 102 held-out pairs | 79% | Memorised product facts; some misleading training samples |

Held-out marker match is measured on each release's own held-out pairs. Releases trained on different
data were scored on different pairs, so their numbers don't compare directly; v3.0.0 and longt5-v4.0.0 share theirs.

[data-v3.1](https://github.com/omarmahmoud-h2o/FA_paraphraser/releases/tag/data-v3.1) has
`t5_train_V3_concise.jsonl`: the same pairs as data-v3 with the shorter `concise` instruction (142 Flan-T5 tokens
instead of 189, condensed from the production rewriter prompt), leaving more of Flan-T5's 512-token input for the response.

[data-v3.2](https://github.com/omarmahmoud-h2o/FA_paraphraser/releases/tag/data-v3.2) has
`t5_train_V3_concise_v2.jsonl`: the same pairs with the `concise_v2` instruction (172 tokens), which adds a rule against
benefit and promotional wording (flexible, designed to help, extra benefits, ideal, generally considered) that v3.1.0
copies from its inputs.

[data-v3.3](https://github.com/omarmahmoud-h2o/FA_paraphraser/releases/tag/data-v3.3) has
`t5_train_V3_concise_v2_raw.jsonl` for T5Gemma: the same pairs and held-out split, unmasked. Responses and rewrites are
kept exactly as written (`^ID^` citations, `<card>` blocks, `<PROD_DISCLAIMER>`, newlines), with the `concise_v2_raw`
instruction that names those markers. Built with `t5_rewrite_template.py --no-mask`; not for Flan-T5, whose vocabulary
lacks `<`, `^` and newlines.

After unzipping, the model is in `outputs/t5-compliance-rewriter-v3/final`. Without `--model`, `infer_t5.py` uses the most
recently trained `outputs/*/final`, with the input/output length limits that model was trained with.

## Inference

```bash
# one response (-q is ignored unless the model was trained with questions; the v1/v2 data has none)
uv run infer_t5.py -r "You should open the Everyday Saver today, it's ideal for you. ^A1F3^"
uv run infer_t5.py -r "..." -q "Which account suits me?"

# interactive: paste a response, finish with an empty line (optional first line "Q: <question>")
uv run infer_t5.py

# a CSV: adds model_rewrite, marker_issues, input_truncated, loop_trimmed, prompt_echo,
# hit_length_limit, chunks and needs_review columns
uv run infer_t5.py --csv my_responses.csv --out predictions.csv [--response-col response]

# a model somewhere else
uv run infer_t5.py --model path/to/model -r "..."
```
`infer_t5.py` builds inputs with the same template and instruction size as training, restores
markers and newlines, and removes placeholders the model invented. Defaults:

- **Greedy decoding** (`--num-beams 1`): about 6x faster on CPU than 4 beams, with the same
  held-out marker match for the v2 Flan-T5 model.
- **Questions are ignored** unless the model was trained with them (`question_rate` in
  `training_summary.json`). The v1 and v2 training data has none, and passing one made the model
  echo the prompt in 4 of 40 test responses. `--use-question` overrides.
- **Long responses are rewritten in chunks.** When the input is longer than the model's training
  max input length, the response is split at paragraph breaks (then line breaks, then sentences;
  `<card>` blocks are never split) into chunks of up to `--chunk-tokens 200` response tokens. Each
  chunk is masked on its own, so its markers are numbered from `[CIT1]` as in training. The
  chunks are rewritten in one batch and joined with the original separators. `--no-chunk` turns this off.
- **Output limit per input**: `min(--max-new-tokens, 2 x response tokens + 64)`, which covers
  99.8% of the V2 training targets, instead of one large fixed limit.
- **Loop guard**: generation stops when a sentence or line of 5+ words repeats right after itself
  or appears 3 times (more often than in the input), or `[NL]` repeats 4+ times. The repetition
  is cut off and the result flagged. `--no-loop-guard` turns this off.
- **`needs_review`** is set for marker issues, a trimmed loop, an echoed prompt, a hit length
  limit or a truncated input.

Measured on 40 long inputs (each 3 real responses joined), compared with raising
`--max-source-len 2048 --max-new-tokens 1024` and feeding the whole input:

| Model | Whole input, raised limits | Chunked with the guards |
| --- | --- | --- |
| Flan-T5 v2: outputs needing review | 18 / 40 | 4 / 40 |
| LongT5 v2: outputs needing review | 26 / 40 | 18 / 40 |

LongT5 v2's remaining issues are mostly dropped `<card>` blocks and disclaimers: it never learned
the `[CARDn]` and `[DISC]` placeholders (probability below 0.01 on held-out targets, against
0.89-0.97 for Flan-T5 v2), so inference settings can't fix them.

## Retraining

```bash
# rebuild the training pairs from the CSV (optional; t5_train_V2.jsonl is in the data zip)
python t5_rewrite_template.py meregd_judges_paraphraser.csv t5_train_V2.jsonl --instruction short

uv run train_t5.py --data t5_train_V2.jsonl --no-push   # flan-t5-base, train only
uv run train_t5.py --data t5_train_V2.jsonl              # train and push (private) to your HF account

# LongT5 (inputs up to 4,096 tokens, local attention)
uv run train_t5.py --data t5_train_V2.jsonl --model google/long-t5-local-base \
  --epochs 5 --batch-size 2 --grad-accum 8
```
- Each base model writes to `outputs/<base model>-compliance-rewriter/` and the Hugging Face repo
  of the same name, so runs don't overwrite each other. Use `--output-dir` / `--hub-model-id` to override.
- `--max-source-len` / `--max-target-len` default to the longest example in the data (rounded up
  to 64), capped at 512 input tokens for T5/Flan-T5 and 4,096 for LongT5. Longer examples are
  truncated with a warning.
- On a 24 GB Apple-silicon Mac, flan-t5-base trains in about 30 minutes. LongT5 with the settings
  above ran at about 5 examples per second in a benchmark (roughly 1 hour for 5 epochs), with the
  longest batches using about 7 GB.
- GPU memory is capped at the recommended working set, so a run that doesn't fit stops with an MPS
  out-of-memory error instead of swapping. If that happens, halve `--batch-size` and double `--grad-accum`.
- Don't use `--gradient-checkpointing` on a Mac: on MPS the recomputed forward pass draws different
  dropout masks, so the gradients are about 65% off (they're exact on CPU). The script refuses it there.
  This is why the Mac LongT5 runs (longt5-v1.0.0) trained so poorly. On CUDA it works correctly.

### Training on Colab (or another NVIDIA GPU)
Open [`colab_train.ipynb`](https://colab.research.google.com/github/omarmahmoud-h2o/FA_paraphraser/blob/main/colab_train.ipynb)
in Colab, pick a GPU runtime and run the cells. It clones the repo, downloads the v2 data, logs in with
an `HF_TOKEN` secret and runs `train_t5.py`. On any CUDA machine, `train_t5.py` picks the precision itself (`--precision auto`):
- **GPUs with bf16 support (L4, A100):** bf16.
- **T4:** fp16 for Flan-T5, with the feed-forward output layers (`DenseReluDense.wo`) kept in fp32.
  Flan-T5's activations reach about 4×10⁵, beyond fp16's 65,504, so plain fp16 gives a NaN loss on every batch.
- **LongT5 on a T4:** fp32, because its attention mask (`-1e10`) becomes `-inf` in fp16 and turns padded rows into NaN.
  On a T4, LongT5 in fp32 is not much faster than on an Apple-silicon Mac.

The run stops with an error if the training loss becomes NaN or infinite.

The v2 model was trained with: `google/flan-t5-base`, `short` instruction, learning rate 3e-4,
batch 2 × gradient accumulation 8, 8 epochs, keeping the checkpoint with the lowest held-out loss
(epoch 5; 3,848 train / 202 held-out pairs).

### Notes on transformers v5
`train_t5.py` works around two transformers v5 behaviours that silently hurt T5 fine-tuning:
- `resize_token_embeddings` ties Flan-T5's untied output layer to the input embeddings, which
  discards the pretrained head. The script avoids the resize, because the placeholder tokens fit
  into the checkpoint's 28 spare embedding rows.
- The Trainer assumes T5 already scales its loss for gradient accumulation, which it doesn't, so the
  gradients would be `grad_accum` times too large. The script supplies its own loss function.
- LongT5 checkpoints compute their output through the shared embedding matrix, which needs the
  decoder output scaled by 1/√d_model, but their config disables that scaling. The logits come out
  about 28× too large (loss about 480 before training instead of about 18). The script turns the
  scaling on and saves it with the model. Over 60 steps this gave a held-out loss of 5.3 instead of 15.2.
- The LongT5 repos ship no tokenizer config, so the pad, end-of-sequence and unknown tokens aren't
  registered. The script registers them so padding works and decoded text has no `<pad>`/`</s>`.

### T5Gemma (experimental)
`train_t5gemma.py` instruction-tunes T5Gemma (default `google/t5gemma-s-s-prefixlm-it`, 312M parameters)
on the same JSONL and the same held-out pairs as `train_t5.py`. Each template input becomes the user turn
of the model's chat template and the rewrite is the model's answer. Gemma's tokenizer has newlines, so
`[NL]` becomes a real newline, and T5Gemma is not limited to 512 input tokens, so no input is cut
(the longest data-v3.2 input is 523 Gemma tokens). It trains in bf16 on Ampere or newer GPUs and in fp32
elsewhere (T4, P100), because Gemma models overflow in fp16. The T5Gemma repos are gated: accept the
Gemma licence on the model page first. `infer_t5.py` reads the prompt format and masking from `training_summary.json`.

With unmasked data (data-v3.3) T5Gemma trains on the text exactly as written, with no placeholders. T5Gemma-S has
about 50M parameters outside its 256k-token embeddings (Flan-T5-base about 198M) and garbles unseen responses;
T5Gemma-B (591M in total) is the size comparable to Flan-T5-base.

```bash
uv run train_t5gemma.py --data t5_train_V3_concise_v2_raw.jsonl --model google/t5gemma-b-b-prefixlm-it \
    --batch-size 1 --grad-accum 16 --gradient-checkpointing
uv run train_t5gemma.py --data t5_train_V3_concise_v2.jsonl --no-push      # masked data, T5Gemma-S
```

## Known limitations (v2)
- Held-out results: output markers matched the target's in 99% of 202 examples, and 5% of outputs
  matched the target exactly (free-form rewriting rarely matches exactly).
- It adds facts much less often than v0.1.0, but still sometimes does. For example, it added
  "accessed through online banking" to a savings-account response. Review its output before using it.
- On very short inputs it can loop, repeating a bullet line. The loop guard in `infer_t5.py` stops
  and trims such outputs and flags them for review.
