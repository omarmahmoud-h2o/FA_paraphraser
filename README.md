# FA_paraphraser

Fine-tunes Flan-T5 to rewrite bank-assistant responses into factual information with no
general or personal financial advice (RG 244 / RG 255), while keeping citation markers
(`^A1F3^`), `<card>` blocks, `<PROD_DISCLAIMER>` and line breaks intact.

| File | Purpose |
| --- | --- |
| `t5_rewrite_template.py` | Builds the T5 input/target template and masks markers as placeholder tokens; turns the CSV into `t5_train.jsonl` |
| `train_t5.py` | Fine-tunes on Apple-silicon (MPS) or CPU and optionally pushes to the Hugging Face Hub |
| `infer_t5.py` | Rewrites a single response, an interactive session, or a whole CSV |

All scripts are [uv](https://docs.astral.sh/uv/) scripts: `uv run <script>` installs the dependencies on first run.

## Download the model and data

The trained model and the data are attached to each release. The current one is
[v2.0.0](https://github.com/omarmahmoud-h2o/FA_paraphraser/releases/tag/v2.0.0):

| Asset | Contents |
| --- | --- |
| `t5-compliance-rewriter-v2-flan-t5-base.zip` | Best checkpoint (epoch 5 of 8), tokenizer with placeholder tokens, template copy, training summary |
| `fa-paraphraser-data-v2.zip` | `meregd_judges_paraphraser.csv` (source) and `t5_train_V2.jsonl` (4,050 training pairs) |
| `SHA256SUMS` | Checksums for both zips |

```bash
gh release download v2.0.0 -R omarmahmoud-h2o/FA_paraphraser --pattern '*.zip' --pattern SHA256SUMS
shasum -a 256 -c SHA256SUMS
mkdir -p outputs/t5-compliance-rewriter && unzip t5-compliance-rewriter-v2-flan-t5-base.zip -d outputs/t5-compliance-rewriter
unzip fa-paraphraser-data-v2.zip      # optional, only needed to retrain
```

| Release | Data | Held-out marker match | Notes |
| --- | --- | --- | --- |
| [v2.0.0](https://github.com/omarmahmoud-h2o/FA_paraphraser/releases/tag/v2.0.0) | 3,848 train / 202 held-out pairs, cleaned and more varied | 99% | Recommended |
| [v0.1.0](https://github.com/omarmahmoud-h2o/FA_paraphraser/releases/tag/v0.1.0) | 1,946 train / 102 held-out pairs | 79% | Memorised product facts; some misleading training samples |
After unzipping, the model is in `outputs/t5-compliance-rewriter/final`, which is where `infer_t5.py` looks by default.

## Inference

```bash
# one response (optionally with the user's question)
uv run infer_t5.py -r "You should open the Everyday Saver today, it's ideal for you. ^A1F3^"
uv run infer_t5.py -r "..." -q "Which account suits me?"

# interactive: paste a response, finish with an empty line (optional first line "Q: <question>")
uv run infer_t5.py

# a CSV: adds model_rewrite, marker_issues and input_truncated columns
uv run infer_t5.py --csv my_responses.csv --out predictions.csv [--response-col response] [--no-question]

# a model somewhere else
uv run infer_t5.py --model path/to/model -r "..."

# if an output loops (repeats a line until the length limit), block repeated 6-word phrases
uv run infer_t5.py --no-repeat-ngram-size 6 -r "..."
```
`infer_t5.py` builds inputs with the same template and instruction size as training, restores
markers and newlines, and flags or removes marker problems: markers the model dropped, and
placeholders it invented that have no marker in the input.

## Retraining

```bash
# rebuild the training pairs from the CSV (optional; t5_train_V2.jsonl is in the data zip)
python t5_rewrite_template.py meregd_judges_paraphraser.csv t5_train_V2.jsonl --instruction short

uv run train_t5.py --data t5_train_V2.jsonl --no-push   # train only
uv run train_t5.py --hub-model-id my-rewriter      # train and push (private) to your HF account
```
On a 24 GB Apple-silicon Mac, flan-t5-base trains in about 30 minutes. If you hit an MPS
out-of-memory error, halve `--batch-size` and double `--grad-accum`, or add
`--gradient-checkpointing`.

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

## Known limitations (v2)
- Held-out results: output markers matched the target's in 99% of 202 examples, and 5% of outputs
  matched the target exactly (free-form rewriting rarely matches exactly).
- It adds facts much less often than v0.1.0, but still sometimes does. For example, it added
  "accessed through online banking" to a savings-account response. Review its output before using it.
- On very short inputs it can loop, repeating a bullet line until the length limit and dropping
  the citation. `--no-repeat-ngram-size 6` fixes this but occasionally drops a repeated marker, so
  it is off by default. `infer_t5.py` warns when an output hits the length limit.
