# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch>=2.5",
#     "transformers>=5.0,<6",
#     "sentencepiece",
#     "huggingface_hub>=1.0",
# ]
# ///
"""Run the fine-tuned T5 compliance rewriter on single examples or a CSV file.

The model is a local folder (default: outputs/t5-compliance-rewriter/final) or a Hub repo
id. Inputs are built with the same template and masking as training (build_input), and
outputs are unmasked so ^CIT^ markers, <card> blocks, <PROD_DISCLAIMER> and newlines come
back. The instruction size and the input/output length limits are read from the model's
training_summary.json. Without --model, the most recently trained outputs/*/final is used.

Single example:
    uv run infer_t5.py -r "You should open the Everyday account today, it's ideal for you. ^A1F3^"
    uv run infer_t5.py -r "..." -q "Which account suits me?"
    uv run infer_t5.py --response-file response.txt
Interactive (paste a response, finish with an empty line; Ctrl+D to quit):
    uv run infer_t5.py
CSV (writes all input columns plus model_rewrite, marker_issues):
    uv run infer_t5.py --csv combined_paraphrased_data.csv --out predictions.csv --limit 50
    uv run infer_t5.py --csv data.csv --out preds.csv --no-question     # response-only inputs
From the Hub:
    uv run infer_t5.py --model Omarmahmoud83/t5-compliance-rewriter -r "..."
"""
import argparse
import csv
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

HERE = Path(__file__).resolve().parent


def latest_model():
    """Most recently trained outputs/*/final (by its training_summary.json), or None."""
    found = sorted(HERE.glob("outputs/*/final/training_summary.json"), key=lambda p: p.stat().st_mtime)
    return str(found[-1].parent) if found else None

_PH = r"\[(?:CIT\d+|CARD\d+|DISC)\]"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="local folder or Hub repo id (default: latest outputs/*/final)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("-r", "--response", help="one response to rewrite")
    src.add_argument("--response-file", help="text file holding one response")
    src.add_argument("--csv", help="CSV file to rewrite row by row")
    ap.add_argument("-q", "--question", help="optional user question for --response/--response-file")
    ap.add_argument("--out", help="output CSV (default: <input>.predictions.csv)")
    ap.add_argument("--response-col", default="response")
    ap.add_argument("--question-col", default="question")
    ap.add_argument("--output-col", default="model_rewrite")
    ap.add_argument("--no-question", action="store_true", help="ignore the question column (response-only)")
    ap.add_argument("--limit", type=int, help="only the first N CSV rows")
    ap.add_argument("--instruction", choices=["none", "short", "full"],
                    help="override; must match training (read from training_summary.json)")
    ap.add_argument("--num-beams", type=int, default=4)
    ap.add_argument("--no-repeat-ngram-size", type=int, default=0,
                    help="block repeated n-grams (e.g. 6) if outputs loop on short inputs; 0 = off. "
                         "Can occasionally drop a repeated marker, so it is off by default")
    ap.add_argument("--max-new-tokens", type=int, help="default: the model's training max target length")
    ap.add_argument("--max-source-len", type=int, help="default: the model's training max input length")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--show-input", action="store_true", help="print the masked model input too")
    return ap.parse_args()


def model_file(model, name):
    """Path to a file in the model folder or Hub repo, or None if it isn't there."""
    if Path(model).is_dir():
        p = Path(model) / name
        return p if p.exists() else None
    from huggingface_hub import hf_hub_download
    try:
        return Path(hf_hub_download(model, name))
    except Exception:
        return None


def load_template(model):
    """Prefer the template copy shipped with the model, so masking matches training."""
    path = model_file(model, "t5_rewrite_template.py") or HERE / "t5_rewrite_template.py"
    spec = importlib.util.spec_from_file_location("t5_rewrite_template", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Rewriter:
    def __init__(self, a):
        a.model = a.model or latest_model()
        if not a.model:
            sys.exit("No trained model under outputs/*/final; train first or pass --model <folder or repo id>")
        self.a = a
        self.tpl = load_template(a.model)
        summary = model_file(a.model, "training_summary.json")
        info = json.loads(summary.read_text()) if summary else {}
        trained = info.get("instruction")
        targs = info.get("args", {})
        a.max_source_len = a.max_source_len or targs.get("max_source_len") or 512
        a.max_new_tokens = a.max_new_tokens or targs.get("max_target_len") or 320
        self.instruction = a.instruction or (trained if trained in self.tpl.INSTRUCTIONS else "short")
        if a.instruction and trained and a.instruction != trained:
            print(f"WARNING: model was trained with instruction '{trained}', using '{a.instruction}'")
        self.device = ("cuda" if torch.cuda.is_available() else
                       "mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(a.model)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(a.model, dtype=torch.float32).to(self.device).eval()
        missing = [t for t in ("[NL]", "[CIT1]") if t not in self.tok.get_vocab()]
        if missing:
            sys.exit(f"Tokenizer lacks the placeholder tokens {missing}; is this the fine-tuned model?")
        print(f"model: {a.model}  device: {self.device}  instruction: {self.instruction}  "
              f"max input {a.max_source_len} / output {a.max_new_tokens} tokens", file=sys.stderr)

    def postprocess(self, text, mapping):
        """Unmask a model output. The tokenizer drops the space before a placeholder, so the
        model never sees it; restore it (the training data puts a space before a marker
        about 95% of the time). Placeholders with no marker in the input are invented by
        the model: remove them. Returns (output, sorted invented placeholders)."""
        text = re.sub(r"(?<=\S)(" + _PH + ")", r" \1", text)
        output = self.tpl.unmask(text, mapping)
        invented = sorted(set(re.findall(_PH, output)))
        if invented:
            output = re.sub(r" ?" + _PH, "", output)
        return output.strip(), invented

    def marker_issues(self, response, output):
        src, out = self.tpl._markers(response), self.tpl._markers(output)
        issues = []
        if set(src) - set(out):
            issues.append(f"dropped {sorted(set(src) - set(out))}")
        if set(out) - set(src):
            issues.append(f"added {sorted(set(out) - set(src))}")
        return "; ".join(issues)

    @torch.no_grad()
    def rewrite(self, responses, questions=None):
        """Rewrite a list of responses. Returns dicts with output, marker_issues, truncated, input."""
        questions = questions or [None] * len(responses)
        built = [self.tpl.build_input(r, q or None, self.instruction) for r, q in zip(responses, questions)]
        results = [None] * len(built)
        # Longest first, so each batch pads to a similar length.
        order = sorted(range(len(built)), key=lambda i: -len(built[i][0]))
        for start in range(0, len(order), self.a.batch_size):
            idx = order[start : start + self.a.batch_size]
            texts = [built[i][0] for i in idx]
            enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True,
                           max_length=self.a.max_source_len)
            full_lens = [len(ids) for ids in self.tok(texts)["input_ids"]]
            out = self.model.generate(**enc.to(self.device), num_beams=self.a.num_beams,
                                      max_new_tokens=self.a.max_new_tokens,
                                      no_repeat_ngram_size=self.a.no_repeat_ngram_size)
            decoded = self.tok.batch_decode(out, skip_special_tokens=True)
            for j, (i, text, n) in enumerate(zip(idx, decoded, full_lens)):
                output, invented = self.postprocess(text, built[i][1])
                issues = self.marker_issues(responses[i], output)
                if invented:
                    issues = "; ".join(filter(None, [issues, f"removed invented {invented}"]))
                results[i] = {"output": output, "input": built[i][0], "marker_issues": issues,
                              "truncated": n > self.a.max_source_len,
                              "hit_max_new_tokens": self.tok.eos_token_id not in out[j].tolist()}
        return results


def show(res, show_input):
    if show_input:
        print("INPUT:\n" + res["input"] + "\n")
    print("REWRITE:\n" + res["output"])
    for flag, msg in (("marker_issues", f"markers: {res['marker_issues']}"),
                      ("truncated", "input was longer than --max-source-len and got truncated"),
                      ("hit_max_new_tokens", "output hit --max-new-tokens and may be cut off")):
        if res[flag]:
            print(f"WARNING: {msg}", file=sys.stderr)


def interactive(rw, a):
    print("Paste a response (finish with an empty line). Optional first line 'Q: <question>'. "
          "Ctrl+D to quit.", file=sys.stderr)
    while True:
        lines = []
        try:
            while True:
                line = input("> " if not lines else "")
                if not line.strip() and lines:
                    break
                if line.strip():
                    lines.append(line)
        except EOFError:
            if not lines:
                return
        question = None
        if lines and lines[0].startswith("Q:"):
            question = lines.pop(0)[2:].strip()
        if lines:
            show(rw.rewrite(["\n".join(lines)], [question])[0], a.show_input)
            print("-" * 80)


def run_csv(rw, a):
    csv.field_size_limit(sys.maxsize)
    with open(a.csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    if a.response_col not in fields:
        sys.exit(f"column '{a.response_col}' not in {a.csv}; columns: {fields}")
    if a.limit:
        rows = rows[: a.limit]
    use_q = not a.no_question and a.question_col in fields
    todo = [i for i, r in enumerate(rows) if (r.get(a.response_col) or "").strip()]
    print(f"{len(todo)} of {len(rows)} rows have a response; question column "
          f"{'used' if use_q else 'not used'}", file=sys.stderr)

    t0 = time.time()
    results = {}
    chunk = a.batch_size * 4
    for s in range(0, len(todo), chunk):
        ids = todo[s : s + chunk]
        res = rw.rewrite([rows[i][a.response_col] for i in ids],
                         [rows[i].get(a.question_col) if use_q else None for i in ids])
        results.update(zip(ids, res))
        print(f"  {min(s + chunk, len(todo))}/{len(todo)} rows, {time.time() - t0:.0f}s", file=sys.stderr)

    out_path = a.out or str(Path(a.csv).with_suffix("")) + ".predictions.csv"
    extra = [a.output_col, "marker_issues", "input_truncated"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields + [c for c in extra if c not in fields])
        w.writeheader()
        for i, row in enumerate(rows):
            r = results.get(i)
            row[a.output_col] = r["output"] if r else ""
            row["marker_issues"] = r["marker_issues"] if r else ""
            row["input_truncated"] = r["truncated"] if r else ""
            w.writerow(row)
    n_issues = sum(bool(r["marker_issues"]) for r in results.values())
    n_trunc = sum(r["truncated"] for r in results.values())
    print(f"wrote {out_path}: {len(results)} rewrites, {n_issues} with marker issues, "
          f"{n_trunc} truncated inputs", file=sys.stderr)


def main():
    a = parse_args()
    rw = Rewriter(a)
    if a.csv:
        run_csv(rw, a)
    elif a.response or a.response_file:
        text = a.response if a.response else Path(a.response_file).read_text(encoding="utf-8")
        show(rw.rewrite([text], [a.question])[0], a.show_input)
    else:
        interactive(rw, a)


if __name__ == "__main__":
    main()
