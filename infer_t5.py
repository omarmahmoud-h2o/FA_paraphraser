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

Long inputs and loops. The model only learned to stop on inputs and outputs as long as its
training data, so three guards keep generation within that range:
  - Chunking: a response whose input is longer than the model's training max input length is
    split at paragraph breaks (then line breaks, then sentences; <card> blocks are never split)
    into chunks of up to --chunk-tokens response tokens. Each chunk is built with build_input on
    its own, so its markers are numbered from [CIT1] as in training, and the chunks are
    rewritten in one batch and joined with the original separators. --no-chunk turns this off.
  - Output limit per input: min(--max-new-tokens, 2 x response tokens + 64), which covers
    99.8% of the V2 training targets, instead of one large fixed limit.
  - Loop guard: generation stops when a sentence or line of 5+ words is repeated right after
    itself or appears 3 times (more often than in the input), or when [NL] repeats 4+ times;
    the output is cut where the repetition starts and flagged.
T5Gemma models (train_t5gemma.py; training_summary.json "architecture": "t5gemma") get the same
template input wrapped in the chat template, as in training. Unmasked models ("masking": "none")
get the response exactly as written (^ID^, <card>, <PROD_DISCLAIMER>, newlines); masked ones get
real newlines instead of [NL]. Output newlines are turned back into [NL] for the loop guard only.
Every result has a needs_review flag: marker issues, a trimmed loop, an echoed prompt, a hit
output limit or a truncated input. Questions are only passed to models trained with them
(training_summary.json question_rate; the v1/v2 data has none).
"""
import argparse
import csv
import importlib.util
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

HERE = Path(__file__).resolve().parent

# Output limit per input: 2 x response tokens + 64 covers 99.8% of the V2 training targets
# (a rewrite is 0.91x its response on average, 1.38x at the 95th percentile).
OUTPUT_RATIO, OUTPUT_EXTRA = 2.0, 64


def latest_model():
    """Most recently trained outputs/*/final (by its training_summary.json), or None."""
    found = sorted(HERE.glob("outputs/*/final/training_summary.json"), key=lambda p: p.stat().st_mtime)
    return str(found[-1].parent) if found else None

_PH = r"\[(?:CIT\d+|CARD\d+|DISC)\]"

# ---------------------------------------------------------------- chunking (raw response text)
_NL = r"(?:\r\n|[\n\r  ])"
_SPLITS = [
    re.compile(rf"[ \t]*{_NL}(?:[ \t]*{_NL})+[ \t]*"),  # paragraph break (blank line)
    re.compile(rf"[ \t]*{_NL}[ \t]*"),                  # line break
    re.compile(r"(?<=[.!?])[ \t]+(?=\S)"),               # sentence end
]
_CARD_BLOCK = re.compile(r"<card>.*?</card>", re.S)


def split_keep(text, pattern):
    """Split at pattern matches outside <card> blocks. Returns [(piece, separator_after)]."""
    cards = [m.span() for m in _CARD_BLOCK.finditer(text)]
    out, pos = [], 0
    for m in pattern.finditer(text):
        if any(s < m.end() and m.start() < e for s, e in cards):
            continue
        out.append([text[pos : m.start()], m.group(0)])
        pos = m.end()
    out.append([text[pos:], ""])
    merged = []  # fold empty pieces into the previous separator
    for piece, sep in out:
        if not piece.strip() and merged:
            merged[-1][1] += piece + sep
        elif not piece.strip():
            continue
        else:
            merged.append([piece, sep])
    return [tuple(p) for p in merged]


# ---------------------------------------------------------------- loop detection (masked text)
_UNIT_SEP = re.compile(r"(?<=[.!?])\s+|\s*\[NL\]\s*")


def _units(text):
    """(start offset, text) of each sentence/line, split at sentence ends and [NL]."""
    pos = 0
    for m in _UNIT_SEP.finditer(text):
        yield pos, text[pos : m.start()]
        pos = m.end()
    yield pos, text[pos:]


def _norm(unit):
    return " ".join(unit.lower().split()).rstrip(" .!?")


def text_stats(masked):
    """What counts as normal repetition, from the masked source response."""
    counts = Counter(k for _, u in _units(masked) if len((k := _norm(u)).split()) >= 5)
    runs = [len(re.findall(r"\[NL\]", m.group(0))) for m in re.finditer(r"(?:\s*\[NL\])+", masked)]
    return counts, max(runs, default=0)


def find_loop(text, stats):
    """Offset in a masked output where a loop starts, or None. A loop is a sentence/line of 5+
    words repeated right after itself or seen 3 times (more often than in the source; cut at
    its 2nd occurrence), or a run of [NL] longer than both 3 and the source's longest run."""
    src_counts, src_run = stats
    cuts = []
    m = re.search(r"(?:\s*\[NL\]){%d,}" % (max(src_run, 3) + 1), text)
    if m:
        cuts.append(m.start())
    seen, first_dup, prev = Counter(), {}, None
    for start, unit in _units(text):
        key = _norm(unit)
        if not key:
            continue
        if len(key.split()) >= 5:
            seen[key] += 1
            if seen[key] == 2:
                first_dup[key] = start
            if seen[key] > src_counts.get(key, 0) and (key == prev or seen[key] >= 3):
                cuts.append(first_dup[key])
                break
        prev = key
    return min(cuts) if cuts else None


def trim_loop(text, cut):
    return re.sub(r"(?:\s*\[NL\])+\s*$", "", text[:cut]).rstrip()


class LoopAndLengthStop(StoppingCriteria):
    """Per-sequence stop: the sequence's own output limit, or a loop (checked whenever the newest
    token ends a sentence or line). Works for greedy and beam search: rows are grouped per
    example (1 row each in greedy, 2 x beams candidates each in beam search)."""

    def __init__(self, tok, limits, stats, unit_end, from_model=lambda t: t):
        self.tok, self.limits, self.stats, self.unit_end = tok, limits, stats, unit_end
        self.from_model = from_model

    def __call__(self, input_ids, scores, **kwargs):
        n = input_ids.shape[0]
        per = max(1, n // len(self.limits))
        gen_len = input_ids.shape[1] - 1  # minus the decoder start token
        last = input_ids[:, -1].tolist()
        done = [False] * n
        for r in range(n):
            ex = min(r // per, len(self.limits) - 1)
            if gen_len >= self.limits[ex]:
                done[r] = True
            elif last[r] < len(self.unit_end) and self.unit_end[last[r]]:
                text = self.from_model(self.tok.decode(input_ids[r], skip_special_tokens=True))
                done[r] = find_loop(text, self.stats[ex]) is not None
        return torch.tensor(done, dtype=torch.bool, device=input_ids.device)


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
    ap.add_argument("--instruction", choices=["none", "short", "full", "concise", "concise_v2"],
                    help="override; must match training (read from training_summary.json)")
    ap.add_argument("--num-beams", type=int, default=1,
                    help="1 = greedy (default: ~6x faster on CPU than 4 beams, same held-out marker match "
                         "for the v2 Flan-T5 model)")
    ap.add_argument("--no-repeat-ngram-size", type=int, default=0,
                    help="block repeated n-grams (e.g. 6); 0 = off. Can drop legitimately repeated "
                         "markers; the loop guard is usually the better fix")
    ap.add_argument("--max-new-tokens", type=int,
                    help="cap on the per-input output limit (default: the model's training max target length)")
    ap.add_argument("--max-source-len", type=int,
                    help="truncate model inputs (each chunk) above this (default: training max input length)")
    ap.add_argument("--chunk-tokens", type=int, default=200,
                    help="max response tokens per chunk when a response is split (default 200: best of 150-400 "
                         "on long test inputs for both LongT5 and Flan-T5)")
    ap.add_argument("--use-question", action="store_true",
                    help="pass questions even if the model was trained without them (the v1/v2 data has none)")
    ap.add_argument("--no-chunk", action="store_true",
                    help="never split long responses (they are truncated at --max-source-len instead)")
    ap.add_argument("--no-loop-guard", action="store_true", help="don't stop or trim repeating outputs")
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
        self.trained_source_len = targs.get("max_source_len") or 512  # chunk responses longer than this
        # Questions only for models trained with them. Summaries written before question_rate was
        # recorded come from data without questions (t5_train.jsonl and t5_train_V2.jsonl have none).
        self.use_question = a.use_question or info.get("question_rate", 0) > 0
        self.question_note_shown = False
        a.max_source_len = a.max_source_len or self.trained_source_len
        a.max_new_tokens = a.max_new_tokens or targs.get("max_target_len") or 320
        self.instruction = a.instruction or (trained if trained in self.tpl.INSTRUCTIONS else "short")
        if a.instruction and trained and a.instruction != trained:
            print(f"WARNING: model was trained with instruction '{trained}', using '{a.instruction}'")
        self.device = ("cuda" if torch.cuda.is_available() else
                       "mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(a.model)
        # T5Gemma (train_t5gemma.py): chat-template input, real newlines, no added placeholder tokens.
        self.t5gemma = info.get("architecture") == "t5gemma"
        self.chat = info.get("prompt_format") == "chat"
        self.native_nl = info.get("newlines") == "native"
        self.raw = info.get("masking") == "none"             # unmasked training data (T5Gemma)
        self.nl_scope = info.get("nl_scope", "all")          # older T5Gemma models converted [NL] everywhere
        load_kwargs = {"attn_implementation": "eager"} if self.t5gemma else {}  # no SDPA (softcapping)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(a.model, dtype=torch.float32, **load_kwargs)
        self.model = self.model.to(self.device).eval()
        if not self.t5gemma:
            missing = [t for t in ("[NL]", "[CIT1]") if t not in self.tok.get_vocab()]
            if missing:
                sys.exit(f"Tokenizer lacks the placeholder tokens {missing}; is this the fine-tuned model?")
        self.stop_ids = [self.tok.eos_token_id]
        eot = self.tok.convert_tokens_to_ids("<end_of_turn>") if self.chat else None
        if isinstance(eot, int) and eot != self.tok.unk_token_id:
            self.stop_ids.append(eot)
        # Token ids that end a sentence or line: the loop guard only checks after these.
        pieces = self.tok.convert_ids_to_tokens(list(range(len(self.tok))))
        self.unit_end = [bool(p) and (p == "[NL]" or "\n" in p or any(c in p for c in ".!?")) for p in pieces]
        chunking = "off" if a.no_chunk else f"above {self.trained_source_len} input tokens, {a.chunk_tokens} per chunk"
        print(f"model: {a.model}  device: {self.device}  instruction: {self.instruction}  beams: {a.num_beams}  "
              f"questions: {'used' if self.use_question else 'ignored (model trained without them)'}\n"
              f"  max input {a.max_source_len} / output {a.max_new_tokens} tokens; chunking {chunking}; "
              f"loop guard {'off' if a.no_loop_guard else 'on'}", file=sys.stderr)

    def ntok(self, text):
        return len(self.tok(text, verbose=False)["input_ids"])

    def build(self, raw, question):
        """Template input for one response (chunk): masked as in training, or as written."""
        if self.raw:
            return self.tpl.build_input(raw, question or None, self.instruction, masked=False)
        return self.tpl.build_input(raw, question or None, self.instruction)  # older template copies: no masked=

    def model_text(self, text):
        """Template input -> the text the model was trained on (same for Flan-T5/LongT5)."""
        if self.native_nl and not self.raw:
            prefix = self.tpl.INSTRUCTIONS[self.instruction] + " "
            if self.nl_scope == "response" and text.startswith(prefix):  # the instruction keeps its "[NL]"
                text = prefix + re.sub(r" ?\[NL\] ?", "\n", text[len(prefix):])
            else:
                text = re.sub(r" ?\[NL\] ?", "\n", text)
        if self.chat:
            text = self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                add_generation_prompt=True)
        return text

    def from_model(self, text):
        """Model output -> masked template text: real newlines back to [NL] (T5Gemma)."""
        return re.sub(r"[ \t]*\n[ \t]*", " [NL] ", text).strip() if self.native_nl or self.raw else text

    def ntok_model(self, text):
        """Tokens of a template input as the model sees it."""
        return len(self.tok(self.model_text(text), add_special_tokens=not self.chat, verbose=False)["input_ids"])

    def plan(self, response, question):
        """Split a response into [(raw chunk, separator after it)]; one chunk if it fits."""
        response = response.strip()
        build = lambda text: self.build(text, question)[0]
        if self.a.no_chunk or self.ntok_model(build(response)) <= self.trained_source_len:
            return [(response, "")]
        # Budget on the response only: the instruction (and any question) is the same in every chunk.
        fits = lambda text: self.ntok(text if self.raw else self.tpl.mask(text)[0]) <= self.a.chunk_tokens

        def pieces(text, sep, level):
            """Pieces that fit (or can't be split further), keeping the separators."""
            if fits(text) or level == len(_SPLITS):
                return [(text, sep)]
            parts = split_keep(text, _SPLITS[level])
            if len(parts) == 1:
                return pieces(text, sep, level + 1)
            out = []
            for k, (p, s) in enumerate(parts):
                out += pieces(p, s if k < len(parts) - 1 else sep, level + 1)
            return out

        chunks, cur, cur_sep = [], "", ""
        for text, sep in pieces(response, "", 0):
            cand = cur + cur_sep + text if cur else text
            if cur and not fits(cand):
                chunks.append((cur, cur_sep))
                cur, cur_sep = text, sep
            else:
                cur, cur_sep = cand, sep
        chunks.append((cur, cur_sep))
        return chunks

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
        """Rewrite a list of responses. Returns dicts with output, marker_issues, truncated,
        hit_max_new_tokens, loop_trimmed, chunks, needs_review and input."""
        questions = questions or [None] * len(responses)
        if not self.use_question:
            if any(questions) and not self.question_note_shown:
                print("note: this model was trained without questions, so questions are ignored "
                      "(--use-question to pass them anyway)", file=sys.stderr)
                self.question_note_shown = True
            questions = [None] * len(responses)
        jobs = []  # one per chunk
        plans = [self.plan(r, q) for r, q in zip(responses, questions)]
        for i, (chunks, q) in enumerate(zip(plans, questions)):
            for raw, _ in chunks:
                text, mapping = self.build(raw, q)
                # Not text.split(" response: "): the concise instructions contain "response:" too.
                masked_resp = self.from_model(raw.strip()) if self.raw else self.tpl.mask(raw)[0]
                resp_len = self.ntok(raw.strip() if self.raw else masked_resp)
                marker_only = (not self.tpl._CIT.sub("", self.tpl._CARD.sub("", raw)).replace(self.tpl._DISC, "").strip()
                               if self.raw else
                               re.fullmatch(r"(?:\s|\[NL\]|" + _PH + r")*", masked_resp) is not None)
                job = {"resp": i, "raw": raw, "text": text, "mapping": mapping,
                       "n_in": self.ntok_model(text), "stats": text_stats(masked_resp),
                       "limit": min(self.a.max_new_tokens,
                                    math.ceil(OUTPUT_RATIO * resp_len) + OUTPUT_EXTRA),
                       "marker_only": marker_only}
                jobs.append(job)
        todo = [j for j in jobs if not j["marker_only"]]
        for j in jobs:
            if j["marker_only"]:  # nothing to rewrite: a card, citation or disclaimer on its own
                j.update(output=j["raw"].strip(), invented=[], looped=False, hit=False, echo=False)
        # Longest first, so each batch pads to a similar length and has similar output limits.
        todo.sort(key=lambda j: -j["n_in"])
        for start in range(0, len(todo), self.a.batch_size):
            batch = todo[start : start + self.a.batch_size]
            enc = self.tok([self.model_text(j["text"]) for j in batch], return_tensors="pt", padding=True,
                           truncation=True, max_length=self.a.max_source_len, add_special_tokens=not self.chat)
            limits = [j["limit"] for j in batch]
            stop = StoppingCriteriaList()
            if not self.a.no_loop_guard:
                stop.append(LoopAndLengthStop(self.tok, limits, [j["stats"] for j in batch], self.unit_end,
                                              self.from_model))
            out = self.model.generate(**enc.to(self.device), num_beams=self.a.num_beams,
                                      max_new_tokens=max(limits), stopping_criteria=stop,
                                      no_repeat_ngram_size=self.a.no_repeat_ngram_size,
                                      eos_token_id=self.stop_ids)
            decoded = [self.from_model(t) for t in self.tok.batch_decode(out, skip_special_tokens=True)]
            for k, (j, text) in enumerate(zip(batch, decoded)):
                cut = None if self.a.no_loop_guard else find_loop(text, j["stats"])
                if cut is not None:
                    text = trim_loop(text, cut)
                echo = " | response: " in text or text.lstrip().startswith(self.tpl.TASK_PREFIX)
                output, invented = self.postprocess(text, j["mapping"])
                j.update(output=output, invented=invented, looped=cut is not None, echo=echo,
                         hit=cut is None and not set(self.stop_ids) & set(out[k].tolist()))

        results = []
        for i, chunks in enumerate(plans):
            mine = [j for j in jobs if j["resp"] == i]
            output = "".join(j["output"] + sep for j, (_, sep) in zip(mine, chunks)).strip()
            invented = sorted({p for j in mine for p in j["invented"]})
            issues = self.marker_issues(responses[i], output)
            if invented:
                issues = "; ".join(filter(None, [issues, f"removed invented {invented}"]))
            res = {"output": output, "input": "\n--- chunk ---\n".join(j["text"] for j in mine),
                   "marker_issues": issues, "chunks": len(mine),
                   "truncated": any(j["n_in"] > self.a.max_source_len for j in mine),
                   "hit_max_new_tokens": any(j["hit"] for j in mine),
                   "loop_trimmed": any(j["looped"] for j in mine),
                   "prompt_echo": any(j["echo"] for j in mine)}
            res["needs_review"] = bool(res["marker_issues"] or res["truncated"] or res["hit_max_new_tokens"]
                                       or res["loop_trimmed"] or res["prompt_echo"])
            results.append(res)
        return results


def show(res, show_input):
    if show_input:
        print("INPUT:\n" + res["input"] + "\n")
    if res["chunks"] > 1:
        print(f"(long response: rewritten in {res['chunks']} chunks)", file=sys.stderr)
    print("REWRITE:\n" + res["output"])
    for flag, msg in (("marker_issues", f"markers: {res['marker_issues']}"),
                      ("truncated", "input was longer than --max-source-len and got truncated"),
                      ("loop_trimmed", "the output started repeating itself; the repetition was cut off"),
                      ("prompt_echo", "the output contains template text (the model echoed its input)"),
                      ("hit_max_new_tokens", "output hit its length limit and may be cut off")):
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
    cols = {a.output_col: "output", "marker_issues": "marker_issues", "input_truncated": "truncated",
            "loop_trimmed": "loop_trimmed", "prompt_echo": "prompt_echo", "hit_length_limit": "hit_max_new_tokens",
            "chunks": "chunks",
            "needs_review": "needs_review"}
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields + [c for c in cols if c not in fields])
        w.writeheader()
        for i, row in enumerate(rows):
            r = results.get(i)
            for col, key in cols.items():
                row[col] = r[key] if r else ""
            w.writerow(row)
    count = lambda key: sum(bool(r[key]) for r in results.values())
    print(f"wrote {out_path}: {len(results)} rewrites, {count('needs_review')} need review "
          f"({count('marker_issues')} marker issues, {count('loop_trimmed')} loops trimmed, {count('prompt_echo')} prompt echoes, "
          f"{count('hit_max_new_tokens')} hit the length limit, {count('truncated')} truncated inputs); "
          f"{sum(r['chunks'] > 1 for r in results.values())} long responses were chunked", file=sys.stderr)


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
