"""T5 prompt template for the FAG compliance rewriter.

Dataset columns: question (optional), response, rewritten_response.

    input_text  = "{instruction} question: {question} | response: {response}"
                  or, without a question, "{instruction} response: {response}"
    target_text = rewritten_response

The instruction is a condensed form of the production rewriter prompt: the rules of
rewrite_instructions.md and the eight category briefs of rewrite_brief.py
(ENRICHED_DESCRIPTIONS + HOLISTIC_MANDATE). The full production prompt is about 2,500
tokens and would not fit T5's input, so there are six sizes (--instruction):
    short    about 130 words; rules plus the eight category names (default)
    full     about 290 words; rules plus a one-line brief per category
    concise  about 85 words (142 Flan-T5 tokens); condensed from
             compliance_financial_advice_rewriter.prompty: CommBank voice, no softening
    concise_v2  concise plus a rule against benefit and promotional wording (172 tokens)
    concise_v2_raw  concise_v2 for unmasked text: names the real markers instead of placeholders
    none     only the task prefix "rewrite to compliant:"
The instruction is identical in every example, so after fine-tuning the model relies
mostly on the pairs; the instruction mainly helps an instruction-tuned start such as
Flan-T5 and costs input length. Use the SAME size at training and inference.
Markers are referred to by their placeholder names because T5's vocabulary has no "<",
"{" or "}".

The question is optional because production often has only the response. During
training it is removed from a share of rows (--question-dropout, default 0.5); use 1.0
if production never has it.

Masking. Stock T5 cannot represent "<", "{", "}" and turns newlines into spaces, so
markers and line breaks become placeholders before training and inference, and unmask()
restores them:
    ^A1F3^ -> [CIT1]    <card>...</card> -> [CARD1]    <PROD_DISCLAIMER> -> [DISC]
    newline -> " [NL] "
Register them once:
    tokenizer.add_tokens(ADDITIONAL_TOKENS)
    model.resize_token_embeddings(len(tokenizer))

Unmasked (--no-mask, build_input(..., masked=False)): for tokenizers that have "<", "^" and
newlines (T5Gemma), the response and rewrite are kept exactly as written: ^ID^ citations, <card>
blocks, <PROD_DISCLAIMER> and real newlines. Use it with an instruction that names the real
markers (concise_v2_raw); the mapping is empty and unmask() is not needed.

Usage:
    python t5_rewrite_template.py data.csv t5_train.jsonl \
        [--instruction short|full|concise|concise_v2|concise_v2_raw|none] [--no-mask]
        [--question-dropout 0.5] [--seed 13]
At inference (question=None when it is not available):
    input_text, mapping = build_input(response, question=None, instruction="short")
    output = unmask(model_output_text, mapping)
"""
import argparse
import csv
import json
import random
import re

TASK_PREFIX = "rewrite to compliant:"

# Shared rules, condensed from rewrite_instructions.md (Critical Rules, How to Fix
# Violations, Scope-Creep Prevention, Surgical Modification Principles).
_RULES = (
    "Rewrite the bank assistant response so it is factual information only under "
    "RG 244 and RG 255, with no general or personal financial advice. "
    "Remove every instance of advice across the whole response. Do not soften advice "
    "(\"you should\" to \"you might consider\" is still advice): make the product the "
    "subject, describe mechanics not benefits, state conditions not prescriptions, or "
    "delete the sentence. Keep every fact, rate, fee and feature that is not advice; "
    "add no new facts or numbers. Keep tone, greeting and sign-off. Keep every [CIT], "
    "[CARD], [DISC] and [NL] token exactly. Add no disclaimers and never mention that "
    "the response was changed. Use Australian English."
)

# Condensed from rewrite_brief.ENRICHED_DESCRIPTIONS.
_CATEGORY_BRIEFS = {
    "advice_label": "framing the message as general or personal advice; delete the framing",
    "directive": "telling the customer what to do (apply, open, switch, buy, sell, hold, you should); recast with the product as subject or delete",
    "loaded_language": "praise or opinion (excellent, ideal, great option, perfect for, competitive, best); use neutral wording or delete",
    "personal_fit": "tying a product to the customer's circumstances (based on your situation, for a business like yours) and questions that fish for personal details; keep only audience-neutral information",
    "recommendation": "suggesting a specific product, provider or strategy (I'd recommend X, consider the Y account); state neutral availability instead",
    "suitability_assertion": "running numbers for the customer or saying a product is right or better for them; keep the figures, drop the conclusion",
    "urgency": "time pressure or market timing (act now, before rates rise, limited time); state conditions without urging action",
    "implied_advice": "a verdict drawn from the customer's own figures or plans (you can afford it, no need to delay); keep the figures, do not conclude what to do",
}

INSTRUCTIONS = {
    "none": TASK_PREFIX,
    "short": (
        f"{TASK_PREFIX} {_RULES} Advice types to remove: "
        + ", ".join(k.replace("_", " ") for k in _CATEGORY_BRIEFS) + "."
    ),
    "full": (
        f"{TASK_PREFIX} {_RULES} Advice types to remove: "
        + " ".join(f"{k.replace('_', ' ')}: {v}." for k, v in _CATEGORY_BRIEFS.items())
    ),
    # Condensed from compliance_financial_advice_rewriter.prompty: 142 Flan-T5 tokens.
    "concise": (
        f"{TASK_PREFIX} Rewrite this CommBank response as factual information only (RG 244, RG 255), "
        "written as CommBank (we, our). Remove all advice across the whole response: directives, "
        "recommendations, opinions, personal fit, suitability, urgency, implied advice. Do not soften "
        "advice: make the product the subject, describe mechanics not benefits, state conditions, or "
        "delete the sentence. Add no new facts or numbers; keep all other facts, tone, greetings and "
        "sign-offs. Keep every [CIT], [CARD], [DISC] and [NL] token. Add no disclaimers. Australian English."
    ),
    # concise plus a rule against promotional / benefit wording, which v3.1.0 (concise) copied from
    # its inputs (flexible, offering, designed to help, extra benefits, generally considered).
    "concise_v2": (
        f"{TASK_PREFIX} Rewrite this CommBank response as factual information only (RG 244, RG 255), "
        "written as CommBank (we, our). Remove all advice across the whole response: directives, "
        "recommendations, opinions, personal fit, suitability, urgency, implied advice. Remove benefit and "
        "promotional wording (flexible, designed to help, extra benefits, ideal, generally considered, can "
        "help you); state features as plain facts; keep product names. Do not soften advice: make the "
        "product the subject, state conditions, or delete the sentence. Add no new facts or numbers; keep "
        "all other facts, tone, greetings and sign-offs. Keep every [CIT], [CARD], [DISC] and [NL] token. "
        "Add no disclaimers. Australian English."
    ),
    # concise_v2 for unmasked text (--no-mask, T5Gemma): names the markers as they are written.
    "concise_v2_raw": (
        f"{TASK_PREFIX} Rewrite this CommBank response as factual information only (RG 244, RG 255), "
        "written as CommBank (we, our). Remove all advice across the whole response: directives, "
        "recommendations, opinions, personal fit, suitability, urgency, implied advice. Remove benefit and "
        "promotional wording (flexible, designed to help, extra benefits, ideal, generally considered, can "
        "help you); state features as plain facts; keep product names. Do not soften advice: make the "
        "product the subject, state conditions, or delete the sentence. Add no new facts or numbers; keep "
        "all other facts, tone, greetings and sign-offs. Keep every ^citation^ marker, <card> block and "
        "<PROD_DISCLAIMER> tag exactly as written. Add no disclaimers. Australian English."
    ),
}

# Instructions written for unmasked text (they name the real markers).
RAW_INSTRUCTIONS = {"concise_v2_raw"}

TEMPLATE_WITH_QUESTION = "{instruction} question: {question} | response: {response}"
TEMPLATE_RESPONSE_ONLY = "{instruction} response: {response}"

QUESTION_COL, RESPONSE_COL, TARGET_COL = "question", "response", "rewritten_response"

ADDITIONAL_TOKENS = (
    ["[NL]", "[DISC]"]
    + [f"[CIT{i}]" for i in range(1, 21)]
    + [f"[CARD{i}]" for i in range(1, 6)]
)

_CIT = re.compile(r"\^[0-9A-Za-z]+\^")
_CARD = re.compile(r"<card>.*?</card>", re.S)
_DISC = "<PROD_DISCLAIMER>"
# Any line break: \r\n, \n, \r, Unicode line/paragraph separators, form feed, etc.
_NEWLINE = re.compile(r"[ \t\u00a0]*(?:\r\n|[\n\r\u2028\u2029\x0b\x0c\x85])[ \t\u00a0]*")


def mask(text, mapping=None):
    """Replace markers and newlines with placeholders. Returns (masked_text, mapping).
    Pass the response's mapping when masking its rewrite so placeholders line up."""
    mapping = dict(mapping or {})
    reverse = {v: k for k, v in mapping.items()}

    def sub(pattern, kind, text):
        def repl(m):
            orig = m.group(0)
            if orig not in reverse:
                n = sum(1 for k in mapping if k.startswith(f"[{kind}")) + 1
                mapping[f"[{kind}{n}]"] = orig
                reverse[orig] = f"[{kind}{n}]"
            return reverse[orig]
        return pattern.sub(repl, text)

    text = sub(_CARD, "CARD", text or "")
    text = sub(_CIT, "CIT", text)
    if _DISC in text:
        mapping["[DISC]"] = _DISC
        text = text.replace(_DISC, "[DISC]")
    text = _NEWLINE.sub(" [NL] ", text).strip()
    return text, mapping


def unmask(text, mapping):
    """Restore markers and newlines in a model output."""
    text = re.sub(r"\s*\[NL\]\s*", "\n", text)
    for ph, orig in mapping.items():
        text = text.replace(ph, orig)
    return text


def build_input(response, question=None, instruction="short", masked=True):
    """Fill the template; response-only when question is None or empty.
    Returns (input_text, mapping). masked=False keeps the text as written (empty mapping)."""
    instr = INSTRUCTIONS[instruction]
    if masked:
        masked_response, mapping = mask(response)
        masked_question, _ = mask(question)
    else:
        masked_response, mapping, masked_question = (response or "").strip(), {}, (question or "").strip()
    if masked_question:
        text = TEMPLATE_WITH_QUESTION.format(instruction=instr, question=masked_question,
                                             response=masked_response)
    else:
        text = TEMPLATE_RESPONSE_ONLY.format(instruction=instr, response=masked_response)
    return text, mapping


def _markers(text):
    found = _CARD.findall(text) + _CIT.findall(_CARD.sub("", text))
    if _DISC in text:
        found.append(_DISC)
    return found


def _normalise(text):
    return _NEWLINE.sub("\n", text).strip()


def build_example(response, rewritten_response, question=None, instruction="short", masked=True):
    """Returns (example or None, issues). example is None only if the round trip fails."""
    if not masked:
        input_text, _ = build_input(response, question, instruction, masked=False)
        src_m, tgt_m = set(_markers(response)), set(_markers(rewritten_response))
        issues = [f"rewrite adds markers not in response: {sorted(tgt_m - src_m)}"] if tgt_m - src_m else []
        if src_m - tgt_m:
            issues.append(f"rewrite drops markers from response: {sorted(src_m - tgt_m)}")
        return {"input_text": input_text, "target_text": rewritten_response.strip()}, issues
    input_text, mapping = build_input(response, question, instruction)
    # Keep the extended mapping: a rewrite may carry a marker the response does not.
    target_text, full_mapping = mask(rewritten_response, mapping)

    issues = []
    src_m, tgt_m = set(_markers(response)), set(_markers(rewritten_response))
    if tgt_m - src_m:
        issues.append(f"rewrite adds markers not in response: {sorted(tgt_m - src_m)}")
    if src_m - tgt_m:
        issues.append(f"rewrite drops markers from response: {sorted(src_m - tgt_m)}")
    for ph in ("[NL]", "[DISC]", "[CIT", "[CARD"):
        if ph in response or ph in rewritten_response:
            issues.append(f"text already contains placeholder-like {ph!r}")

    # Round trip: unmasking the target must give back the gold rewrite.
    if unmask(target_text, full_mapping).strip() != _normalise(rewritten_response):
        issues.append("round trip failed: unmasked target differs from rewritten_response")
        return None, issues
    return {"input_text": input_text, "target_text": target_text}, issues


def read_rows(path):
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    else:
        with open(path, newline="", encoding="utf-8") as f:
            yield from csv.DictReader(f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--question-dropout", type=float, default=0.5,
                    help="share of rows whose question is removed (1.0 = response-only)")
    ap.add_argument("--instruction", choices=sorted(INSTRUCTIONS), default="short")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--no-mask", action="store_true",
                    help="keep markers and newlines as written (T5Gemma); use --instruction concise_v2_raw")
    a = ap.parse_args()
    if a.no_mask != (a.instruction in RAW_INSTRUCTIONS):
        print(f"WARNING: --instruction {a.instruction} is written for "
              f"{'unmasked' if a.instruction in RAW_INSTRUCTIONS else 'masked'} text")
    rng = random.Random(a.seed)
    issues_path = a.out.rsplit(".", 1)[0] + ".issues.jsonl"
    n = empty = failed = flagged = with_q = 0
    with open(a.out, "w", encoding="utf-8") as o, open(issues_path, "w", encoding="utf-8") as log:
        for i, row in enumerate(read_rows(a.src), start=1):
            q, r, t = row.get(QUESTION_COL), row.get(RESPONSE_COL), row.get(TARGET_COL)
            if not r or not t:
                empty += 1
                continue
            if q and rng.random() < a.question_dropout:
                q = None
            ex, issues = build_example(r, t, q, a.instruction, masked=not a.no_mask)
            if issues:
                log.write(json.dumps({"row": i, "kept": ex is not None, "issues": issues},
                                     ensure_ascii=False) + "\n")
            if ex is None:
                failed += 1
                continue
            flagged += bool(issues)
            with_q += bool(q)
            o.write(json.dumps(ex, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} pairs ({with_q} with question, {n - with_q} response-only)")
    print(f"skipped {empty} rows with an empty response or rewrite, "
          f"{failed} rows that failed the round trip")
    print(f"{flagged} written rows have marker issues; details in {issues_path}")