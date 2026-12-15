"""Automatic quality checks for generated rewrites, used during training (train_t5.py runs them
on a fixed validation subset after each epoch) and available to evaluation scripts.

All functions work on masked text: placeholders ([CITn], [CARDn], [DISC], [NL]) as produced by
t5_rewrite_template.mask(). Each check compares a prediction with its source response and the
reference rewrite. These are cheap proxies to catch bad checkpoints; they don't judge compliance.
Compliance (Flip Rate) is evaluated separately, after training.

    from quality_metrics import score
    metrics, per_example = score(sources, targets, predictions, hit_limit)
"""
import re
from collections import Counter
from difflib import SequenceMatcher

PH = re.compile(r"\[(?:CIT\d+|CARD\d+|DISC)\]")
_NL = re.compile(r"\s*\[NL\]\s*")
# Facts: money, percentages, plain numbers (with units such as "p.a." left out), URLs.
_NUMBER = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")
_LIST_NUMBER = re.compile(r"(?:^|\[NL\])\s*\d{1,2}[.)]\s")
_URL = re.compile(r"https?://[^\s)\]]+")
_LINK_TEXT = re.compile(r"\[([^\]\[]+)\]\(")
_UNIT_SEP = re.compile(r"(?<=[.!?])\s+|\s*\[NL\]\s*")


def _plain(text):
    """Text without placeholders, single-spaced."""
    return " ".join(_NL.sub(" ", PH.sub(" ", text)).split())


def facts(text):
    """Set of factual tokens: numbers/amounts/rates, URLs and link texts (product names)."""
    body = _LIST_NUMBER.sub(" ", text)
    nums = {n.replace(",", "").rstrip(".") for n in _NUMBER.findall(_URL.sub(" ", body))}
    return nums | set(_URL.findall(text)) | {t.strip().lower() for t in _LINK_TEXT.findall(text)}


def _numbers(text):
    body = _LIST_NUMBER.sub(" ", _URL.sub(" ", text))
    return {n.replace(",", "").rstrip(".") for n in _NUMBER.findall(body)}


def _units(text):
    return [" ".join(u.lower().split()).rstrip(" .!?") for u in _UNIT_SEP.split(text)]


def has_repetition(pred, source):
    """A sentence/line of 5+ words more often than in the source, or 4+ [NL] in a row (more than
    the source has)."""
    src = Counter(u for u in _units(source) if len(u.split()) >= 5)
    out = Counter(u for u in _units(pred) if len(u.split()) >= 5)
    if any(c > max(1, src[u]) for u, c in out.items()):
        return True
    run = lambda t: max((len(re.findall(r"\[NL\]", m.group(0))) for m in re.finditer(r"(?:\s*\[NL\])+", t)), default=0)
    return run(pred) >= 4 and run(pred) > run(source)


def is_complete(pred, target, hit_limit):
    """Stopped on its own (end-of-sequence before the length limit) and is at least half as long
    as the reference, so neither cut off nor stopped early. (Ending punctuation isn't checked:
    valid rewrites end with sign-offs such as "Kind regards," or a name.)"""
    if hit_limit:
        return False
    return len(_plain(pred).split()) >= 0.5 * len(_plain(target).split())


def fluency_issues(pred):
    """Heuristic surface problems: doubled words, space before punctuation, lowercase sentence
    start, unbalanced brackets. A proxy only; it says nothing about tone or naturalness."""
    # Drop placeholders with the space before them ("fee [CIT1]." -> "fee."), and abbreviations
    # whose full stop isn't a sentence end.
    text = " ".join(_NL.sub(" ", re.sub(r"\s*" + PH.pattern, "", pred)).split())
    text = re.sub(r"\b(?:p\.a|e\.g|i\.e|etc|approx|incl|min|max|no|vs|Pty|Ltd|Mr|Ms|Dr|St)\.", "ABBR", text, flags=re.I)
    issues = []
    if re.search(r"\b(\w{2,})\s+\1\b", text, re.I) and not re.search(r"\b(\d+)\s+\1\b", text):
        issues.append("doubled word")
    if re.search(r"\s[,.;:!?](?:\s|$)", text):
        issues.append("space before punctuation")
    if re.search(r"[.!?]\s+[a-z]", text):
        issues.append("lowercase sentence start")
    if text.count("(") != text.count(")") or text.count("[") != text.count("]"):
        issues.append("unbalanced brackets")
    return issues


def _similarity(a, b):
    return SequenceMatcher(None, _plain(a).split(), _plain(b).split(), autojunk=False).ratio()


def score_one(source, target, pred, hit_limit=False):
    tf, pf = facts(target), facts(pred)
    novel = _numbers(pred) - _numbers(source) - _numbers(target)
    sim_ps, sim_ts = _similarity(pred, source), _similarity(target, source)
    return {
        "placeholder_set": set(PH.findall(pred)) == set(PH.findall(target)),
        "placeholder_order": PH.findall(pred) == PH.findall(target),
        "fact_recall": (len(tf & pf) / len(tf)) if tf else None,
        "novel_numbers": sorted(novel),
        "repetition": has_repetition(pred, source),
        "complete": is_complete(pred, target, hit_limit),
        "sim_pred_source": sim_ps,
        "sim_target_source": sim_ts,
        "over_edit": max(0.0, sim_ts - sim_ps),
        "unchanged": sim_ps >= 0.98 and sim_ts < 0.98,
        "sim_pred_target": _similarity(pred, target),
        "fluency_issues": fluency_issues(pred),
    }


def score(sources, targets, preds, hit_limit=None):
    """Aggregate metrics over a validation subset, plus the per-example details."""
    hit_limit = hit_limit or [False] * len(preds)
    per = [score_one(s, t, p, h) for s, t, p, h in zip(sources, targets, preds, hit_limit)]
    n = len(per)
    mean = lambda key: sum(x[key] for x in per) / n
    recalls = [x["fact_recall"] for x in per if x["fact_recall"] is not None]
    metrics = {
        # Placeholder preservation
        "placeholder_set_match": mean("placeholder_set"),
        "placeholder_order_match": mean("placeholder_order"),
        # Factual preservation
        "fact_recall": sum(recalls) / len(recalls) if recalls else 1.0,
        "novel_number_rate": sum(bool(x["novel_numbers"]) for x in per) / n,
        # Repetition and completeness
        "repetition_rate": mean("repetition"),
        "completeness": mean("complete"),
        # Minimal modification
        "sim_to_source": mean("sim_pred_source"),
        "reference_sim_to_source": mean("sim_target_source"),
        "over_edit": mean("over_edit"),
        "unchanged_rate": mean("unchanged"),
        "sim_to_reference": mean("sim_pred_target"),
        # Linguistic quality (heuristic proxy)
        "fluency_issue_rate": sum(bool(x["fluency_issues"]) for x in per) / n,
        "n": n,
    }
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}, per
