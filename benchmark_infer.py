# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch>=2.5",
#     "transformers>=5.0,<6",
#     "sentencepiece",
#     "huggingface_hub>=1.0",
# ]
# ///
"""Inference speed: CPU vs GPU (CUDA or MPS) for a fine-tuned compliance rewriter.

Times the same held-out examples (the training split, seed 13) on every device, with greedy
decoding and beam search, and checks that the outputs keep the right markers. A "long" set (LongT5 only) joins
3 held-out responses (about 600-1,200 input tokens) to show how latency grows with input length.
Outputs that loop run to the output limit and take longer; the "hit the output limit" count shows them.

    # Colab (after the training notebook, or with the HF_TOKEN secret set for a private repo)
    !python benchmark_infer.py --model outputs/long-t5-local-base-compliance-rewriter/final
    !python benchmark_infer.py --model Omarmahmoud83/long-t5-local-base-compliance-rewriter

    # Mac
    uv run benchmark_infer.py --model outputs/long-t5-colab-v2/final

Results are printed as a table and saved to benchmark_results.csv. Colab's free CPU runtime
has only 2 vCPUs, so the CPU numbers there are much slower than a production CPU server.
"""
import argparse
import csv
import json
import math
import os
import random
import re
import statistics
import sys
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

PH = re.compile(r"\[(?:CIT\d+|CARD\d+|DISC)\]")
PARA = " [NL]  [NL] "


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model folder or Hub repo id")
    ap.add_argument("--data", default="t5_train_V2.jsonl", help="JSONL the model was trained on")
    ap.add_argument("--devices", default="auto", help="comma list of cpu,cuda,mps (default: cpu + any GPU)")
    ap.add_argument("--beams", default="1,4", help="comma list of beam sizes")
    ap.add_argument("--n", type=int, default=16, help="examples per set on GPU")
    ap.add_argument("--cpu-n", type=int, default=6, help="examples per set on CPU (CPU is slow)")
    ap.add_argument("--batch-size", type=int, default=8, help="batch size for the throughput test (GPU only)")
    ap.add_argument("--no-long", action="store_true", help="skip the long-input set")
    ap.add_argument("--threads", type=int, help="CPU threads (default: torch's choice)")
    ap.add_argument("--out", default="benchmark_results.csv")
    return ap.parse_args()


def held_out(path, seed=13, ratio=0.05):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r.get("input_text") and r.get("target_text")]
    random.Random(seed).shuffle(rows)
    return rows[: max(1, int(len(rows) * ratio))]


def long_inputs(rows, k, rng):
    """Join 3 responses under the first one's instruction/question. For timing only (the markers
    are not renumbered, so no marker check on this set)."""
    out = []
    for _ in range(k):
        parts = rng.sample(rows, 3)
        pre = parts[0]["input_text"].split(" response: ", 1)[0]
        resp = PARA.join(p["input_text"].split(" response: ", 1)[1] for p in parts)
        out.append({"input_text": f"{pre} response: {resp}", "target_text": None})
    return out


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def run(model, tok, device, texts, beams, max_in, max_out, batch_size=1):
    """Returns (seconds per batch list, outputs, generated token counts)."""
    times, outs, ntoks = [], [], []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i : i + batch_size], return_tensors="pt", padding=True, truncation=True,
                  max_length=max_in).to(device)
        sync(device)
        t = time.perf_counter()
        with torch.inference_mode():
            gen = model.generate(**enc, num_beams=beams, max_new_tokens=max_out)
        sync(device)
        times.append(time.perf_counter() - t)
        outs += tok.batch_decode(gen, skip_special_tokens=True)
        ntoks += [(g != tok.pad_token_id).sum().item() for g in gen]
    return times, outs, ntoks


def main():
    a = parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.devices == "auto":
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else []) + \
                  (["mps"] if torch.backends.mps.is_available() else [])
    else:
        devices = a.devices.split(",")
    beams = [int(b) for b in a.beams.split(",")]

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model, dtype=torch.float32).eval()
    summary_args = {}
    if os.path.isdir(a.model) and os.path.exists(os.path.join(a.model, "training_summary.json")):
        summary_args = json.load(open(os.path.join(a.model, "training_summary.json"))).get("args", {})
    max_in = summary_args.get("max_source_len", 512)
    max_out = summary_args.get("max_target_len", 320)
    long_ok = model.config.model_type == "longt5" and not a.no_long

    rows = held_out(a.data)
    rng = random.Random(0)
    normal = rng.sample(rows, max(a.n, a.cpu_n))
    sets = {"normal": (normal, max_in, max_out)}
    if long_ok:
        sets["long"] = (long_inputs(rows, max(a.n, a.cpu_n), rng), 4096, 1024)
    elif not a.no_long:
        print("note: long-input set skipped (only for LongT5; T5/Flan-T5 is limited to 512 input tokens)")

    cpu_name = ""
    try:
        cpu_name = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    print(f"model: {a.model} ({model.config.model_type}), torch {torch.__version__}")
    print(f"cpu: {os.cpu_count()} logical cores, torch threads {torch.get_num_threads()} {cpu_name}")
    if torch.cuda.is_available():
        print(f"gpu: {torch.cuda.get_device_name(0)}")
    for name, (rs, mi, mo) in sets.items():
        lens = [len(tok(r["input_text"]).input_ids) for r in rs]
        print(f"set '{name}': {len(rs)} examples, input tokens median {statistics.median(lens):.0f} "
              f"(max {max(lens)}), input limit {mi}, output limit {mo}")

    results = []
    for device in devices:
        model.to(device)
        n = a.cpu_n if device == "cpu" else a.n
        run(model, tok, device, ["warm up " * 20], 1, 64, 8)  # load kernels before timing
        for set_name, (rs, mi, mo) in sets.items():
            texts = [r["input_text"] for r in rs[:n]]
            for b in beams:
                t, outs, nt = run(model, tok, device, texts, b, mi, mo)
                mm = None
                if rs[0]["target_text"] is not None:
                    mm = sum(set(PH.findall(o)) == set(PH.findall(r["target_text"]))
                             for o, r in zip(outs, rs)) / len(outs)
                res = {"device": device, "set": set_name, "beams": b, "batch": 1, "n": len(texts),
                       "mean_s": statistics.mean(t), "median_s": statistics.median(t),
                       "p90_s": sorted(t)[math.ceil(0.9 * len(t)) - 1],
                       "out_tokens": statistics.mean(nt), "tokens_per_s": sum(nt) / sum(t),
                       "examples_per_s": len(texts) / sum(t), "marker_match": mm,
                       "hit_limit": sum(x >= mo for x in nt)}
                results.append(res)
                print(f"  {device:4s} {set_name:6s} beams={b} batch=1  {res['mean_s']:6.2f} s/response "
                      f"(median {res['median_s']:.2f}, p90 {res['p90_s']:.2f})  "
                      f"{res['out_tokens']:.0f} tokens out, {res['hit_limit']}/{len(texts)} hit the output limit"
                      + (f", markers {mm:.0%}" if mm is not None else ""),
                      flush=True)
                if device != "cpu" and a.batch_size > 1:
                    t, outs, nt = run(model, tok, device, texts, b, mi, mo, a.batch_size)
                    res = {"device": device, "set": set_name, "beams": b, "batch": a.batch_size, "n": len(texts),
                           "mean_s": sum(t) / len(texts), "median_s": None, "p90_s": None,
                           "out_tokens": statistics.mean(nt), "tokens_per_s": sum(nt) / sum(t),
                           "examples_per_s": len(texts) / sum(t), "marker_match": None,
                           "hit_limit": sum(x >= mo for x in nt)}
                    results.append(res)
                    print(f"  {device:4s} {set_name:6s} beams={b} batch={a.batch_size}  "
                          f"{res['examples_per_s']:6.2f} responses/s ({res['mean_s']:.2f} s/response amortised)",
                          flush=True)
        model.to("cpu")
        if device == "cuda":
            torch.cuda.empty_cache()

    print("\nSummary (seconds per response; batch 1 unless noted):")
    keys = sorted({(r["set"], r["beams"], r["batch"]) for r in results})
    print(f"{'set':8s}{'beams':>6s}{'batch':>6s}" + "".join(f"{d:>10s}" for d in devices) +
          ("   GPU speed-up" if len(devices) > 1 else ""))
    for s, b, bs in keys:
        vals = {r["device"]: r["mean_s"] for r in results if (r["set"], r["beams"], r["batch"]) == (s, b, bs)}
        line = f"{s:8s}{b:>6d}{bs:>6d}" + "".join(f"{vals[d]:>10.2f}" if d in vals else f"{'-':>10s}"
                                                  for d in devices)
        gpu = next((d for d in devices if d != "cpu" and d in vals), None)
        if "cpu" in vals and gpu:
            line += f"   {vals['cpu'] / vals[gpu]:.1f}x"
        print(line)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
