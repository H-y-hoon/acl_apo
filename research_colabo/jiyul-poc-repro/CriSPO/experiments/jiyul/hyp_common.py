# Shared helpers for the hypothesis loop (jiyul-poc-repro/실험 루프 규약.md).
#   record(...)   appends one row per (hypothesis, condition) to hyp/results.jsonl, the single results table
#   usage_log(m)  appends Claude token usage of one response to hyp/claude_usage.jsonl (cost is reported, not gated)
#   paired_boot   paired bootstrap 95% interval of mean(a - b)
# experiments/jiyul is not tracked by git, so a run is identified by the sha256 of the script file instead of a commit.
import datetime
import hashlib
import json
import os
import random
import statistics
import sys

HYP = "data/experiments/jiyul/hyp"
RESULTS = f"{HYP}/results.jsonl"
USAGE = f"{HYP}/claude_usage.jsonl"
# USD per million tokens (input, output), Sonnet 4.6 list price
PRICE = {"claude-sonnet-4-6": (3.0, 15.0)}


def _script():
    path = sys.modules["__main__"].__file__ if hasattr(sys.modules["__main__"], "__file__") else sys.argv[0]
    try:
        digest = hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]
    except OSError:
        digest = None
    return os.path.basename(path or ""), digest


def record(hyp, cond, split, metrics, ci=None, note=""):
    """metrics: {name: value}; ci: {name: [lo, hi]} for differences against the hypothesis baseline."""
    os.makedirs(HYP, exist_ok=True)
    script, digest = _script()
    row = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "hyp": hyp, "cond": cond, "split": split,
           "metrics": metrics, "ci95": ci or {}, "script": script, "sha256": digest, "note": note}
    with open(RESULTS, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def usage_log(m):
    os.makedirs(HYP, exist_ok=True)
    u = m.usage
    pin, pout = PRICE.get(m.model, (0.0, 0.0))
    usd = (u.input_tokens * pin + u.output_tokens * pout) / 1e6
    script, _ = _script()
    with open(USAGE, "a") as f:
        f.write(json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds"), "script": script, "model": m.model,
                            "in": u.input_tokens, "out": u.output_tokens, "usd": round(usd, 6)}) + "\n")


def paired_boot(a, b, reps=5000):
    rng = random.Random(42)
    n = len(a)
    d = sorted(statistics.mean(a[i] - b[i] for i in [rng.randrange(n) for _ in range(n)]) for _ in range(reps))
    return d[int(0.025 * reps)], d[int(0.975 * reps)]
