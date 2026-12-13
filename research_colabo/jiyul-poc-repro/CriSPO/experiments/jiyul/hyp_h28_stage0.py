# H28 stage 0 (design card jiyul-poc-repro/design_cards/H28.md): validate the Opus fabrication reader
# (hyp_h28_reader) against the 93 H27 baseline reading labels (H27_baseline_read/labels.json; inputs from key.json).
# Reports 4-class kappa, and kappa / precision / recall for fabricated vs rest and fabricated+overstated vs rest.
# Criterion: fabricated+overstated binary kappa >= 0.6. The reader prompt is run once, unchanged.
#   ../.venv/bin/python -m experiments.jiyul.hyp_h28_stage0 [--debug]
import collections
import json
import os
import sys

from experiments import cdroot
from experiments.jiyul.hyp_common import HYP, record
from experiments.jiyul.hyp_h24 import run_cached
from experiments.jiyul.hyp_h26_stage0 import kappa
from experiments.jiyul.hyp_h28_reader import OPUS, read
from experiments.jiyul.metamorphic_loop import anth

SRC, OUT = f"{HYP}/H27_baseline_read", f"{HYP}/H28_stage0"


def binary(gold, pred, pos):
    g, p = [x in pos for x in gold], [x in pos for x in pred]
    tp = sum(a and b for a, b in zip(g, p))
    k, agree = kappa(g, p)
    return {"kappa": k, "agree": agree, "precision": tp / sum(p) if sum(p) else None, "recall": tp / sum(g) if sum(g) else None,
            "gold_pos": sum(g), "pred_pos": sum(p), "tp": tp}


def main():
    debug = "--debug" in sys.argv
    cdroot()
    out = OUT + ("_debug" if debug else "")
    os.makedirs(out, exist_ok=True)
    key = {r["rid"]: r for r in json.load(open(f"{SRC}/key.json"))}
    labels = json.load(open(f"{SRC}/labels.json"))
    if debug:
        labels = labels[:5]
    claude = anth()
    jobs = {str(r["rid"]): r["rid"] for r in labels}
    done = run_cached(f"{out}/reads_opus.jsonl", jobs,
                      lambda rid: read(claude, key[rid]["dialogue"], key[rid]["outcome_item"], key[rid]["summary"], model=OPUS), workers=8)
    gold = [r["label"] for r in labels]
    pred = [done[str(r["rid"])]["label"] or "unparsed" for r in labels]
    k4, a4 = kappa(gold, pred)
    merged = [("judge_strict" if p == "correct" else p) for p in pred]
    k4m, a4m = kappa(gold, merged)
    summary = {"n": len(labels), "gold": collections.Counter(gold), "pred": collections.Counter(pred),
               "confusion": collections.Counter(f"{g}->{p}" for g, p in zip(gold, pred)),
               "kappa_4class": k4, "agree_4class": a4,
               "kappa_4class_correct_as_judge_strict": k4m, "agree_4class_correct_as_judge_strict": a4m,
               "fab_vs_rest": binary(gold, pred, {"fabricated"}),
               "fab_over_vs_rest": binary(gold, pred, {"fabricated", "overstated"}),
               "by_cond": {c: {"gold": collections.Counter(g for g, r in zip(gold, labels) if r["cond"] == c),
                               "pred": collections.Counter(p for p, r in zip(pred, labels) if r["cond"] == c)}
                           for c in sorted({r["cond"] for r in labels})},
               "usd_opus": sum(done[str(r["rid"])]["usd"] for r in labels),
               "criterion_fab_over_kappa_ge_0.6": None}
    summary["criterion_fab_over_kappa_ge_0.6"] = summary["fab_over_vs_rest"]["kappa"] >= 0.6
    json.dump([r | {"pred": p, "pred_reason": done[str(r["rid"])]["reason"]} for r, p in zip(labels, pred)],
              open(f"{out}/reads_vs_labels.json", "w"), indent=1, ensure_ascii=False)
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    print(json.dumps(summary), flush=True)
    if not debug:
        record("H28", "stage0_reader_opus", "H27_baseline_read93",
               {"kappa_4class": k4, "kappa_fab": summary["fab_vs_rest"]["kappa"], "kappa_fab_over": summary["fab_over_vs_rest"]["kappa"],
                "prec_fab_over": summary["fab_over_vs_rest"]["precision"], "rec_fab_over": summary["fab_over_vs_rest"]["recall"]},
               note="reader prompt first version, run once; review-agent samples (50) had no labels, not used")


if __name__ == "__main__":
    main()
