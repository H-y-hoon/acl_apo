# H23 (hypothesis ledger): one fixed line asking for an informative summary (what was said, done or decided, not that
# the speakers talked) on top of guide_len20_copy (H22). The line is fixed in the design card (selection-bias rule).
# Boundary grade: a direction found by analysing gold summaries, justified by a public principle (indicative vs
# informative summaries), the same grade as "about 20 words".
# Run order at one time on :8003: copy r1, copy_inform r1, copy r2, copy_inform r2. Verdict on the item-wise mean of the
# two rounds; same-round pairs and H22's copy r0-r2 are reported for reference.
# Design card: jiyul-poc-repro/design_cards/H23.md
#   TASK_URL=http://localhost:8003/v1 ../.venv/bin/python -m experiments.jiyul.hyp_h23 [--debug]
import argparse
import json
import os
import re
import statistics

from openai import OpenAI
from rouge_score.rouge_scorer import RougeScorer

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul.hyp_common import HYP, paired_boot, record
from experiments.jiyul.hyp_h13 import run_test
from experiments.jiyul.hyp_h21 import ols_boot
from experiments.jiyul.hyp_h22 import measures
from experiments.jiyul.run import load_samsum_train_dev_test

OUT = f"{HYP}/H23_informative"
INFORM = "\nWrite an informative summary: state what the speakers said, did or decided, not that they talked (avoid 'X and Y discuss/talk about …')."
NOTE = "boundary grade: direction from gold analysis, justified by public principle (indicative vs informative)"
WILL = re.compile(r"\bwill\b", re.I)
KEYS = ["rouge1", "words", "discuss", "will", "fact_incl", "fact_acc", "speaker_incl", "density", "novel"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    cdroot()
    out = OUT + ("_debug" if a.debug else "")
    os.makedirs(out, exist_ok=True)
    _, _, test = load_samsum_train_dev_test(42)
    test = test[:5] if a.debug else test
    copy = json.load(open(f"{HYP}/H22_copy_words/prompts.json"))["guide_len20_copy"]
    prompts = {"copy": copy, "copy_inform": copy + INFORM}
    json.dump(prompts, open(f"{out}/prompts.json", "w"), indent=1)
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
    res = {}
    for r in ["r1", "r2"]:
        for k, p in prompts.items():
            res[(k, r)] = run_test(task, p, test, f"{out}/test_{k}_{r}.json")
    scorer = RougeScorer(["rouge1"], use_stemmer=True)
    items = {kr: [{"rouge1": x["rouge1"], "words": x["words"], "will": float(bool(WILL.search(x["pred"])))} | measures(e.x, e.y, x["pred"], scorer)
                  for e, x in zip(test, rs)] for kr, rs in res.items()}
    # item-wise mean of the two rounds (None if either round has no value)
    avg = {k: [{key: (None if u[key] is None or v[key] is None else (u[key] + v[key]) / 2) for key in KEYS}
               for u, v in zip(items[(k, "r1")], items[(k, "r2")])] for k in prompts}
    mean = lambda m, key: statistics.mean(v) if (v := [x[key] for x in m if x[key] is not None]) else None
    summary = {"prompt": prompts["copy_inform"], "runs": {f"{k}_{r}": {key: mean(m, key) for key in KEYS} for (k, r), m in items.items()},
               "avg": {k: {key: mean(m, key) for key in KEYS} for k, m in avg.items()}, "diff_avg": {}, "diff_same_round": {}}

    def diff(p, q):
        d = {}
        for key in KEYS:
            idx = [i for i in range(len(test)) if p[i][key] is not None and q[i][key] is not None]
            if len(idx) < 2:
                continue
            x, y = [p[i][key] for i in idx], [q[i][key] for i in idx]
            d[key] = {"diff": statistics.mean(x) - statistics.mean(y), "ci95": list(paired_boot(x, y)), "n": len(idx)}
            if key != "words":
                d[key]["len_adj"] = ols_boot([u - v for u, v in zip(x, y)], [p[i]["words"] - q[i]["words"] for i in idx])
        return d
    summary["diff_avg"] = diff(avg["copy_inform"], avg["copy"])
    for r in ["r1", "r2"]:
        summary["diff_same_round"][r] = {k: v for k, v in diff(items[("copy_inform", r)], items[("copy", r)]).items() if k in ("rouge1", "discuss", "words")}
    if not a.debug:  # H22 copy runs for reference
        h22 = {"r0": f"{HYP}/H22_copy_words/test_guide_len20_copy.json", "r1_h22": f"{HYP}/H22_copy_words/noise_check/test_guide_len20_copy_r1.json",
               "r2_h22": f"{HYP}/H22_copy_words/noise_check/test_guide_len20_copy_r2.json"}
        summary["h22_copy_rouge1"] = {k: statistics.mean(x["rouge1"] for x in json.load(open(p))) for k, p in h22.items()}
    print(json.dumps(summary, indent=1), flush=True)
    if not a.debug:
        d = summary["diff_avg"]
        record("H23", "copy_inform-copy (2-round mean)", "test", {k: v["diff"] for k, v in d.items()},
               {k: v["ci95"] for k, v in d.items()} | {f"{k}_len_adj": v["len_adj"][1] for k, v in d.items() if "len_adj" in v}, note=NOTE)
        for kr, s in summary["runs"].items():
            record("H23", kr, "test", s, note=NOTE)
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
