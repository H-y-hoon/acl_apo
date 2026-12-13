# H19 (hypothesis ledger): from the guide_len20 start with a +-15% length gate, do label-free selection signals
# (judge, MiniCheck NLI) raise test ROUGE-1? Loops are run by metamorphic_loop.py:
#   --signal judge|nli --len-gate --init guide_len20 --len-band 0.85 1.15
# This script scores each arm's final prompt (best in-loop train signal = last accepted) on test 500 with the 8B,
# against the start prompt (H18 output reused). Metrics: ROUGE-1, words, fact_incl (hyp_h12), symmetric fact accuracy
# (summary values present among dialogue values, both via metamorphic_b1v2.values2), Density (Grusky et al. 2018,
# mean squared extractive fragment length per summary word, against the dialogue), discuss share.
# Length correction: per-item ROUGE difference regressed on per-item word difference; the intercept (difference at
# equal length) is bootstrapped. Design card: jiyul-poc-repro/design_cards/H19.md
import json
import random
import re
import statistics
import sys

import numpy as np
from openai import OpenAI
from rouge_score.rouge_scorer import RougeScorer

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_b1v2 as B
from experiments.jiyul.hyp_common import paired_boot, record
from experiments.jiyul.hyp_h12 import content
from experiments.jiyul.hyp_h13 import run_test
from experiments.jiyul.hyp_h16 import DISCUSS
from experiments.jiyul.hyp_h18 import OUT as H18
from experiments.jiyul.metamorphic_loop import OUT as LOOP
from experiments.jiyul.run import load_samsum_train_dev_test

OUT = "data/experiments/jiyul/hyp/H19_guide_start_loops"
ARMS = {"judge": "judge_len_guide_len20_band0.85-1.15", "nli": "nli_len_guide_len20_band0.85-1.15"}
KINDS = ["number", "day", "time", "month"]


def fact_acc_sym(dialogue, summary):
    facts = {(k, v) for k in KINDS for v in B.values2(dialogue, k)}
    vals = {(k, v) for k in KINDS for v in B.values2(summary, k)}
    return 1 - len(vals - facts) / len(vals) if vals else None


def density(dialogue, summary):
    """Grusky et al. 2018 greedy extractive fragments; sum of squared fragment lengths / summary length."""
    A, S = re.findall(r"\w+", dialogue.lower()), re.findall(r"\w+", summary.lower())
    if not S:
        return None
    frags, i = [], 0
    while i < len(S):
        best = 0
        for j in range(len(A)):
            if S[i] == A[j]:
                n = 0
                while i + n < len(S) and j + n < len(A) and S[i + n] == A[j + n]:
                    n += 1
                best = max(best, n)
        if best:
            frags.append(best)
        i += max(best, 1)
    return sum(f * f for f in frags) / len(S)


def length_corrected(dr, dw, reps=5000):
    X = np.column_stack([np.ones(len(dw)), dw])
    a = np.linalg.lstsq(X, dr, rcond=None)[0]
    rng = random.Random(42)
    boots = []
    for _ in range(reps):
        idx = [rng.randrange(len(dr)) for _ in dr]
        boots.append(np.linalg.lstsq(X[idx], dr[idx], rcond=None)[0][0])
    boots.sort()
    return [float(a[0]), [float(boots[int(0.025 * reps)]), float(boots[int(0.975 * reps)])], float(a[1])]


def main():
    debug = "--debug" in sys.argv
    cdroot()
    out = f"{OUT}/debug" if debug else OUT
    import os
    os.makedirs(out, exist_ok=True)
    _, _, test = load_samsum_train_dev_test(42)
    if debug:
        test = test[:20]
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
    res = {"start": json.load(open(f"{H18}/test_guide_len20.json"))[:len(test)]}
    traj, prompts = {}, {}
    for arm, run in ARMS.items():
        d = f"{LOOP}/{run}" + ("_debug" if debug else "")
        hist = json.load(open(f"{d}/history.json"))
        fin = [h for h in hist if h["accepted"]][-1]
        prompts[arm] = fin["prompt"]
        traj[arm] = {"final_step": fin["step"], "final_train_signal": fin["score"], "accepted": sum(h["accepted"] for h in hist) - 1,
                     "start_train_signal": hist[0]["score"], "start_train_words": hist[0]["info"]["words"],
                     "steps": [{"step": h["step"], "score": h["score"], "words": h["info"]["words"], "in_band": h["info"].get("in_band", True),
                                "accepted": h["accepted"]} for h in hist]}
        res[arm] = run_test(task, fin["prompt"], test, f"{out}/test_{arm}.json")
    json.dump(prompts, open(f"{out}/prompts.json", "w"), indent=1)

    scorer = RougeScorer(["rouge1"], use_stemmer=True)
    rows = {k: [{"rouge1": r["rouge1"], "words": r["words"], "fact_incl": content(e.x, e.y, r["pred"], scorer)["fact_incl"],
                 "fact_acc": fact_acc_sym(e.x, r["pred"]), "density": density(e.x, r["pred"]),
                 "discuss": float(bool(DISCUSS.search(r["pred"])))} for e, r in zip(test, rs)] for k, rs in res.items()}
    keys = ["rouge1", "words", "fact_incl", "fact_acc", "density", "discuss"]
    summary = {"n": len(test), "trajectory": traj, "conditions": {}}
    for k in res:
        s = {key: statistics.mean(x[key] for x in rows[k] if x[key] is not None) for key in keys}
        if k != "start":
            for key in keys:
                idx = [i for i in range(len(test)) if rows[k][i][key] is not None and rows["start"][i][key] is not None]
                x, y = [rows[k][i][key] for i in idx], [rows["start"][i][key] for i in idx]
                s[f"{key}_vs_start"] = [statistics.mean(x) - statistics.mean(y), list(paired_boot(x, y)), len(idx)]
            dr = np.array([rows[k][i]["rouge1"] - rows["start"][i]["rouge1"] for i in range(len(test))])
            dw = np.array([rows[k][i]["words"] - rows["start"][i]["words"] for i in range(len(test))], dtype=float)
            s["rouge1_len_corrected_vs_start"] = length_corrected(dr, dw)  # [intercept, ci, slope per word]
        summary["conditions"][k] = s
        print(k, json.dumps(s), flush=True)
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    if debug:
        return
    for k, s in summary["conditions"].items():
        note = "start = H18 guide_len20 output reused" if k == "start" else \
            f"final step {traj[k]['final_step']}, accepted {traj[k]['accepted']}, loop {ARMS[k]}; start prompt's ~20 words is weak gold info (F6)"
        ci = {key: v[1] for key, v in s.items() if key.endswith("_vs_start")}
        record("H19", k, "test", {key: s[key] for key in keys}, ci, note)


if __name__ == "__main__":
    main()
