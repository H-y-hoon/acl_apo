# H16 (hypothesis ledger): does the public SAMSum annotator guideline (Gliwa et al. 2019, arXiv 1911.12237 v2, sec. 2)
# recover the gain of 5 gold examples, without seeing any gold summary? Llama 8B only, no Claude calls.
# Conditions on test 500, no examples unless named:
#   P0, ex5      - reused from hyp/noise_floor (P0_test_r0.json, P0_ex5_test_r0.json), not rerun
#   len20        - P0 + "Keep the summary to about 20 words." (rerun to keep per-item outputs)
#   guide        - P0 + the four-point annotator guideline
#   guide_plus   - guide + outcome-focused one-sentence hint (learned from gold, reference only)
# Decision quantities: recovered = (guide - P0) / (ex5 - P0), and guide - len20 paired bootstrap 95% interval.
# Design card: jiyul-poc-repro/design_cards/H16.md
import json
import os
import re
import statistics
import sys

from openai import OpenAI

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_pilot as M
from experiments.jiyul.hyp_common import paired_boot, record
from experiments.jiyul.hyp_h12 import content
from experiments.jiyul.hyp_h13 import run_test
from experiments.jiyul.run import load_samsum_train_dev_test
from rouge_score.rouge_scorer import RougeScorer

NOISE = "data/experiments/jiyul/hyp/noise_floor"
OUT = "data/experiments/jiyul/hyp/H16_annotator_guide"
GUIDE = ("\n\nThe summary should:\n(1) be rather short,\n(2) extract important pieces of information,\n"
         "(3) include names of interlocutors,\n(4) be written in the third person.")
PLUS = "\nFocus on the outcome or decision rather than describing the conversation (avoid \"X and Y discuss ...\"). Use one sentence."
DISCUSS = re.compile(r"discuss|discussing|talk about|talking about|are talking", re.I)


def main():
    debug = "--debug" in sys.argv
    cdroot()
    out = f"{OUT}/debug" if debug else OUT
    os.makedirs(out, exist_ok=True)
    _, _, test = load_samsum_train_dev_test(42)
    if debug:
        test = test[:4]
    p0 = json.load(open(f"{M.OUT}/prompts.json"))["P0"]
    prompts = {"len20": f"{p0}\n\nKeep the summary to about 20 words.", "guide": p0 + GUIDE, "guide_plus": p0 + GUIDE + PLUS}
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
    res = {"P0": json.load(open(f"{NOISE}/P0_test_r0.json"))[:len(test)],
           "ex5": json.load(open(f"{NOISE}/P0_ex5_test_r0.json"))[:len(test)]}
    for k, p in prompts.items():
        res[k] = run_test(task, p, test, f"{out}/test_{k}.json")
    json.dump(prompts | {"P0": p0}, open(f"{out}/prompts.json", "w"), indent=1)

    scorer = RougeScorer(["rouge1"], use_stemmer=True)
    rows = {k: [{"rouge1": r["rouge1"], "words": r["words"], "discuss": float(bool(DISCUSS.search(r["pred"]))),
                 "fact_incl": content(e.x, e.y, r["pred"], scorer)["fact_incl"]} for e, r in zip(test, rs)]
            for k, rs in res.items()}

    def diff(a, b, key):
        idx = [i for i in range(len(test)) if rows[a][i][key] is not None and rows[b][i][key] is not None]
        x, y = [rows[a][i][key] for i in idx], [rows[b][i][key] for i in idx]
        return [statistics.mean(x) - statistics.mean(y), list(paired_boot(x, y))]

    keys = ["rouge1", "words", "discuss", "fact_incl"]
    summary = {"n": len(test), "conditions": {}}
    for k in ["P0", "len20", "guide", "guide_plus", "ex5"]:
        s = {key: statistics.mean(x[key] for x in rows[k] if x[key] is not None) for key in keys}
        refs = ["P0"] + (["len20"] if k in ("guide", "guide_plus") else [])
        if k != "P0":
            for ref in refs:
                for key in keys:
                    s[f"{key}_vs_{ref}"] = diff(k, ref, key)
        summary["conditions"][k] = s
        print(k, json.dumps(s), flush=True)
    c = summary["conditions"]
    summary["recovered"] = (c["guide"]["rouge1"] - c["P0"]["rouge1"]) / (c["ex5"]["rouge1"] - c["P0"]["rouge1"])
    summary["recovered_plus"] = (c["guide_plus"]["rouge1"] - c["P0"]["rouge1"]) / (c["ex5"]["rouge1"] - c["P0"]["rouge1"])
    print("recovered", summary["recovered"], "recovered_plus", summary["recovered_plus"], flush=True)
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    if debug:
        return
    for k, s in c.items():
        note = "reused noise_floor r0" if k in ("P0", "ex5") else ("reference only, gold-derived hint" if k == "guide_plus" else "")
        if k == "guide":
            note = f"recovered={summary['recovered']:.3f}"
        record("H16", k, "test", {key: s[key] for key in keys},
               {key2: v[1] for key2, v in s.items() if key2.endswith(("_vs_P0", "_vs_len20"))}, note)


if __name__ == "__main__":
    main()
