# H18 (hypothesis ledger): with length fixed at ~20 words, do the public annotator guideline's content items add ROUGE?
# Llama 8B, test 500, no examples, no Claude calls.
#   len20, guide  - reused from hyp/H16_annotator_guide
#   guide_len20   - H16 guide prompt + "\nKeep the summary to about 20 words." (right after the guideline block)
# Decision quantity: guide_len20 - len20 ROUGE-1 paired bootstrap 95% interval. Design card: jiyul-poc-repro/design_cards/H18.md
import json
import os
import statistics
import sys

from openai import OpenAI
from rouge_score.rouge_scorer import RougeScorer

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_pilot as M
from experiments.jiyul.hyp_common import paired_boot, record
from experiments.jiyul.hyp_h12 import content
from experiments.jiyul.hyp_h13 import run_test
from experiments.jiyul.hyp_h16 import DISCUSS, GUIDE, OUT as H16
from experiments.jiyul.run import load_samsum_train_dev_test

OUT = "data/experiments/jiyul/hyp/H18_guide_len20"


def main():
    debug = "--debug" in sys.argv
    cdroot()
    out = f"{OUT}/debug" if debug else OUT
    os.makedirs(out, exist_ok=True)
    _, _, test = load_samsum_train_dev_test(42)
    if debug:
        test = test[:20]
    p0 = json.load(open(f"{M.OUT}/prompts.json"))["P0"]
    prompt = p0 + GUIDE + "\nKeep the summary to about 20 words."
    assert prompt.startswith(json.load(open(f"{H16}/prompts.json"))["guide"])
    json.dump({"guide_len20": prompt}, open(f"{out}/prompts.json", "w"), indent=1)
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
    res = {"len20": json.load(open(f"{H16}/test_len20.json"))[:len(test)],
           "guide": json.load(open(f"{H16}/test_guide.json"))[:len(test)],
           "guide_len20": run_test(task, prompt, test, f"{out}/test_guide_len20.json")}

    scorer = RougeScorer(["rouge1"], use_stemmer=True)
    rows = {k: [{"rouge1": r["rouge1"], "words": r["words"], "discuss": float(bool(DISCUSS.search(r["pred"]))),
                 "fact_incl": content(e.x, e.y, r["pred"], scorer)["fact_incl"]} for e, r in zip(test, rs)]
            for k, rs in res.items()}
    keys = ["rouge1", "words", "discuss", "fact_incl"]

    def diff(a, b, key):
        idx = [i for i in range(len(test)) if rows[a][i][key] is not None and rows[b][i][key] is not None]
        x, y = [rows[a][i][key] for i in idx], [rows[b][i][key] for i in idx]
        return [statistics.mean(x) - statistics.mean(y), list(paired_boot(x, y))]

    summary = {"n": len(test), "conditions": {}}
    for k in res:
        s = {key: statistics.mean(x[key] for x in rows[k] if x[key] is not None) for key in keys}
        if k == "guide_len20":
            for ref in ["len20", "guide"]:
                for key in keys:
                    s[f"{key}_vs_{ref}"] = diff(k, ref, key)
        summary["conditions"][k] = s
        print(k, json.dumps(s), flush=True)
    w = summary["conditions"]
    summary["length_ratio_vs_len20"] = w["guide_len20"]["words"] / w["len20"]["words"]
    print("length ratio", summary["length_ratio_vs_len20"], flush=True)
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    if debug:
        return
    for k, s in w.items():
        note = "reused H16" if k != "guide_len20" else f"length ratio vs len20 {summary['length_ratio_vs_len20']:.3f}"
        record("H18", k, "test", {key: s[key] for key in keys},
               {key2: v[1] for key2, v in s.items() if "_vs_" in key2}, note)


if __name__ == "__main__":
    main()
