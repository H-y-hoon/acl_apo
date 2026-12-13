# H25 (hypothesis ledger): one fixed tense line (DialogSum annotation guide: the moment of the conversation is the
# present) on top of guide_len20_copy (H22). Fixed phrase (selection-bias rule); the last instruction test.
# Run order at one time on :8003: copy r1, copy_tense r1, copy r2, copy_tense r2; verdict on the item-wise 2-round mean.
# First-verb distribution: the first token tagged MD or VB* by the NLTK perceptron tagger (lowercased word form);
# total variation distance to the same distribution over the test gold summaries.
# Design card: jiyul-poc-repro/design_cards/H25.md
#   TASK_URL=http://localhost:8003/v1 ../.venv/bin/python -m experiments.jiyul.hyp_h25 [--debug]
import argparse
import collections
import json
import os
import re
import statistics

import nltk
from openai import OpenAI
from rouge_score.rouge_scorer import RougeScorer

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul.hyp_common import HYP, paired_boot, record
from experiments.jiyul.hyp_h12 import content
from experiments.jiyul.hyp_h13 import run_test
from experiments.jiyul.hyp_h21 import ols_boot
from experiments.jiyul.hyp_h22 import DISCUSS
from experiments.jiyul.run import load_samsum_train_dev_test

OUT = f"{HYP}/H25_tense"
TENSE = ("\nTreat the moment of the conversation as the present: use the present tense for what is true now, the past tense "
         "for what happened before it, and the future tense for what is planned after it.")
NOTE = "boundary grade: direction from gold analysis, justified by public principle (DialogSum tense consistency)"
WILL = re.compile(r"\bwill\b", re.I)
KEYS = ["rouge1", "r1_precision", "r1_recall", "matched", "words", "will", "discuss", "fact_incl"]


def first_verb(text):
    for w, t in nltk.pos_tag(re.findall(r"[A-Za-z']+", text)):
        if t == "MD" or t.startswith("VB"):
            return w.lower()
    return "<none>"


def tv(preds, golds):
    p, q = collections.Counter(map(first_verb, preds)), collections.Counter(map(first_verb, golds))
    return 0.5 * sum(abs(p[k] / len(preds) - q[k] / len(golds)) for k in set(p) | set(q))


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
    prompts = {"copy": copy, "copy_tense": copy + TENSE}
    json.dump(prompts, open(f"{out}/prompts.json", "w"), indent=1)
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
    res = {}
    for r in ["r1", "r2"]:
        for k, p in prompts.items():
            res[(k, r)] = run_test(task, p, test, f"{out}/test_{k}_{r}.json")
    scorer = RougeScorer(["rouge1"], use_stemmer=True)
    tok = scorer._tokenizer.tokenize

    def item(e, x):
        s = scorer.score(e.y, x["pred"])["rouge1"]
        return {"rouge1": s.fmeasure, "r1_precision": s.precision, "r1_recall": s.recall, "matched": round(s.precision * len(tok(x["pred"]))),
                "words": x["words"], "will": float(bool(WILL.search(x["pred"]))), "discuss": float(bool(DISCUSS.search(x["pred"]))),
                "fact_incl": content(e.x, e.y, x["pred"], scorer)["fact_incl"]}
    items = {kr: [item(e, x) for e, x in zip(test, rs)] for kr, rs in res.items()}
    avg = {k: [{key: (None if u[key] is None or v[key] is None else (u[key] + v[key]) / 2) for key in KEYS}
               for u, v in zip(items[(k, "r1")], items[(k, "r2")])] for k in prompts}
    mean = lambda m, key: statistics.mean(v) if (v := [x[key] for x in m if x[key] is not None]) else None
    golds = [e.y for e in test]
    summary = {"prompt": prompts["copy_tense"], "gold_will": statistics.mean(bool(WILL.search(g)) for g in golds),
               "gold_first_verbs": collections.Counter(map(first_verb, golds)).most_common(10),
               "runs": {f"{k}_{r}": {key: mean(m, key) for key in KEYS} | {"first_verb_tv": tv([x["pred"] for x in res[(k, r)]], golds),
                                                                         "first_verbs": collections.Counter(first_verb(x["pred"]) for x in res[(k, r)]).most_common(10)}
                        for (k, r), m in items.items()},
               "avg": {k: {key: mean(m, key) for key in KEYS} for k, m in avg.items()}, "diff_avg": {}}
    for k in prompts:
        summary["avg"][k]["first_verb_tv_mean"] = statistics.mean(summary["runs"][f"{k}_{r}"]["first_verb_tv"] for r in ["r1", "r2"])
    p, q = avg["copy_tense"], avg["copy"]
    for key in KEYS:
        idx = [i for i in range(len(test)) if p[i][key] is not None and q[i][key] is not None]
        x, y = [p[i][key] for i in idx], [q[i][key] for i in idx]
        d = {"diff": statistics.mean(x) - statistics.mean(y), "ci95": list(paired_boot(x, y)), "n": len(idx)}
        if key != "words":
            d["len_adj"] = ols_boot([u - v for u, v in zip(x, y)], [p[i]["words"] - q[i]["words"] for i in idx])
        summary["diff_avg"][key] = d
    summary["diff_same_round"] = {r: statistics.mean(x["rouge1"] for x in items[("copy_tense", r)]) - statistics.mean(x["rouge1"] for x in items[("copy", r)])
                                  for r in ["r1", "r2"]}
    print(json.dumps(summary, indent=1), flush=True)
    if not a.debug:
        d = summary["diff_avg"]
        record("H25", "copy_tense-copy (2-round mean)", "test", {k: v["diff"] for k, v in d.items()},
               {k: v["ci95"] for k, v in d.items()} | {f"{k}_len_adj": v["len_adj"][1] for k, v in d.items() if "len_adj" in v}, note=NOTE)
        for kr, s in summary["runs"].items():
            record("H25", kr, "test", {k: v for k, v in s.items() if k != "first_verbs"}, note=NOTE)
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
