# H22 (hypothesis ledger): does one fixed line "use the dialogue's words" on top of guide_len20 raise ROUGE-1?
# The line is fixed in the design card before running (selection-bias rule): no other wording is tried.
#   guide_len20       - reused hyp/H18_guide_len20/test_guide_len20.json
#   guide_len20_copy  - the H18 guide_len20 prompt + COPY (right after the length sentence, before the dialogue)
# Measures: ROUGE-1, words, novel-word share (summary tokens absent from the dialogue), Coverage and Density
# (Grusky et al. 2018 greedy extractive fragments, against the dialogue), fact_incl, fact_acc (symmetric), speaker_incl,
# discuss share. Design card: jiyul-poc-repro/design_cards/H22.md
#   TASK_URL=http://localhost:8003/v1 ../.venv/bin/python -m experiments.jiyul.hyp_h22 [--debug]
import argparse
import json
import os
import re
import statistics

from openai import OpenAI
from rouge_score.rouge_scorer import RougeScorer

from experiments import cdroot
from experiments.jiyul.hyp_common import HYP, paired_boot, record
from experiments.jiyul.hyp_h12 import content
from experiments.jiyul.hyp_h13 import run_test
from experiments.jiyul.hyp_h21 import fact_acc, ols_boot
from experiments.jiyul import config as C
from experiments.jiyul.run import load_samsum_train_dev_test

OUT = f"{HYP}/H22_copy_words"
COPY = "\nUse the words that appear in the dialogue; do not replace them with synonyms."
DISCUSS = re.compile(r"discuss|discussing|talk about|talking about|are talking", re.I)
KEYS = ["rouge1", "words", "novel", "coverage", "density", "fact_incl", "fact_acc", "speaker_incl", "discuss"]


def toks(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def fragments(s, a):
    """Grusky et al. 2018: greedy longest shared token sequences of summary s with article a."""
    out, i = [], 0
    while i < len(s):
        best, j = [], 0
        while j < len(a):
            if s[i] == a[j]:
                i2, j2 = i, j
                while i2 < len(s) and j2 < len(a) and s[i2] == a[j2]:
                    i2, j2 = i2 + 1, j2 + 1
                if len(best) < i2 - i:
                    best = s[i:i2]
                j = j2
            else:
                j += 1
        i += max(len(best), 1)
        if best:
            out.append(best)
    return out


def measures(dialogue, gold, pred, scorer):
    s, d = toks(pred), toks(dialogue)
    f = fragments(s, d)
    c = content(dialogue, gold, pred, scorer)
    n = len(s) or 1
    return {"novel": sum(t not in set(d) for t in s) / n, "coverage": sum(len(x) for x in f) / n,
            "density": sum(len(x) ** 2 for x in f) / n, "fact_incl": c["fact_incl"], "speaker_incl": c["speaker_incl"],
            "fact_acc": fact_acc(dialogue, pred), "discuss": float(bool(DISCUSS.search(pred)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    cdroot()
    out = OUT + ("_debug" if a.debug else "")
    os.makedirs(out, exist_ok=True)
    _, _, test = load_samsum_train_dev_test(42)
    test = test[:5] if a.debug else test
    base = json.load(open(f"{HYP}/H18_guide_len20/prompts.json"))["guide_len20"]
    prompts = {"guide_len20_copy": base + COPY}
    json.dump(prompts, open(f"{out}/prompts.json", "w"), indent=1)
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
    res = {"guide_len20": json.load(open(f"{HYP}/H18_guide_len20/test_guide_len20.json"))[:len(test)],
           "guide_len20_copy": run_test(task, prompts["guide_len20_copy"], test, f"{out}/test_guide_len20_copy.json")}
    scorer = RougeScorer(["rouge1"], use_stemmer=True)
    items = {k: [{"rouge1": r["rouge1"], "words": r["words"]} | measures(e.x, e.y, r["pred"], scorer) for e, r in zip(test, rs)]
             for k, rs in res.items()}
    summary = {"prompt": prompts["guide_len20_copy"], "conditions": {}, "diff": {}}
    for k, m in items.items():
        summary["conditions"][k] = {key: statistics.mean(v) if (v := [x[key] for x in m if x[key] is not None]) else None for key in KEYS}
        print(k, json.dumps(summary["conditions"][k]), flush=True)
    p, q = "guide_len20_copy", "guide_len20"
    for key in KEYS:
        idx = [i for i in range(len(test)) if items[p][i][key] is not None and items[q][i][key] is not None]
        if len(idx) < 2:
            continue
        x, y = [items[p][i][key] for i in idx], [items[q][i][key] for i in idx]
        d = {"diff": statistics.mean(x) - statistics.mean(y), "ci95": list(paired_boot(x, y)), "n": len(idx)}
        if key != "words":
            d["len_adj"] = ols_boot([u - v for u, v in zip(x, y)], [items[p][i]["words"] - items[q][i]["words"] for i in idx])
        summary["diff"][key] = d
    print("diff", json.dumps(summary["diff"]), flush=True)
    if not a.debug:
        for k, s in summary["conditions"].items():
            ci = {f"{key}_vs_guide_len20": v["ci95"] for key, v in summary["diff"].items()} if k == p else {}
            if k == p:
                ci |= {f"{key}_len_adj_vs_guide_len20": v["len_adj"][1] for key, v in summary["diff"].items() if "len_adj" in v}
            record("H22", k, "test", s, ci, note="reused H18 output" if k == q else "fixed phrase, selection-bias rule")
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
