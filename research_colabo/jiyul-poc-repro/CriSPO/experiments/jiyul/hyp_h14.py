# H14 (hypothesis ledger): label-free examples. P0 summarizes the example pool (train[100:200], dialogues <= 120 words,
# the pool of fewshot_baseline); the PoC rubric judge (metamorphic_loop judge path, Sonnet 4.6 T=0) scores each summary;
# the judge's picks become the 5 examples. No gold summary is used except for test scoring.
# Conditions (P0 + 5 examples via with_examples, 8B, test 500):
#   judge_top       - top 5 by judge score (ties shuffled with Random(42))
#   judge_top_len   - same, after keeping only summaries whose word count is within the pool's [Q1, Q3]
#   random          - 5 pool items by Random(42), excluding the 5 gold-example dialogues (changed 2026-12-10: the card's
#                     Random(42).sample(pool, 5) is the same draw fewshot_baseline used, so it would equal gold_dial_model)
#   gold_dial_model - the 5 gold-example dialogues with their P0 model summaries
# Baselines: P0 (hyp/noise_floor/P0_test_r0.json, reused), gold1 (P0 + the first gold example, re-run here).
# Design card: jiyul-poc-repro/design_cards/H14.md
#   TASK_URL=http://localhost:8003/v1 ../.venv/bin/python -m experiments.jiyul.hyp_h14 [--debug]
import argparse
import json
import os
import random
import re
import statistics
from types import SimpleNamespace

from openai import OpenAI
from rouge_score.rouge_scorer import RougeScorer

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_pilot as M
from experiments.jiyul.fewshot_baseline import MAX_EX_WORDS, OUT as FS_OUT, with_examples
from experiments.jiyul.hyp_common import HYP, paired_boot, record
from experiments.jiyul.hyp_h12 import content
from experiments.jiyul.hyp_h13 import run_test
from experiments.jiyul.metamorphic_loop import Loop
from experiments.jiyul.run import load_samsum_train_dev_test

OUT = f"{HYP}/H14_judge_picked_examples"
DISCUSS = re.compile(r"discuss|discussing|talk about|talking about|are talking", re.I)


def top5(cands):
    cands = list(cands)
    random.Random(42).shuffle(cands)  # tie break
    return sorted(cands, key=lambda r: -r["judge"])[:5]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--debug", action="store_true")
    a = p.parse_args()
    cdroot()
    out = OUT + ("_debug" if a.debug else "")
    os.makedirs(out, exist_ok=True)
    train, _, test = load_samsum_train_dev_test(42)
    pool = [e for e in train[100:] if len(e.x.split()) <= MAX_EX_WORDS]
    gold_ex = [SimpleNamespace(**e) for e in json.load(open(f"{FS_OUT}/summary.json"))["examples"]]
    if a.debug:
        pool = [e for e in pool if e.x in {g.x for g in gold_ex}] + [e for e in pool if e.x not in {g.x for g in gold_ex}][:10]
        test = test[:5]
    p0 = json.load(open(f"{M.OUT}/prompts.json"))["P0"]

    # P0 summaries of the pool, judged (no gold)
    loop = Loop("judge", None, pool, out)
    rows, judge_mean, info = loop.evaluate("p0", p0)
    for r in rows:
        r["x"] = pool[r["i"]].x
    q1, _, q3 = statistics.quantiles([r["words"] for r in rows], n=4)
    gold_set = {g.x for g in gold_ex}
    by_x = {r["x"]: r for r in rows}
    picks = {
        "judge_top": top5(rows),
        "judge_top_len": top5(r for r in rows if q1 <= r["words"] <= q3),
        "random": random.Random(42).sample([r for r in rows if r["x"] not in gold_set], 5),
        "gold_dial_model": [by_x[g.x] for g in gold_ex],
    }
    prompts = {k: with_examples(p0, [SimpleNamespace(x=r["x"], y=r["summary"]) for r in v]) for k, v in picks.items()}
    prompts["gold1"] = with_examples(p0, gold_ex[:1])

    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
    res = {k: run_test(task, pr, test, f"{out}/test_{k}.json") for k, pr in prompts.items()}
    res["P0"] = json.load(open(f"{HYP}/noise_floor/P0_test_r0.json"))[:len(test)]

    scorer = RougeScorer(["rouge1"], use_stemmer=True)
    items = {k: [content(e.x, e.y, r["pred"], scorer) | {"rouge1": r["rouge1"], "words": r["words"], "discuss": float(bool(DISCUSS.search(r["pred"])))}
                 for e, r in zip(test, rs)] for k, rs in res.items()}
    pairs = [(k, "P0") for k in picks] + [(k, "gold1") for k in picks] + [("gold1", "P0"), ("judge_top_len", "random"), ("judge_top", "judge_top_len")]
    summary = {"pool": len(pool), "pool_judge_mean": judge_mean, "pool_words_q1_q3": [q1, q3], "prompts": prompts,
               "examples": {k: [{"i": r["i"], "judge": r["judge"], "words": r["words"], "summary": r["summary"]} for r in v] for k, v in picks.items()},
               "conditions": {}, "diffs": {}}
    for k, m in items.items():
        s = {}
        for key in ["rouge1", "words", "discuss", "fact_incl"]:
            vals = [x[key] for x in m if x[key] is not None]
            s[key] = statistics.mean(vals)
        if k in picks:
            s["example_words"] = statistics.mean(r["words"] for r in picks[k])
            s["example_judge"] = statistics.mean(r["judge"] for r in picks[k])
        summary["conditions"][k] = s
    for k, ref in pairs:
        d = {}
        for key in ["rouge1", "words", "discuss", "fact_incl"]:
            idx = [i for i in range(len(test)) if items[k][i][key] is not None and items[ref][i][key] is not None]
            x, y = [items[k][i][key] for i in idx], [items[ref][i][key] for i in idx]
            d[key] = [statistics.mean(x) - statistics.mean(y), list(paired_boot(x, y))]
        summary["diffs"][f"{k}-{ref}"] = d
        print(f"{k}-{ref}", json.dumps(d), flush=True)
    for k, s in summary["conditions"].items():
        print(k, json.dumps(s), flush=True)
        if not a.debug:
            ci = {f"{key}_vs_{ref}": v[1] for name, dd in summary["diffs"].items() if name.startswith(f"{k}-")
                  for ref in [name.split("-", 1)[1]] for key, v in dd.items()}
            record("H14", k, "test", s, ci, note="P0 reused from noise_floor r0" if k == "P0" else "")
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
