# H12 (hypothesis ledger): on top of the 5 gold examples, does judge optimization add content beyond ROUGE?
# Fixed prompts from spec 10.52, scored on test 500 with judge-independent content measures:
#   fact_incl    - share of distinct dialogue facts (numbers, days, times, months; B1v2 extractor) the summary states
#   speaker_incl - share of dialogue speakers named in the summary
#   gold_recall  - ROUGE-1 recall against the gold summary (content coverage, not used for selection)
# The judge's final prompt writes longer summaries (23 -> 35 words), so it is compared with a length-matched control:
# the start prompt plus "Keep the summary to about N words." Design card: jiyul-poc-repro/design_cards/H12.md
import json
import os
import re
import statistics
from types import SimpleNamespace

from openai import OpenAI
from rouge_score.rouge_scorer import RougeScorer

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_b1v2 as B
from experiments.jiyul import metamorphic_pilot as M
from experiments.jiyul.fewshot_baseline import OUT as FS_OUT, with_examples
from experiments.jiyul.hyp_h13 import paired_boot, run_test
from experiments.jiyul.run import load_samsum_train_dev_test

LOOP = "data/experiments/jiyul/metamorphic_loop"
OUT = "data/experiments/jiyul/hyp/H12_content_beyond_rouge"


def final_prompt(run):
    return [h["prompt"] for h in json.load(open(f"{LOOP}/{run}/history.json")) if h["accepted"]][-1]


def speakers(dialogue):
    return {m.group(1).strip() for m in re.finditer(r"^([^:\n]{1,40}):", dialogue, re.M)}


def content(dialogue, gold, summary, scorer):
    facts = {(k, v) for k, v, _ in B.find_facts2(dialogue)}
    sp = speakers(dialogue)
    return {"fact_incl": (sum(v in B.values2(summary, k) for k, v in facts) / len(facts)) if facts else None,
            "speaker_incl": (sum(s.lower() in summary.lower() for s in sp) / len(sp)) if sp else None,
            "gold_recall": scorer.score(gold, summary)["rouge1"].recall}


def main():
    cdroot()
    os.makedirs(OUT, exist_ok=True)
    _, _, test = load_samsum_train_dev_test(42)
    ex = [SimpleNamespace(**e) for e in json.load(open(f"{FS_OUT}/summary.json"))["examples"]]
    p0 = json.load(open(f"{M.OUT}/prompts.json"))["P0"]
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
    scorer = RougeScorer(["rouge1"], use_stemmer=True)
    prompts = {"start": p0, "judge_final": final_prompt("judge_fs"), "rouge100_final": final_prompt("rouge_fs")}
    res = {k: run_test(task, with_examples(p, ex), test, f"{OUT}/test_{k}.json") for k, p in prompts.items()}
    # length-matched control: aim at the judge prompt's mean length, rescale N up to 3 times if outside +-10%
    # (changed 2026-12-10: one retry left the control at 27 vs 35 words, the examples anchor length)
    target = statistics.mean(r["words"] for r in res["judge_final"])
    n = round(target)
    for attempt in range(4):
        name = f"start_len{n}"
        prompts[name] = f"{p0}\n\nKeep the summary to about {n} words."
        res[name] = run_test(task, with_examples(prompts[name], ex), test, f"{OUT}/test_{name}.json")
        w = statistics.mean(r["words"] for r in res[name])
        print(name, "words", w, "target", target, flush=True)
        if abs(w - target) <= 0.1 * target:
            break
        n = round(n * target / w)
    control = name
    rows = {}
    for k, rs in res.items():
        m = [content(e.x, e.y, r["pred"], scorer) | {"rouge1": r["rouge1"], "words": r["words"]} for e, r in zip(test, rs)]
        rows[k] = m
    summary = {"control": control, "target_words": target, "prompts": prompts, "conditions": {}}
    for k, m in rows.items():
        s = {}
        for key in ["rouge1", "words", "fact_incl", "speaker_incl", "gold_recall"]:
            idx = [i for i, x in enumerate(m) if x[key] is not None]
            s[key] = statistics.mean(m[i][key] for i in idx)
            if k != "start":
                ref = "start" if k != "judge_final" else control
                pair = [i for i in idx if rows[ref][i][key] is not None]
                s[f"{key}_vs_{ref}"] = [statistics.mean(m[i][key] - rows[ref][i][key] for i in pair),
                                        paired_boot([m[i][key] for i in pair], [rows[ref][i][key] for i in pair])]
        summary["conditions"][k] = s
        print(k, json.dumps(s), flush=True)
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
