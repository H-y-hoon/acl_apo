# H15 (hypothesis ledger): how much of the 5 gold examples' gain is their wording? The same 5 example dialogues keep
# their gold summaries' facts, structure, tense, person and length; only content words are swapped for synonyms.
# Three versions (V1-V3), each written independently by Claude Sonnet 4.6 at temperature 1.0. Per example, checks:
#   (a) every capitalized word and number of the gold summary is kept, (b) word count within +-10% of the gold,
#   (c) ROUGE-1 F against the gold <= 0.7. A failing example is rewritten, up to 5 attempts.
# Scored on test 500 (8B) against the gold examples (hyp/noise_floor/P0_ex5_test_r0.json) and P0 (P0_test_r0.json).
# Design card: jiyul-poc-repro/design_cards/H15.md
#   TASK_URL=http://localhost:8003/v1 ../.venv/bin/python -m experiments.jiyul.hyp_h15 [--debug]
import argparse
import json
import os
import re
import statistics
from types import SimpleNamespace

from openai import OpenAI
from rouge_score.rouge_scorer import RougeScorer

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_pilot as M
from experiments.jiyul.fewshot_baseline import OUT as FS_OUT, with_examples
from experiments.jiyul.hyp_common import HYP, paired_boot, record
from experiments.jiyul.hyp_h13 import run_test
from experiments.jiyul.metamorphic_loop import anth
from experiments.jiyul.run import load_samsum_train_dev_test

OUT = f"{HYP}/H15_lexical_swap"
VERSIONS, TRIES = ["lex_v1", "lex_v2", "lex_v3"], 5
DISCUSS = re.compile(r"discuss|discussing|talk about|talking about|are talking", re.I)
INSTRUCTION = ("Rewrite the summary by changing only its wording. Keep exactly the same facts (names, numbers, days, times, places) "
               "and the same sentence structure, tense and person. Replace the content words (verbs, common nouns, adjectives, adverbs) "
               "with synonyms or other expressions. Use {n} words (one more or one fewer is fine). "
               "Answer with the rewritten summary only, inside <summary> tags.")


def keep_tokens(gold):
    """Capitalized words and numbers of the gold summary, possessive and punctuation stripped."""
    toks = [re.sub(r"'s$", "", t.strip(".,!?;:\"()")) for t in gold.split()]
    return {t for t in toks if t and (t[0].isupper() or t[0].isdigit())}


def check(gold, new, scorer):
    # changed 2026-12-10 after the debug run: (a) is case-insensitive ("Internet" -> "internet" kept the fact but failed),
    # (b) allows max(1 word, 10%): for the 5- and 9-word golds 10% meant an exact count, stricter than the +-1 instruction
    words = {re.sub(r"'s$", "", t.strip(".,!?;:\"()")).lower() for t in new.split()}
    a = {t.lower() for t in keep_tokens(gold)} <= words
    b = abs(len(new.split()) - len(gold.split())) <= max(1, 0.1 * len(gold.split()))
    r1 = scorer.score(gold, new)["rouge1"].fmeasure
    return {"a_keep": a, "b_len": b, "c_rouge_le_0.7": r1 <= 0.7, "rouge1_vs_gold": r1}


def rewrite(claude, e, scorer):
    tries = []
    for _ in range(TRIES):
        m = claude.messages.create(model=C.META_MODEL, max_tokens=1000, extra_body={"temperature": 1.0}, messages=[{"role": "user", "content":
            f"<dialogue>\n{e['x']}\n</dialogue>\n\n<summary>{e['y']}</summary>\n\n" + INSTRUCTION.format(n=len(e["y"].split()))}])
        new = M.extract("".join(b.text for b in m.content if b.type == "text"))
        c = check(e["y"], new, scorer)
        tries.append({"y": new} | c)
        if c["a_keep"] and c["b_len"] and c["c_rouge_le_0.7"]:
            break
    return {"x": e["x"], "y": tries[-1]["y"], "gold": e["y"], "ok": all(tries[-1][k] for k in ["a_keep", "b_len", "c_rouge_le_0.7"]),
            "rouge1_vs_gold": tries[-1]["rouge1_vs_gold"], "tries": tries}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--debug", action="store_true")
    a = p.parse_args()
    cdroot()
    out = OUT + ("_debug" if a.debug else "")
    os.makedirs(out, exist_ok=True)
    _, _, test = load_samsum_train_dev_test(42)
    test = test[:5] if a.debug else test
    p0 = json.load(open(f"{M.OUT}/prompts.json"))["P0"]
    ex = json.load(open(f"{FS_OUT}/summary.json"))["examples"]
    scorer = RougeScorer(["rouge1"], use_stemmer=True)
    rw_path = f"{out}/rewrites.json"
    if os.path.exists(rw_path):
        rw = json.load(open(rw_path))
    else:
        claude = anth()
        rw = {v: [rewrite(claude, e, scorer) for e in ex] for v in VERSIONS}
        json.dump(rw, open(rw_path, "w"), indent=1)
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
    res = {v: run_test(task, with_examples(p0, [SimpleNamespace(x=e["x"], y=e["y"]) for e in rw[v]]), test, f"{out}/test_{v}.json") for v in VERSIONS}
    res["gold"] = json.load(open(f"{HYP}/noise_floor/P0_ex5_test_r0.json"))[:len(test)]
    res["P0"] = json.load(open(f"{HYP}/noise_floor/P0_test_r0.json"))[:len(test)]
    r1 = {k: [r["rouge1"] for r in rs] for k, rs in res.items()}
    gain = statistics.mean(r1["gold"]) - statistics.mean(r1["P0"])
    summary = {"gain_gold_minus_P0": gain, "conditions": {}}
    for k, rs in res.items():
        s = {"rouge1": statistics.mean(r1[k]), "words": statistics.mean(r["words"] for r in rs),
             "discuss": statistics.mean(bool(DISCUSS.search(r["pred"])) for r in rs)}
        ci = {}
        if k in VERSIONS:
            s["example_rouge1_vs_gold"] = statistics.mean(e["rouge1_vs_gold"] for e in rw[k])
            s["example_words"] = statistics.mean(len(e["y"].split()) for e in rw[k])
            s["examples_failing_checks"] = sum(not e["ok"] for e in rw[k])
            s["diff_vs_gold"] = s["rouge1"] - statistics.mean(r1["gold"])
            s["lost_share"] = -s["diff_vs_gold"] / gain
            ci["rouge1_vs_gold"] = list(paired_boot(r1[k], r1["gold"]))
            s["ci95_vs_gold"] = ci["rouge1_vs_gold"]
        summary["conditions"][k] = s
        print(k, json.dumps(s), flush=True)
        if not a.debug:
            record("H15", k, "test", s, ci, note="reused from noise_floor r0" if k in ("gold", "P0") else "")
    summary["mean_lost_share"] = statistics.mean(summary["conditions"][v]["lost_share"] for v in VERSIONS)
    # H13 reference rows, lost share against H13's own gold run and the same P0 run
    h13 = json.load(open(f"{HYP}/H13_example_style/summary.json"))
    summary["h13_lost_share"] = {k: -h13[k]["diff_vs_gold"] / (h13["gold"]["rouge1"] - statistics.mean(r1["P0"])) for k in ["formal_len", "narrative_len"]}
    print("mean_lost_share", summary["mean_lost_share"], "h13", summary["h13_lost_share"], flush=True)
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
