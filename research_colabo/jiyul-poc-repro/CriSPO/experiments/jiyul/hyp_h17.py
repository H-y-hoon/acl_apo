# H17 (hypothesis ledger): is the judge-final prompt's fact-inclusion gain (H12) replaced by one hand-written phrase?
# All conditions are P0 + 5 gold examples (with_examples), Llama 8B, test 500, no Claude calls.
#   judge_final  - reused hyp/H12_content_beyond_rouge/test_judge_final.json
#   phrase       - P0 + the judge prompt's "do not omit ... cover all major points concisely" phrase
#   phrase_lenN  - phrase + "Keep the summary to about N words.", only if phrase is outside judge_final length +-10%
#   start_len87  - reused H12 length control without the phrase (reference)
# New metric fact_acc: share of number/day/time/month values in the summary (metamorphic_b1v2.values2) that occur
# among the dialogue's facts (find_facts2); summaries without such values are skipped.
# Design card: jiyul-poc-repro/design_cards/H17.md
import json
import os
import statistics
import sys
from types import SimpleNamespace

from openai import OpenAI
from rouge_score.rouge_scorer import RougeScorer

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_b1v2 as B
from experiments.jiyul import metamorphic_pilot as M
from experiments.jiyul.fewshot_baseline import OUT as FS_OUT, with_examples
from experiments.jiyul.hyp_common import paired_boot, record
from experiments.jiyul.hyp_h12 import content
from experiments.jiyul.hyp_h13 import run_test
from experiments.jiyul.run import load_samsum_train_dev_test

H12 = "data/experiments/jiyul/hyp/H12_content_beyond_rouge"
OUT = "data/experiments/jiyul/hyp/H17_phrase_vs_judge"
PHRASE = "\n\nDo not omit any participant or significant topic, and cover all major points concisely."
KINDS = ["number", "day", "time", "month"]


def fact_acc(dialogue, summary):
    """(accuracy or None, number of summary values absent from the dialogue)"""
    facts = {(k, v) for k, v, _ in B.find_facts2(dialogue)}
    vals = {(k, v) for k in KINDS for v in B.values2(summary, k)}
    if not vals:
        return None, 0
    bad = len(vals - facts)
    return 1 - bad / len(vals), bad


def main():
    debug = "--debug" in sys.argv
    cdroot()
    out = f"{OUT}/debug" if debug else OUT
    os.makedirs(out, exist_ok=True)
    _, _, test = load_samsum_train_dev_test(42)
    if debug:
        test = test[:20]  # 4 items had no dialogue facts
    ex = [SimpleNamespace(**e) for e in json.load(open(f"{FS_OUT}/summary.json"))["examples"]]
    p0 = json.load(open(f"{M.OUT}/prompts.json"))["P0"]
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
    res = {"judge_final": json.load(open(f"{H12}/test_judge_final.json"))[:len(test)],
           "start_len87": json.load(open(f"{H12}/test_start_len87.json"))[:len(test)]}
    prompts = {"phrase": p0 + PHRASE}
    res["phrase"] = run_test(task, with_examples(prompts["phrase"], ex), test, f"{out}/test_phrase.json")
    target = statistics.mean(r["words"] for r in res["judge_final"])
    words = {"phrase": statistics.mean(r["words"] for r in res["phrase"])}
    print("phrase words", words["phrase"], "target", target, flush=True)
    if abs(words["phrase"] - target) > 0.1 * target:
        n = round(target)
        for _ in range(4):  # first try plus up to 3 rescales, as in H12
            name = f"phrase_len{n}"
            prompts[name] = f"{prompts['phrase']}\nKeep the summary to about {n} words."
            res[name] = run_test(task, with_examples(prompts[name], ex), test, f"{out}/test_{name}.json")
            words[name] = statistics.mean(r["words"] for r in res[name])
            print(name, "words", words[name], "target", target, flush=True)
            if abs(words[name] - target) <= 0.1 * target:
                break
            n = round(n * target / words[name])
    control = min(words, key=lambda k: abs(words[k] - target))
    control_in_band = abs(words[control] - target) <= 0.1 * target
    json.dump(prompts | {"P0": p0}, open(f"{out}/prompts.json", "w"), indent=1)

    scorer = RougeScorer(["rouge1"], use_stemmer=True)
    rows = {}
    for k, rs in res.items():
        rows[k] = []
        for e, r in zip(test, rs):
            c = content(e.x, e.y, r["pred"], scorer)
            acc, bad = fact_acc(e.x, r["pred"])
            rows[k].append({"fact_incl": c["fact_incl"], "fact_acc": acc, "unsupported": float(bad > 0),
                            "speaker_incl": c["speaker_incl"], "rouge1": r["rouge1"], "words": r["words"]})

    keys = ["fact_incl", "fact_acc", "unsupported", "speaker_incl", "rouge1", "words"]

    def diff(a, b, key):
        idx = [i for i in range(len(test)) if rows[a][i][key] is not None and rows[b][i][key] is not None]
        x, y = [rows[a][i][key] for i in idx], [rows[b][i][key] for i in idx]
        return [statistics.mean(x) - statistics.mean(y), list(paired_boot(x, y)), len(idx)]

    summary = {"n": len(test), "target_words": target, "control": control, "control_in_band": control_in_band,
               "conditions": {}}
    for k in res:
        s = {key: statistics.mean(x[key] for x in rows[k] if x[key] is not None) for key in keys}
        s["n_fact_incl"] = sum(x["fact_incl"] is not None for x in rows[k])
        s["n_fact_acc"] = sum(x["fact_acc"] is not None for x in rows[k])
        s["n_unsupported"] = int(sum(x["unsupported"] for x in rows[k]))
        if k == "judge_final":
            for ref in [control, "start_len87"]:
                for key in keys:
                    s[f"{key}_vs_{ref}"] = diff(k, ref, key)
        summary["conditions"][k] = s
        print(k, json.dumps(s), flush=True)
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    if debug:
        return
    for k, s in summary["conditions"].items():
        note = {"judge_final": "reused H12", "start_len87": "reused H12, reference"}.get(k, "")
        if k == control:
            note = f"control (in +-10% band: {control_in_band})"
        record("H17", k, "test", {key: s[key] for key in keys} | {"n_unsupported": s["n_unsupported"]},
               {key2: v[1] for key2, v in s.items() if "_vs_" in key2}, note)


if __name__ == "__main__":
    main()
