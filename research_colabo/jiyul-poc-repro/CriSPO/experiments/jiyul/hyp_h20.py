# H20 (hypothesis ledger, U7 boundary condition): Sonnet 4.6 writes summaries of the 5 gold-example dialogues from the
# public spec only (the guide_len20 prompt: P0 + the SAMSum annotator guide of H16 + "Keep the summary to about 20 words."),
# T=0, one call per dialogue, no gold summary shown. Those 5 summaries become the examples for the 8B:
#   sonnet_ex5        - P0 + the 5 Sonnet examples (with_examples)
#   sonnet_ex5_guide  - the guide_len20 prompt + the same examples
# Baselines reused: guide_len20 (H18), gold1 and gold_dial_model (H14), ex5 and P0 (noise_floor r0).
# Whether strong-model summaries count as "0 labels" is the user's decision U7, so results are marked as a boundary case.
# Design card: jiyul-poc-repro/design_cards/H20.md
#   TASK_URL=http://localhost:8003/v1 ../.venv/bin/python -m experiments.jiyul.hyp_h20 [--debug]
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
from experiments.jiyul.hyp_h12 import content
from experiments.jiyul.hyp_h13 import run_test
from experiments.jiyul.hyp_h21 import ols_boot
from experiments.jiyul.metamorphic_loop import anth
from experiments.jiyul.run import load_samsum_train_dev_test

OUT = f"{HYP}/H20_sonnet_spec_examples"
NOTE = "U7 경계 조건 (strong-model summaries as examples)"
DISCUSS = re.compile(r"discuss|discussing|talk about|talking about|are talking", re.I)
REUSED = {"guide_len20": f"{HYP}/H18_guide_len20/test_guide_len20.json", "gold1": f"{HYP}/H14_judge_picked_examples/test_gold1.json",
          "gold_dial_model": f"{HYP}/H14_judge_picked_examples/test_gold_dial_model.json",
          "ex5": f"{HYP}/noise_floor/P0_ex5_test_r0.json", "P0": f"{HYP}/noise_floor/P0_test_r0.json"}
NEW = ["sonnet_ex5", "sonnet_ex5_guide"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    cdroot()
    out = OUT + ("_debug" if a.debug else "")
    os.makedirs(out, exist_ok=True)
    _, _, test = load_samsum_train_dev_test(42)
    test = test[:5] if a.debug else test
    p0 = json.load(open(f"{M.OUT}/prompts.json"))["P0"]
    guide_len20 = json.load(open(f"{HYP}/H18_guide_len20/prompts.json"))["guide_len20"]
    gold_ex = json.load(open(f"{FS_OUT}/summary.json"))["examples"]
    scorer = RougeScorer(["rouge1"], use_stemmer=True)

    ex_path = f"{out}/sonnet_examples.json"
    if not os.path.exists(ex_path):
        claude = anth()
        ex = []
        for e in gold_ex:
            m = claude.messages.create(model=C.META_MODEL, max_tokens=1000, extra_body={"temperature": 0},
                                       messages=[{"role": "user", "content": f"{guide_len20}\n\n{e['x']}"}])
            y = M.extract("".join(b.text for b in m.content if b.type == "text"))
            ex.append({"x": e["x"], "y": y, "gold": e["y"], "words": len(y.split()), "rouge1_vs_gold": scorer.score(e["y"], y)["rouge1"].fmeasure})
        json.dump(ex, open(ex_path, "w"), indent=1)
    ex = json.load(open(ex_path))
    shots = [SimpleNamespace(x=e["x"], y=e["y"]) for e in ex]
    prompts = {"sonnet_ex5": with_examples(p0, shots), "sonnet_ex5_guide": with_examples(guide_len20, shots)}
    json.dump(prompts, open(f"{out}/prompts.json", "w"), indent=1)

    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
    res = {k: run_test(task, p, test, f"{out}/test_{k}.json") for k, p in prompts.items()}
    res |= {k: json.load(open(p))[:len(test)] for k, p in REUSED.items()}
    items = {k: [content(e.x, e.y, r["pred"], scorer) | {"rouge1": r["rouge1"], "words": r["words"], "discuss": float(bool(DISCUSS.search(r["pred"])))}
                 for e, r in zip(test, rs)] for k, rs in res.items()}
    summary = {"note": NOTE, "examples": ex, "example_words": statistics.mean(e["words"] for e in ex),
               "example_rouge1_vs_gold": statistics.mean(e["rouge1_vs_gold"] for e in ex), "conditions": {}, "diffs": {}}
    for k, m in items.items():
        summary["conditions"][k] = {key: statistics.mean(v) if (v := [x[key] for x in m if x[key] is not None]) else None
                                    for key in ["rouge1", "words", "discuss", "fact_incl"]}
        print(k, json.dumps(summary["conditions"][k]), flush=True)
    best = max(NEW, key=lambda k: summary["conditions"][k]["rouge1"])
    summary["best"] = best
    for k in NEW:
        for ref in ["guide_len20", "gold1", "gold_dial_model", "ex5", "P0"]:
            x, y = [r["rouge1"] for r in items[k]], [r["rouge1"] for r in items[ref]]
            d = {"rouge1": [statistics.mean(x) - statistics.mean(y), list(paired_boot(x, y))]}
            if ref == "guide_len20":  # length-adjusted (intercept of the per-item difference on the word-count difference)
                d["rouge1_len_adj"] = ols_boot([u - v for u, v in zip(x, y)], [items[k][i]["words"] - items[ref][i]["words"] for i in range(len(test))])
            summary["diffs"][f"{k}-{ref}"] = d
            print(f"{k}-{ref}", json.dumps(d), flush=True)
    if not a.debug:
        for k in NEW:
            s = summary["conditions"][k] | {"example_words": summary["example_words"], "example_rouge1_vs_gold": summary["example_rouge1_vs_gold"]}
            ci = {f"rouge1_vs_{n.split('-', 1)[1]}": v["rouge1"][1] for n, v in summary["diffs"].items() if n.startswith(f"{k}-")}
            record("H20", k, "test", s, ci, note=NOTE + (" ; best of the two" if k == best else ""))
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
