# H34 stage 2 (design card jiyul-poc-repro/design_cards/H34.md, "2단계: 평가"): the final prompt of the H34 loop
# (hyp_h30 --no-nli, H34_loop/summary.json) as a fixed prompt on the 300 fresh validation dialogues of H30 stage 0b,
# as hyp_h32_fixed. No test data, no nli.
#   Llama :8002, T=0, hyp_h30.message; cache prefix h34e. Metrics ROUGE-1/2/L F and words.
#   Paired bootstrap 95%: h34 minus plain, s6c1, opro, crispo, guide_len20_copy (rows reused from H32_eval).
#   ../.venv/bin/python -m experiments.jiyul.hyp_h34_eval [--debug]
import json
import os
import statistics
import sys
import time

from openai import OpenAI
from rouge_score.rouge_scorer import RougeScorer

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_pilot as M
from experiments.jiyul.hyp_common import HYP, paired_boot
from experiments.jiyul.hyp_h24 import run_cached
from experiments.jiyul.hyp_h30 import message
from experiments.jiyul.hyp_h30_stage0b import OUT as S0B, fresh300
from experiments.jiyul.hyp_h32_eval import OUT as EVAL

OUT = f"{HYP}/H34_eval"
REF = ["plain", "s6c1", "opro", "crispo", "guide_len20_copy"]
KEYS = ["rouge1", "rouge2", "rougeL", "words"]


def main():
    debug = "--debug" in sys.argv
    cdroot()
    out = OUT + ("_debug" if debug else "")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    exs, ids = fresh300()
    assert ids == json.load(open(f"{S0B}/ids.json"))
    if debug:
        exs, ids = exs[:6], ids[:6]
    final = json.load(open(f"{HYP}/H34_loop{'_debug' if debug else ''}/summary.json"))["final"]
    json.dump({"h34": final["prompt"], "h34_pid": final["pid"]}, open(f"{out}/prompts.json", "w"), indent=1)
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)

    def gen(i):
        r = task.chat.completions.create(model=C.TASK_MODEL, temperature=0, max_tokens=1024,
                                         messages=[{"role": "user", "content": message(final["prompt"], exs[i].x)}])
        return {"text": r.choices[0].message.content or ""}
    done = run_cached(f"{out}/generations.jsonl", {f"h34e_{final['pid']}|{ids[i]}": i for i in range(len(exs))}, gen, workers=32)

    sc = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    old = json.load(open(f"{EVAL}/rows.json"))
    rows = {c: old[c][:len(exs)] for c in REF}
    assert all(r["id"] == i for c in REF for r, i in zip(rows[c], ids))
    rows["h34"] = []
    for e, i in zip(exs, ids):
        s = M.extract(done[f"h34e_{final['pid']}|{i}"]["text"])
        g = sc.score(e.y, s)
        rows["h34"].append({"id": i, "summary": s, "rouge1": g["rouge1"].fmeasure, "rouge2": g["rouge2"].fmeasure,
                            "rougeL": g["rougeL"].fmeasure, "words": len(s.split())})
    json.dump({"h34": rows["h34"]}, open(f"{out}/rows.json", "w"))
    means = {c: {k: statistics.mean(r[k] for r in rows[c]) for k in KEYS} for c in ["h34"] + REF}

    def diff(a, b, k):
        x, y = [r[k] for r in rows[a]], [r[k] for r in rows[b]]
        return {"diff": statistics.mean(x) - statistics.mean(y), "ci95": list(paired_boot(x, y))}
    pairs = {f"h34-{b}": {k: diff("h34", b, k) for k in KEYS} for b in REF}
    summary = {"n": len(exs), "final": final, "means": means, "pairs": pairs,
               "max_words": max(r["words"] for r in rows["h34"]), "minutes": round((time.time() - t0) / 60, 1)}
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    print("means", json.dumps({c: {k: round(v, 4) for k, v in m.items()} for c, m in means.items()}), flush=True)
    for p, d in pairs.items():
        print(p, json.dumps({k: [round(v["diff"], 4)] + [round(x, 4) for x in v["ci95"]] for k, v in d.items()}), flush=True)
    print("minutes", summary["minutes"], flush=True)


if __name__ == "__main__":
    main()
