# H32 change 1 (design card jiyul-poc-repro/design_cards/H32.md, "변경 1", fixed before results): four fixed prompts,
# no loop, on the 300 fresh validation dialogues of H30 stage 0b. Descriptive only, no criteria. No test data.
#   a  plain + " Use at most 14 words."            c  b with 20 instead of 14
#   b  s6c1 with "Aim for 38-40 words; hard maximum 40 words." -> "Hard maximum 14 words."
#   d  plain + " Use at most 20 words."
#   Llama :8002, T=0, hyp_h30.message; cache prefix h32b. Metrics as hyp_h32_eval (ROUGE-1/2/L F, words, MiniCheck nli).
#   Paired bootstrap 95%: each condition minus OPRO, CriSPO, guide_len20_copy, s6c1 (rows reused from H32_eval).
#   ../.venv/bin/python -m experiments.jiyul.hyp_h32_fixed [--debug]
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
from experiments.jiyul.hyp_h32_eval import KEYS, OUT as EVAL
from experiments.jiyul.nli_minicheck import MiniCheck

OUT = f"{HYP}/H32_eval_fixed"
OLD = "Aim for 38-40 words; hard maximum 40 words."
REF = ["opro", "crispo", "guide_len20_copy", "s6c1"]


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
    ev = json.load(open(f"{EVAL}/prompts.json"))
    s6c1 = ev["s6c1"]
    assert s6c1.count(OLD) == 1 and ev["plain"] == C.INITIAL_PROMPT
    P = {"a": C.INITIAL_PROMPT + " Use at most 14 words.", "b": s6c1.replace(OLD, "Hard maximum 14 words."),
         "c": s6c1.replace(OLD, "Hard maximum 20 words."), "d": C.INITIAL_PROMPT + " Use at most 20 words."}
    json.dump(P, open(f"{out}/prompts.json", "w"), indent=1)
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)

    def gen(args):
        c, i = args
        r = task.chat.completions.create(model=C.TASK_MODEL, temperature=0, max_tokens=1024,
                                         messages=[{"role": "user", "content": message(P[c], exs[i].x)}])
        return {"text": r.choices[0].message.content or ""}
    done = run_cached(f"{out}/generations.jsonl", {f"h32b_{c}|{ids[i]}": (c, i) for c in P for i in range(len(exs))}, gen, workers=32)

    nli = MiniCheck()
    sc = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    old = json.load(open(f"{EVAL}/rows.json"))
    rows = {c: old[c][:len(exs)] for c in REF}
    assert all(r["id"] == i for c in REF for r, i in zip(rows[c], ids))
    for c in P:
        S = [M.extract(done[f"h32b_{c}|{i}"]["text"]) for i in ids]
        N = nli.score([(e.x, s) for e, s in zip(exs, S)])
        rows[c] = []
        for i, (e, s) in enumerate(zip(exs, S)):
            g = sc.score(e.y, s)
            rows[c].append({"id": ids[i], "summary": s, "rouge1": g["rouge1"].fmeasure, "rouge2": g["rouge2"].fmeasure,
                            "rougeL": g["rougeL"].fmeasure, "words": len(s.split()), "nli": N[i]["nli"]})
    json.dump({c: rows[c] for c in P}, open(f"{out}/rows.json", "w"))
    means = {c: {k: statistics.mean(r[k] for r in rows[c]) for k in KEYS} for c in list(P) + REF}

    def diff(a, b, k):
        x, y = [r[k] for r in rows[a]], [r[k] for r in rows[b]]
        return {"diff": statistics.mean(x) - statistics.mean(y), "ci95": list(paired_boot(x, y))}
    pairs = {f"{a}-{b}": {k: diff(a, b, k) for k in KEYS} for a in P for b in REF}
    summary = {"n": len(exs), "means": means, "pairs": pairs, "max_words": {c: max(r["words"] for r in rows[c]) for c in P},
               "over_cap_share": {c: statistics.mean(r["words"] > cap for r in rows[c]) for c, cap in zip(P, [14, 14, 20, 20])},
               "minutes": round((time.time() - t0) / 60, 1)}
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    print("means", json.dumps({c: {k: round(v, 4) for k, v in m.items()} for c, m in means.items()}), flush=True)
    for p, d in pairs.items():
        print(p, json.dumps({k: [round(v["diff"], 4)] + [round(x, 4) for x in v["ci95"]] for k, v in d.items()}), flush=True)
    print("over_cap", json.dumps(summary["over_cap_share"]), "minutes", summary["minutes"], flush=True)


if __name__ == "__main__":
    main()
