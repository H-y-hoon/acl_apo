# H32 evaluation (design card jiyul-poc-repro/design_cards/H32.md): reference ROUGE on the 300 fresh validation
# dialogues of H30 stage 0b (hyp/H30_stage0b/ids.json; outside dev 300 and test). No test data.
#   Conditions: plain, s6c1 (H30 final), h32 (H32 final = last accepted prompt of H32_loop), OPRO and CriSPO finals
#     (*_qwen_plain summary.json), ex5, guide_len20_copy. Llama :8002, T=0; dialogue at the placeholder if the prompt
#     has one, else after a blank line (hyp_h30.message, as stage 0b). plain / ex5 / guide_len20_copy reuse the stage-0b
#     generations (copied under h32e keys); the others are generated here.
#   Metrics: ROUGE-1/2/L F (rouge_score, stemmer) against the reference, words, nli (MiniCheck).
#   Paired bootstrap 95% (hyp_common.paired_boot): h32 minus every other condition.
#   ../.venv/bin/python -m experiments.jiyul.hyp_h32_eval [--debug]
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
from experiments.jiyul.hyp_h24 import jsonl_cache, run_cached
from experiments.jiyul.hyp_h30 import message
from experiments.jiyul.hyp_h30_stage0b import OUT as S0B, fresh300, prompts as s0b_prompts
from experiments.jiyul.nli_minicheck import MiniCheck

OUT = f"{HYP}/H32_eval"
CMP = f"{HYP}/../compare_sonnet46_llama8b"
REUSE = {"plain": "plain", "ex5": "ex5", "guide_len20_copy": "start"}
CONDS = ["h32", "plain", "s6c1", "opro", "crispo", "ex5", "guide_len20_copy"]
KEYS = ["rouge1", "rouge2", "rougeL", "words", "nli"]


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
    acc = lambda d: [h for h in json.load(open(f"{HYP}/{d}/history.json")) if h["accepted"]][-1]
    h32 = acc("H32_loop" + ("_debug" if debug else ""))
    P0B = s0b_prompts()
    prompts = {"h32": h32["prompt"], "plain": C.INITIAL_PROMPT, "s6c1": acc("H30_loop")["prompt"],
               "opro": json.load(open(f"{CMP}/opro_15steps_seed42_qwen_plain/summary.json"))["final_prompt"],
               "crispo": json.load(open(f"{CMP}/crispo_15steps_seed42_qwen_plain/summary.json"))["final_prompt"],
               "ex5": P0B["ex5"], "guide_len20_copy": P0B["start"]}
    assert acc("H30_loop")["pid"] == "h30s6c1"
    json.dump(prompts | {"h32_pid": h32["pid"]}, open(f"{out}/prompts.json", "w"), indent=1)

    gp = f"{out}/generations.jsonl"
    have, old = jsonl_cache(gp), jsonl_cache(f"{S0B}/generations.jsonl")
    with open(gp, "a") as f:
        for c, k in REUSE.items():
            for i in ids:
                if f"h32e_{c}|{i}" not in have:
                    f.write(json.dumps({"key": f"h32e_{c}|{i}", "text": old[f"{k}|{i}"]["text"], "reused": f"H30_stage0b {k}"}) + "\n")
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)

    def gen(args):
        c, i = args
        r = task.chat.completions.create(model=C.TASK_MODEL, temperature=0, max_tokens=1024,
                                         messages=[{"role": "user", "content": message(prompts[c], exs[i].x)}])
        return {"text": r.choices[0].message.content or ""}
    done = run_cached(gp, {f"h32e_{c}|{ids[i]}": (c, i) for c in CONDS for i in range(len(exs))}, gen, workers=32)
    S = {c: [M.extract(done[f"h32e_{c}|{ids[i]}"]["text"]) for i in range(len(exs))] for c in CONDS}

    nli = MiniCheck()
    sc = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rows = {}
    for c in CONDS:
        N = nli.score([(e.x, s) for e, s in zip(exs, S[c])])
        rows[c] = []
        for i, (e, s) in enumerate(zip(exs, S[c])):
            g = sc.score(e.y, s)
            rows[c].append({"id": ids[i], "summary": s, "rouge1": g["rouge1"].fmeasure, "rouge2": g["rouge2"].fmeasure,
                            "rougeL": g["rougeL"].fmeasure, "words": len(s.split()), "nli": N[i]["nli"]})
    json.dump(rows, open(f"{out}/rows.json", "w"))
    means = {c: {k: statistics.mean(r[k] for r in rows[c]) for k in KEYS} for c in CONDS}
    gold_words = statistics.mean(len(e.y.split()) for e in exs)

    def diff(a, b, k):
        x, y = [r[k] for r in rows[a]], [r[k] for r in rows[b]]
        return {"diff": statistics.mean(x) - statistics.mean(y), "ci95": list(paired_boot(x, y))}
    pairs = {f"h32-{b}": {k: diff("h32", b, k) for k in KEYS} for b in CONDS if b != "h32"}
    gen_keys = [json.loads(l)["key"] for l in open(gp)]
    summary = {"n": len(exs), "h32_pid": h32["pid"], "gold_words": gold_words, "means": means, "pairs": pairs,
               "cache_keys": {"generations": len(gen_keys), "non_h32": sum(not k.startswith("h32") for k in gen_keys)},
               "minutes": round((time.time() - t0) / 60, 1)}
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    print("means", json.dumps({c: {k: round(v, 4) for k, v in m.items()} for c, m in means.items()}), "gold_words", round(gold_words, 2), flush=True)
    for p, d in pairs.items():
        print(p, json.dumps({k: [round(v["diff"], 4)] + [round(x, 4) for x in v["ci95"]] for k, v in d.items()}), flush=True)
    print("minutes", summary["minutes"], "cache", summary["cache_keys"], flush=True)


if __name__ == "__main__":
    main()
