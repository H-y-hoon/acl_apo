# H30 stage 2 (design card jiyul-poc-repro/design_cards/H30.md, "2단계 명세", fixed before results).
#   --blind  blind fabrication reading input: every dev-300 summary of plain and s6c1 whose outcome slot the H29 Qwen
#            checklist judge marked "wrong" (H30_loop/dev/verdicts.jsonl), shuffled with random.Random(30), condition
#            hidden. Writes blind_items.json (for the reader) and key.json (never shown to the reader).
#   --tally  counts the reader's labels (reader_labels.jsonl) per condition; criterion: fabricated(s6c1) <= plain + 3.
#   --test   one test-319 evaluation: plain, s6c1, OPRO final, CriSPO final (both *_qwen_plain), guide_len20_copy, ex5.
#            ROUGE-1/2/L, ROUGE-1 of the first 20 words, words, nli, qa, Q (questions made with stage-0 code).
#            Paired bootstrap 95%: s6c1 vs plain / OPRO / CriSPO.
#   ../.venv/bin/python -m experiments.jiyul.hyp_h30_stage2 --blind|--tally|--test [--debug]
import collections
import hashlib
import json
import os
import random
import statistics
import sys
import time

from rouge_score.rouge_scorer import RougeScorer

from experiments import cdroot
from experiments.jiyul.hyp_common import HYP, paired_boot
from experiments.jiyul.hyp_h24 import checklist_items, jsonl_cache
from experiments.jiyul.hyp_h26 import OUT as H26, dev300
from experiments.jiyul.hyp_h26_stage0 import OUT as S0
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_pilot as M
from experiments.jiyul.hyp_h30 import OUT as LOOP, Split, diff
from experiments.jiyul.nli_minicheck import MiniCheck
from experiments.jiyul.run import load_samsum

OUT = f"{HYP}/H30_stage2"
CONDS = {"plain": "h30plain", "s6c1": "h30s6c1"}


def dev_summaries(dev_ids, pid):
    g = jsonl_cache(f"{LOOP}/dev/generations.jsonl")
    return [M.extract(g[f"{pid}|{i}"]["text"]) for i in dev_ids]


def blind():
    dev, dev_ids = dev300()
    cl = {json.loads(l)["key"]: json.loads(l)["checklist"] or {} for l in open(f"{H26}/dev/checklists.jsonl")}
    ver = jsonl_cache(f"{LOOP}/dev/verdicts.jsonl")
    items = []
    for cond, pid in CONDS.items():
        for i, s in enumerate(dev_summaries(dev_ids, pid)):
            it = checklist_items(cl[dev_ids[i]])
            oj = [j for j, (_, o) in enumerate(it) if o]
            v = (ver.get(hashlib.sha256(f"{dev_ids[i]}|{s}".encode()).hexdigest()[:16]) or {}).get("verdict")
            if oj and v and str(v.get(str(oj[0] + 1), "")).lower() == "wrong":
                items.append({"cond": cond, "i": i, "dialogue": dev[i].x, "checklist_outcome": it[oj[0]][0], "summary": s})
    random.Random(30).shuffle(items)
    os.makedirs(OUT, exist_ok=True)
    key = {f"R{n:03d}": {"cond": x["cond"], "i": x["i"]} for n, x in enumerate(items)}
    json.dump([{"id": f"R{n:03d}"} | {k: x[k] for k in ["dialogue", "checklist_outcome", "summary"]} for n, x in enumerate(items)],
              open(f"{OUT}/blind_items.json", "w"), indent=1)
    json.dump(key, open(f"{OUT}/key.json", "w"), indent=1)
    print("blind", json.dumps(collections.Counter(x["cond"] for x in items)))


def tally():
    key = json.load(open(f"{OUT}/key.json"))
    lab = [json.loads(l) for l in open(f"{OUT}/reader_labels.jsonl")]
    assert sorted(x["id"] for x in lab) == sorted(key)
    t = {c: collections.Counter() for c in CONDS}
    for x in lab:
        t[key[x["id"]]["cond"]][x["label"]] += 1
    res = {c: dict(v) | {"fab_per300": v["fabricated"] / 300, "fab_over_per300": (v["fabricated"] + v["overstated"]) / 300} for c, v in t.items()}
    res["criterion"] = {"s6c1_fab": t["s6c1"]["fabricated"], "plain_fab_plus3": t["plain"]["fabricated"] + 3,
                        "pass": t["s6c1"]["fabricated"] <= t["plain"]["fabricated"] + 3}
    json.dump(res, open(f"{OUT}/tally.json", "w"), indent=1)
    print("tally", json.dumps(res))


def test(debug):
    """One test-319 evaluation. --debug runs the same code on 6 dev dialogues (no test data touched)."""
    t0 = time.time()
    out = OUT + ("_debug" if debug else "")
    hist = json.load(open(f"{LOOP}/history.json"))
    cmp = f"{HYP}/../compare_sonnet46_llama8b"
    s4 = json.load(open(f"{HYP}/H26_stage4/prompts.json"))
    prompts = {"plain": C.INITIAL_PROMPT, "s6c1": next(h["prompt"] for h in hist if h["pid"] == "h30s6c1"),
               "opro": json.load(open(f"{cmp}/opro_15steps_seed42_qwen_plain/summary.json"))["final_prompt"],
               "crispo": json.load(open(f"{cmp}/crispo_{'1steps_seed42_debug' if debug else '15steps_seed42'}_qwen_plain/summary.json"))["final_prompt"],
               "guide_len20_copy": s4["start"], "ex5": s4["ex5"]}
    assert prompts["guide_len20_copy"] == json.load(open(f"{HYP}/H22_copy_words/prompts.json"))["guide_len20_copy"]
    if debug:
        exs, ids = dev300()
        exs, ids, reuse = exs[:6], [f"d{i}" for i in ids[:6]], {}
    else:
        full = load_samsum("test")
        idx = json.load(open(f"{S0}/test319_full_index.json"))
        exs, ids = [full[i] for i in idx], [f"t{i}" for i in idx]
        # guide_len20_copy and ex5 were already generated once on test 319 (H26 stage 4, same Llama, T=0): reused, not rerun
        reuse = {"guide_len20_copy": "test319_start.json", "ex5": "test319_ex5.json"}
    os.makedirs(out, exist_ok=True)
    gp = f"{out}/generations.jsonl"
    have = jsonl_cache(gp)
    with open(gp, "a") as f:
        for c, fn in reuse.items():
            for i, r in zip(ids, json.load(open(f"{HYP}/H26_stage4/{fn}"))):
                if f"h30t_{c}|{i}" not in have:
                    f.write(json.dumps({"key": f"h30t_{c}|{i}", "text": f"<summary>{r['pred']}</summary>", "reused": fn}) + "\n")
    json.dump(prompts, open(f"{out}/prompts.json", "w"), indent=1)
    sp = Split(exs, ids, out, MiniCheck())
    sc = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    R = {}
    for c, p in prompts.items():
        rows = sp.rows(f"h30t_{c}", p, range(len(exs)))
        for r in rows:
            s, y = r["summary"], exs[r["i"]].y
            g = sc.score(y, s)
            r.update({"rouge1": g["rouge1"].fmeasure, "rouge2": g["rouge2"].fmeasure, "rougeL": g["rougeL"].fmeasure,
                      "rouge1_20w": sc.score(y, " ".join(s.split()[:20]))["rouge1"].fmeasure})
        R[c] = rows
    keys = ["rouge1", "rouge2", "rougeL", "rouge1_20w", "words", "nli", "qa", "Q"]
    means = {c: {k: statistics.mean(v) for k in keys if (v := [r[k] for r in R[c] if r[k] is not None])} for c in R}
    pairs = {f"s6c1-{b}": {k: diff(R["s6c1"], R[b], k) for k in keys} for b in ["plain", "opro", "crispo"]}
    gen_keys = [json.loads(l)["key"] for l in open(gp)]
    summary = {"n": len(exs), "debug": debug, "means": means, "pairs": pairs,
               "cache_keys": {"generations": len(gen_keys), "non_h30": sum(not k.startswith("h30") for k in gen_keys)},
               "reused": reuse, "minutes": round((time.time() - t0) / 60, 1)}
    json.dump(summary, open(f"{out}/test_summary.json", "w"), indent=1)
    json.dump(R, open(f"{out}/test_rows.json", "w"))
    print("test", json.dumps({c: {k: round(v, 4) for k, v in m.items()} for c, m in means.items()}), flush=True)
    for pk, d in pairs.items():
        print(pk, json.dumps({k: [round(v["diff"], 4)] + [round(x, 4) for x in v["ci95"]] for k, v in d.items()}), flush=True)
    print("minutes", summary["minutes"], "cache", summary["cache_keys"], flush=True)


if __name__ == "__main__":
    cdroot()
    if "--blind" in sys.argv:
        blind()
    elif "--tally" in sys.argv:
        tally()
    elif "--test" in sys.argv:
        test("--debug" in sys.argv)
