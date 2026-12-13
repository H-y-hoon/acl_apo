# H29 stage 0 (design card jiyul-poc-repro/design_cards/H29.md): re-judge existing dev-300 Llama summaries with
# Qwen3.8-27B (APO_BACKEND=qwen via qwen_backend) and compare with the Sonnet verdicts. No new generation.
#   conditions  start_r1 (H26) and H27 candidates s2c2, s4c1, s15c2, s1c1 (cache keys h27s{step}c{j})
#   caches      new folder gets only checklists.jsonl (Sonnet checklists) and generations.jsonl (Llama) copied from
#               H27_prereg_loop/dev (a superset of H26's); verdicts / judge caches start empty (checked, reported)
#   reports     item 3-class kappa, outcome-slot kappa, per-condition rates (Qwen | Sonnet), candidate - start
#               differences with paired bootstrap 95% under both judges and sign agreement, repeat agreement
#               (start re-judged without cache), minutes per 1,000 verdicts
#   criteria    (fixed before results) outcome-slot kappa >= 0.6; outcome-difference sign equal for all 4;
#               error-difference sign equal for >= 3 of 4. The verdict prompt (hyp_h24.VERDICT) is unchanged.
#   APO_BACKEND=qwen TASK_URL=http://localhost:8002/v1 ../.venv/bin/python -m experiments.jiyul.qwen_backend experiments.jiyul.hyp_h29_stage0 [--debug]
import hashlib
import json
import os
import shutil
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from experiments import cdroot
from experiments.jiyul import metamorphic_loop
from experiments.jiyul.hyp_common import HYP, paired_boot, record
from experiments.jiyul.hyp_h24 import VERDICT, ask, jsonl_cache, parse_json, score
from experiments.jiyul.hyp_h26 import Scorer, dev300
from experiments.jiyul.hyp_h26_stage0 import kappa
from experiments.jiyul.qwen_backend import qwen_client

SRC = f"{HYP}/H27_prereg_loop"
OUT = f"{HYP}/H29_stage0_qwen"
CANDS = [(2, 2), (4, 1), (15, 2), (1, 1)]


def rates(sc_rows):
    m = lambda k: statistics.mean(v) if (v := [r[k] for r in sc_rows if r.get(k) is not None]) else None
    return {k: m(k) for k in ["outcome", "error", "coverage"]}


def pdiff(c, s, k):
    idx = [i for i in range(len(s)) if c[i].get(k) is not None and s[i].get(k) is not None]
    a, b = [c[i][k] for i in idx], [s[i][k] for i in idx]
    return {"diff": statistics.mean(a) - statistics.mean(b), "ci95": list(paired_boot(a, b)), "n": len(idx)}


def main():
    debug = "--debug" in sys.argv
    assert metamorphic_loop.anth is qwen_client, "run through experiments.jiyul.qwen_backend with APO_BACKEND=qwen"
    cdroot()
    out = OUT + ("_debug" if debug else "")
    os.makedirs(f"{out}/dev", exist_ok=True)
    for f in ["checklists.jsonl", "generations.jsonl"]:
        if not os.path.exists(f"{out}/dev/{f}"):
            shutil.copy(f"{SRC}/dev/{f}", f"{out}/dev/{f}")
    judge_lines = {f: sum(1 for _ in open(p)) if os.path.exists(p := f"{out}/dev/{f}") else 0 for f in ["verdicts.jsonl", "judge_calls.jsonl"]}
    print("judge cache lines before run", judge_lines, flush=True)

    dev, ids = dev300()
    assert ids == json.load(open(f"{HYP}/H26_checklist_loop/ids.json"))["dev300_ids"]
    if debug:
        dev, ids = dev[:10], ids[:10]

    def no_call(_):
        raise RuntimeError("checklist cache miss")
    sc = Scorer(dev, ids, f"{out}/dev", no_call)
    hist = json.load(open(f"{SRC}/history.json"))
    conds = {"start_r1": ("start_r1", hist[0]["prompt"])}
    for st, j in CANDS:
        h = next(h for h in hist if h["step"] == st and h["j"] == j)
        conds[f"s{st}c{j}"] = (f"h27s{st}c{j}", h["prompt"])
    idx = list(range(len(dev)))
    missing = [f"{pid}|orig|{i}" for pid, _ in conds.values() for i in idx if f"{pid}|orig|{i}" not in sc.loop.cache]
    assert not missing, f"generation cache miss: {missing[:3]}"
    S = {c: sc.summaries(pid, p, idx) for c, (pid, p) in conds.items()}

    sonnet_cache = jsonl_cache(f"{SRC}/dev/verdicts.jsonl")
    key = lambda i, s: hashlib.sha256(f"{ids[i]}|{s}".encode()).hexdigest()[:16]
    son = {c: [score(sc.items[i], (sonnet_cache.get(key(i, s)) or {}).get("verdict")) or {} for i, s in zip(idx, S[c])] for c in conds}

    qw, sec = {}, 0.0
    for c in conds:
        t0 = time.time()
        qw[c] = sc.verdicts(idx, S[c])
        sec += time.time() - t0
    n_calls = sum(1 for _ in open(f"{out}/dev/verdicts.jsonl")) - judge_lines["verdicts.jsonl"]  # new Qwen calls (duplicate summaries are cached)

    # repeat: start re-judged without cache (same prompt and parse as Scorer.verdicts)
    def judge_once(i, s):
        it = sc.items[i]
        if not it:
            return None
        text = ask(sc.loop.claude, VERDICT.format(d=dev[i].x, s=s, items="\n".join(f"{j + 1}. {t}" for j, (t, _) in enumerate(it)),
                                                  keys=", ".join(f'"{j + 1}": "present|missing|wrong"' for j in range(len(it)))))
        return parse_json(text)
    t0 = time.time()
    with ThreadPoolExecutor(16) as pool:
        rep_raw = list(pool.map(lambda a: judge_once(*a), zip(idx, S["start_r1"])))
    rep_sec, rep_calls = time.time() - t0, sum(bool(sc.items[i]) for i in idx)
    with open(f"{out}/verdicts_repeat_start.jsonl", "w") as f:
        for i, v in zip(idx, rep_raw):
            f.write(json.dumps({"i": i, "verdict": v}) + "\n")
    rep = [score(sc.items[i], v) or {} for i, v in zip(idx, rep_raw)]

    def labels(A, B, outcome_only=False):
        a, b = [], []
        for x, y, i in zip(A, B, idx):
            if not x.get("verdicts") or not y.get("verdicts"):
                continue
            js = [len(sc.items[i]) - 1] if outcome_only else range(len(sc.items[i]))
            if outcome_only and not sc.items[i][-1][1]:
                continue
            a += [x["verdicts"][j] for j in js]
            b += [y["verdicts"][j] for j in js]
        return a, b

    def pairs(A, B, outcome_only=False, conds_=None):
        """kappa over one condition (A, B per-dialogue rows) or pooled over conds_ ({cond: (A, B)})."""
        a, b = [], []
        for x, y in (conds_.values() if conds_ else [(A, B)]):
            u, v = labels(x, y, outcome_only)
            a, b = a + u, b + v
        k, ag = kappa(a, b)
        return {"kappa": k, "agree": ag, "n": len(a)}

    summ = {"judge_cache_lines_before": judge_lines, "n_dialogues": len(idx),
            "item_3class": pairs(None, None, conds_={c: (qw[c], son[c]) for c in conds}),
            "outcome_slot": pairs(None, None, True, conds_={c: (qw[c], son[c]) for c in conds}),
            "item_3class_by_cond": {c: pairs(qw[c], son[c]) for c in conds},
            "outcome_slot_by_cond": {c: pairs(qw[c], son[c], True) for c in conds},
            "rates": {c: {"qwen": rates(qw[c]), "sonnet": rates(son[c])} for c in conds},
            "diffs": {}, "repeat_start": {"item_3class": pairs(rep, qw["start_r1"]), "outcome_slot": pairs(rep, qw["start_r1"], True)},
            "min_per_1000_verdicts": sec / 60 / n_calls * 1000 if n_calls else None, "verdict_calls": n_calls,
            "min_per_1000_verdicts_repeat": rep_sec / 60 / rep_calls * 1000, "repeat_calls": rep_calls,
            "parse_fail_qwen": {c: sum(bool(sc.items[i]) and not r.get("verdicts") for i, r in zip(idx, qw[c])) for c in conds}}
    for c in conds:
        if c == "start_r1":
            continue
        d = {}
        for k in ["outcome", "error", "coverage"]:
            q, s = pdiff(qw[c], qw["start_r1"], k), pdiff(son[c], son["start_r1"], k)
            d[k] = {"qwen": q, "sonnet": s, "same_sign": (q["diff"] > 0) == (s["diff"] > 0) and (q["diff"] != 0) == (s["diff"] != 0)}
        summ["diffs"][c] = d
    o_same = sum(d["outcome"]["same_sign"] for d in summ["diffs"].values())
    e_same = sum(d["error"]["same_sign"] for d in summ["diffs"].values())
    summ["criteria"] = {"outcome_slot_kappa_ge_0.6": summ["outcome_slot"]["kappa"] >= 0.6,
                        "outcome_sign_same_4of4": o_same == 4, "outcome_sign_same": o_same,
                        "error_sign_same_ge_3of4": e_same >= 3, "error_sign_same": e_same}
    json.dump(summ, open(f"{out}/summary.json", "w"), indent=1)
    print(json.dumps(summ), flush=True)
    if not debug:
        record("H29", "stage0_qwen_judge", "dev300",
               {"kappa_item": summ["item_3class"]["kappa"], "kappa_outcome": summ["outcome_slot"]["kappa"],
                "outcome_sign_same": o_same, "error_sign_same": e_same, "min_per_1000": summ["min_per_1000_verdicts"]},
               note="Qwen3.8-27B re-judging of existing Llama summaries vs Sonnet; verdict prompt unchanged")


if __name__ == "__main__":
    main()
