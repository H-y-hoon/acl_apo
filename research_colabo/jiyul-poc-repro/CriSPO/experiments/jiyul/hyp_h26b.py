# H26b (experiment session 1): post-hoc gate respecification; replay of the 45 saved H26 candidates on dev 300 from
# the caches (no new generation), then one test-319 evaluation of the selected prompt.
# Every metric difference is candidate - start (r1), paired bootstrap 95% over dev dialogues (5,000 reps, seed 26).
# Gates (all must pass): (1) mean words in [0.85, 1.15] x start and one-sentence share <= start + 0.02;
# (2) speaker, (3) coverage, (4) judge: upper CI bound of the difference >= 0; (5) error difference <= +0.03 (point).
# NLI is reported only. Selection: among passing candidates with outcome CI lower bound > 0, the largest outcome gain.
# Test 319 (second use; start and ex5 reuse the H26 stage-4 outputs and verdicts): Sonnet checklist verdicts,
# Opus outcome re-judging; selected - start and selected - ex5 with length correction. Items where the selected
# prompt newly states the outcome (Sonnet: start no, selected yes) are dumped for reading.
# Design card: jiyul-poc-repro/design_cards/H26.md, section H26b
#   ../.venv/bin/python -m experiments.jiyul.hyp_h26b [--debug]
import json
import os
import random
import statistics
import sys

import nltk
from openai import OpenAI

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul.hyp_common import HYP, record
from experiments.jiyul.hyp_h12 import speakers
from experiments.jiyul.hyp_h13 import run_test
from experiments.jiyul.hyp_h16 import DISCUSS
from experiments.jiyul.hyp_h19 import density
from experiments.jiyul.hyp_h24 import VERDICT, ask, checklist_items, compare, parse_json, run_cached, score
from experiments.jiyul.hyp_h26 import OUT as LOOP_OUT, METRICS, Scorer, dev300, means, measure
from experiments.jiyul.hyp_h26_stage0 import OPUS, OPUS_PRICE, OUT as S0, kappa
from experiments.jiyul.hyp_h26_stage4 import KEYS, OUT as S4
from experiments.jiyul.metamorphic_loop import anth
from experiments.jiyul.nli_minicheck import MiniCheck
from experiments.jiyul.run import load_samsum

OUT = f"{HYP}/H26b_regate"


def boot(a, b, reps=5000):
    rng = random.Random(26)
    n = len(a)
    d = sorted(statistics.mean(a[i] - b[i] for i in [rng.randrange(n) for _ in range(n)]) for _ in range(reps))
    return d[int(0.025 * reps)], d[int(0.975 * reps)]


def diff(c, s, k):
    idx = [i for i in range(len(s)) if c[i][k] is not None and s[i][k] is not None]
    a, b = [c[i][k] for i in idx], [s[i][k] for i in idx]
    return {"diff": statistics.mean(a) - statistics.mean(b), "ci95": list(boot(a, b)), "n": len(idx)}


def replay(out, debug):
    def no_call(_):
        raise RuntimeError("checklist cache miss")
    dev, ids = dev300()
    dv = Scorer(dev, ids, f"{LOOP_OUT}/dev", no_call)
    nli = MiniCheck()
    hist = json.load(open(f"{LOOP_OUT}/history.json"))
    cands = hist[1:4] if debug else hist[1:]
    s = measure(dv, "start_r1", hist[0]["prompt"], nli)
    ms = means(s)
    res = []
    for h in cands:
        c = measure(dv, f"s{h['step']}c{h['j']}", h["prompt"], nli)
        m = means(c)
        d = {k: diff(c, s, k) for k in METRICS}
        failed = []
        if not (0.85 * ms["words"] <= m["words"] <= 1.15 * ms["words"]) or m["one_sent"] > ms["one_sent"] + 0.02:
            failed.append("1")
        for g, k in [("2", "speaker"), ("3", "coverage"), ("4", "judge")]:
            if d[k]["ci95"][1] < 0:
                failed.append(g)
        if d["error"]["diff"] > 0.03:
            failed.append("5")
        res.append({"step": h["step"], "j": h["j"], "prompt": h["prompt"], "metrics": m, "diff": d, "failed": failed,
                    "eligible": not failed and d["outcome"]["ci95"][0] > 0})
        print(f"s{h['step']}c{h['j']} out {d['outcome']['diff']:+.3f} {[round(x, 3) for x in d['outcome']['ci95']]} failed={failed}", flush=True)
    el = [r for r in res if r["eligible"]]
    sel = max(el, key=lambda r: r["diff"]["outcome"]["diff"]) if el else None
    summ = {"start_r1": ms, "candidates": len(res), "passed": [f"s{r['step']}c{r['j']}" for r in res if not r["failed"]],
            "eligible": [f"s{r['step']}c{r['j']}" for r in el],
            "gate_failures": {g: sum(g in r["failed"] for r in res) for g in "12345"},
            "selected": None if sel is None else {k: sel[k] for k in ["step", "j", "prompt", "metrics", "diff"]}}
    json.dump(res, open(f"{out}/replay.json", "w"), indent=1)
    return summ


def test_eval(out, prompt, debug):
    full = load_samsum("test")
    cl = sorted((json.loads(l) for l in open(f"{S0}/checklists_test319.jsonl")), key=lambda r: r["full_test_index"])
    assert [r["full_test_index"] for r in cl] == json.load(open(f"{S0}/test319_full_index.json"))
    if debug:
        cl = cl[:8]
    test = [full[r["full_test_index"]] for r in cl]
    items = [checklist_items(r["checklist"] or {}) for r in cl]
    s4 = S4 + ("_debug" if debug else "")
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
    res = {"start": json.load(open(f"{s4}/test319_start.json")), "ex5": json.load(open(f"{s4}/test319_ex5.json")),
           "sel": run_test(task, prompt, test, f"{out}/test319_sel.json")}
    claude = anth()

    def call(model, i, s):
        it = items[i]
        if not it:
            return {"verdict": None}
        content = VERDICT.format(d=test[i].x, s=s, items="\n".join(f"{j + 1}. {t}" for j, (t, _) in enumerate(it)),
                                 keys=", ".join(f'"{j + 1}": "present|missing|wrong"' for j in range(len(it))))
        if model == "sonnet":
            text = ask(claude, content)
            v = parse_json(text)
            return {"verdict": v, "raw": None if v else text}
        m = claude.messages.create(model=OPUS, max_tokens=16000, messages=[{"role": "user", "content": content}])
        text = "".join(b.text for b in m.content if b.type == "text")
        v = parse_json(text)
        return {"verdict": v, "raw": None if v else text, "in": m.usage.input_tokens, "out": m.usage.output_tokens}
    jobs = {f"sel|{i}": (i, res["sel"][i]["pred"]) for i in range(len(test))}
    opus_jobs = {k: v for k, v in jobs.items() if any(o for _, o in items[v[0]])}
    old = lambda f: {(r := json.loads(l))["key"]: r for l in open(f)} if os.path.exists(f) else {}
    son = old(f"{s4}/verdicts_sonnet.jsonl") | run_cached(f"{out}/verdicts_sonnet.jsonl", jobs, lambda a: call("sonnet", *a), workers=16)
    new_op = run_cached(f"{out}/verdicts_opus.jsonl", opus_jobs, lambda a: call("opus", *a), workers=16)
    op = old(f"{s4}/verdicts_opus.jsonl") | new_op

    def rows(name, store):
        r = []
        for i, (e, x) in enumerate(zip(test, res[name])):
            sc = score(items[i], (store.get(f"{name}|{i}") or {}).get("verdict")) or {}
            sp, s = speakers(e.x), x["pred"]
            r.append({"outcome": sc.get("outcome"), "coverage": sc.get("coverage"), "error": sc.get("error"),
                      "speaker": (sum(y.lower() in s.lower() for y in sp) / len(sp)) if sp else None, "words": x["words"],
                      "one_sent": float(len(nltk.sent_tokenize(s)) == 1), "density": density(e.x, s),
                      "discuss": float(bool(DISCUSS.search(s))), "rouge1": x["rouge1"]})
        return r
    R = {k: rows(k, son) for k in res}
    RO = {k: rows(k, op) for k in res}
    a, b = [], []
    for i in range(len(test)):
        oj = [j for j, (_, o) in enumerate(items[i]) if o]
        vs, vo = (son.get(f"sel|{i}") or {}).get("verdict"), (op.get(f"sel|{i}") or {}).get("verdict")
        if oj and vs and vo:
            a.append(str(vs.get(str(oj[0] + 1), "missing")).lower())
            b.append(str(vo.get(str(oj[0] + 1), "missing")).lower())
    mean = lambda rs, key: statistics.mean(v) if (v := [x[key] for x in rs if x[key] is not None]) else None
    summ = {"n": len(test), "conditions": {k: {key: mean(R[k], key) for key in KEYS + ["words"]} for k in res},
            "sel-start": compare(R["sel"], R["start"], KEYS + ["words"]), "sel-ex5": compare(R["sel"], R["ex5"], KEYS + ["words"]),
            "opus_outcome": {"conditions": {k: mean(RO[k], "outcome") for k in res},
                             "sel-start": compare(RO["sel"], RO["start"], ["outcome"]), "sel-ex5": compare(RO["sel"], RO["ex5"], ["outcome"]),
                             "sel_agree_3way": kappa(a, b)[1], "sel_kappa_3way": kappa(a, b)[0], "n": len(a),
                             "usd": sum(x.get("in", 0) * OPUS_PRICE[0] + x.get("out", 0) * OPUS_PRICE[1] for x in new_op.values()) / 1e6}}
    new = [{"i": i, "dialogue": test[i].x, "start": res["start"][i]["pred"], "sel": res["sel"][i]["pred"],
            "outcome_items": [t for t, o in items[i] if o]}
           for i in range(len(test)) if R["start"][i]["outcome"] == 0 and R["sel"][i]["outcome"] == 1]
    summ["newly_outcome"] = len(new)
    json.dump(random.Random(26).sample(new, min(20, len(new))), open(f"{out}/newly_outcome20.json", "w"), indent=1)
    return summ


def main():
    debug = "--debug" in sys.argv
    cdroot()
    out = OUT + ("_debug" if debug else "")
    os.makedirs(out, exist_ok=True)
    summary = {"replay": replay(out, debug)}
    print("replay", json.dumps({k: v for k, v in summary["replay"].items() if k != "selected"}), flush=True)
    sel = summary["replay"]["selected"]
    if sel:
        print("selected", f"s{sel['step']}c{sel['j']}", json.dumps(sel["diff"]), flush=True)
        summary["test"] = test_eval(out, sel["prompt"], debug)
        print("test", json.dumps(summary["test"]), flush=True)
        if not debug:
            t = summary["test"]
            ci = {f"{k}_{p}": v["ci95"] for p in ["sel-start", "sel-ex5"] for k, v in t[p].items()}
            ci |= {f"{k}_len_adj_{p}": v["len_adj"][1] for p in ["sel-start", "sel-ex5"] for k, v in t[p].items() if "len_adj" in v}
            record("H26b", f"sel_s{sel['step']}c{sel['j']}", "test319", t["conditions"]["sel"] | {"outcome_opus": t["opus_outcome"]["conditions"]["sel"]},
                   ci, note="post-hoc regate replay of H26 candidates; test 319 second use")
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
