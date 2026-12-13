# H28 stages 1-4 (experiment session 1): pick one of four low-error outcome candidates on a fresh train sample A,
# confirm on B, ROUGE anchor on unused validation. Design card: jiyul-poc-repro/design_cards/H28.md
#   stage1  SAMSum train minus (train 200 used by H19/H26/H27, the 5 ex5 examples), random.Random(28): A 500, B 2,500
#           (disjoint); checklists (H24 stage 1, Sonnet 4.6, T=0, dialogue only) fixed for all 3,000; ids of the
#           validation dialogues not in dev 300 saved (ROUGE anchor).
#   stage2  six prompts (H26 s9c0, H26 s15c0, H27 s2c2, H27 s15c0 verbatim from history; start; ex5) on A with Llama 8B
#           T=0; Sonnet checklist verdicts twice with separate caches; outcome-slot and all-item agreement reported.
#   readA   (after the stage-0 reader passed) per condition every outcome-slot "wrong" and 50 random "present" items
#           read by hyp_h28_reader (Opus); fabrication rate = fabricated among "wrong" / dialogues (outcome "none"
#           included). Point-estimate selection: fabrication <= ex5 + 0.01, coverage and speaker > start - 0.02,
#           outcome gain > 0; largest outcome gain.
#   stage3  selected + start + ex5 on B 2,500: generation, Sonnet verdicts (once if the A outcome agreement >= 0.97,
#           else majority of three), Opus re-judging of the outcome slot (selected and start, so that the direction can
#           be compared), reading as on A plus a Sonnet second reader on 20% of the read items, NLI.
#   stage4  ROUGE-1 of the three prompts on the validation dialogues not in dev 300.
#   ../.venv/bin/python -m experiments.jiyul.hyp_h28 stage1|stage2|readA|stage3|stage4 [--debug]
import json
import os
import random
import statistics
import sys
from types import SimpleNamespace

import nltk
from datasets import load_dataset
from openai import OpenAI

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_pilot as M
from experiments.jiyul.fewshot_baseline import OUT as FS_OUT, with_examples
from experiments.jiyul.hyp_common import HYP
from experiments.jiyul.hyp_h12 import speakers
from experiments.jiyul.hyp_h13 import run_test
from experiments.jiyul.hyp_h24 import CHECKLIST, VERDICT, ask, checklist_items, parse_json, run_cached, score
from experiments.jiyul.hyp_h26 import OUT as H26
from experiments.jiyul.hyp_h21 import ols_boot
from experiments.jiyul.hyp_h26_stage0 import kappa
from experiments.jiyul.hyp_h27 import OUT as H27
from experiments.jiyul.hyp_h28_reader import OPUS, SONNET, read
from experiments.jiyul.metamorphic_loop import anth

OUT = f"{HYP}/H28_fresh_sample"
CANDS = {"h26_s9c0": (H26, 9, 0), "h26_s15c0": (H26, 15, 0), "h27_s2c2": (H27, 2, 2), "h27_s15c0": (H27, 15, 0)}


def prompts():
    p = {}
    for k, (d, st, j) in CANDS.items():
        p[k] = next(h["prompt"] for h in json.load(open(f"{d}/history.json")) if h["step"] == st and h["j"] == j)
    p["start"] = json.load(open(f"{HYP}/H22_copy_words/prompts.json"))["guide_len20_copy"]
    ex = [SimpleNamespace(**e) for e in json.load(open(f"{FS_OUT}/summary.json"))["examples"]]
    p["ex5"] = with_examples(json.load(open(f"{M.OUT}/prompts.json"))["P0"], ex)
    return p, [e.x for e in ex]


def load_split(out, name, debug):
    ids = json.load(open(f"{out}/ids.json"))[name]
    ds = load_dataset("knkarthick/samsum")["train"]
    pos = {r: i for i, r in enumerate(ds["id"])}
    exs = [SimpleNamespace(id=i, x=ds[pos[i]]["dialogue"], y=ds[pos[i]]["summary"]) for i in ids]
    return exs[:8] if debug else exs


def checklists(out, exs):
    claude = anth()

    def make(d):
        text = ask(claude, CHECKLIST.format(d=d))
        cl = parse_json(text)
        return {"checklist": cl, "raw": None if cl else text}
    cls = run_cached(f"{out}/checklists.jsonl", {e.id: e.x for e in exs}, make, workers=16)
    return [checklist_items(cls[e.id]["checklist"] or {}) for e in exs]


def stage1(out, debug):
    ds = load_dataset("knkarthick/samsum")
    _, ex5_x = prompts()
    used = set(json.load(open(f"{H26}/ids.json"))["train200_ids"])  # H19, H26 and H27 all used this train 200
    tr = ds["train"]
    rest = [i for i, (r, d) in enumerate(zip(tr["id"], tr["dialogue"])) if r not in used and d not in ex5_x and d and d.strip()]
    pick = random.Random(28).sample(rest, 3000)
    dev = set(json.load(open(f"{H26}/ids.json"))["dev300_ids"])
    anchor = [r for r in ds["validation"]["id"] if r not in dev]
    ids = {"A": [tr[i]["id"] for i in pick[:500]], "B": [tr[i]["id"] for i in pick[500:]], "anchor_validation": anchor,
           "excluded_train200": len(used), "excluded_ex5": len(ex5_x), "pool": len(rest), "seed": 28}
    json.dump(ids, open(f"{out}/ids.json", "w"), indent=1)
    exs = load_split(out, "A", debug) + ([] if debug else load_split(out, "B", debug))
    items = checklists(out, exs)
    s = {"A": len(ids["A"]), "B": len(ids["B"]), "anchor": len(anchor), "pool": len(rest), "checklists": len(exs),
         "unparsed": sum(not x for x in items), "outcome_none": sum(not any(o for _, o in x) for x in items)}
    print("stage1", json.dumps(s), flush=True)
    return s


def verdicts(path, exs, items, preds, model=None):
    """preds: {cond: [summary per item]}; returns {cond: [verdict or None]}. model OPUS: as hyp_h26_stage0 (no
    temperature, max_tokens 16000), only items with an outcome slot."""
    claude = anth()

    def one(args):
        i, s = args
        it = items[i]
        if not it:
            return {"verdict": None}
        content = VERDICT.format(d=exs[i].x, s=s, items="\n".join(f"{j + 1}. {t}" for j, (t, _) in enumerate(it)),
                                 keys=", ".join(f'"{j + 1}": "present|missing|wrong"' for j in range(len(it))))
        if model == OPUS:
            m = claude.messages.create(model=OPUS, max_tokens=16000, messages=[{"role": "user", "content": content}])
            text = "".join(b.text for b in m.content if b.type == "text")
            v = parse_json(text)
            return {"verdict": v, "raw": None if v else text, "in": m.usage.input_tokens, "out": m.usage.output_tokens}
        text = ask(claude, content)
        v = parse_json(text)
        return {"verdict": v, "raw": None if v else text}
    jobs = {f"{c}|{i}": (i, s) for c, S in preds.items() for i, s in enumerate(S)
            if model != OPUS or any(o for _, o in items[i])}
    done = run_cached(path, jobs, one, workers=16)
    return {c: [(done.get(f"{c}|{i}") or {}).get("verdict") for i in range(len(S))] for c, S in preds.items()}


def rows(exs, items, preds, ver):
    r = []
    for i, (e, x) in enumerate(zip(exs, preds)):
        sc = score(items[i], ver[i]) or {}
        sp, s = speakers(e.x), x["pred"]
        r.append({"outcome": sc.get("outcome"), "coverage": sc.get("coverage"), "error": sc.get("error"),
                  "speaker": (sum(y.lower() in s.lower() for y in sp) / len(sp)) if sp else None, "words": x["words"],
                  "one_sent": float(len(nltk.sent_tokenize(s)) == 1), "verdicts": sc.get("verdicts")})
    return r


def agreement(items, v1, v2):
    a, b, fa, fb = [], [], [], []
    for c in v1:
        for i, (x, y) in enumerate(zip(v1[c], v2[c])):
            if not (x and y):
                continue
            n = len(items[i])
            p = [str(x.get(str(j + 1), "missing")).lower() for j in range(n)]
            q = [str(y.get(str(j + 1), "missing")).lower() for j in range(n)]
            fa += p
            fb += q
            oj = [j for j, (_, o) in enumerate(items[i]) if o]
            if oj:
                a.append(p[oj[0]])
                b.append(q[oj[0]])
    k, agree = kappa(a, b)
    return {"outcome_n": len(a), "outcome_agree": agree, "outcome_kappa": k, "all_items_n": len(fa),
            "all_items_agree": sum(x == y for x, y in zip(fa, fb)) / len(fa)}


def stage2(out, debug):
    exs = load_split(out, "A", debug)
    items = checklists(out, exs)
    P, _ = prompts()
    json.dump(P, open(f"{out}/prompts.json", "w"), indent=1)
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
    gen = {c: run_test(task, p, exs, f"{out}/A_{c}.json") for c, p in P.items()}
    preds = {c: [x["pred"] for x in g] for c, g in gen.items()}
    v1 = verdicts(f"{out}/A_verdicts_r1.jsonl", exs, items, preds)
    v2 = verdicts(f"{out}/A_verdicts_r2.jsonl", exs, items, preds)
    ag = agreement(items, v1, v2)
    m = {}
    for c in P:
        r = rows(exs, items, gen[c], v1[c])
        m[c] = {k: statistics.mean(v) if (v := [x[k] for x in r if x[k] is not None]) else None
                for k in ["outcome", "coverage", "error", "speaker", "words", "one_sent"]}
    s = {"agreement_r1_r2": ag, "unparsed_r1": sum(v is None for c in v1 for v, it in zip(v1[c], items) if it),
         "unparsed_r2": sum(v is None for c in v2 for v, it in zip(v2[c], items) if it), "means_r1": m}
    print("stage2", json.dumps(s), flush=True)
    return s


def boot(a, b, reps=5000, q=(0.025, 0.975)):
    rng = random.Random(28)
    n = len(a)
    d = sorted(statistics.mean(a[i] - b[i] for i in [rng.randrange(n) for _ in range(n)]) for _ in range(reps))
    return [d[int(x * reps)] for x in q]


def final_verdicts(out, split, exs, items, preds, agree):
    """Sonnet verdicts: run 1 if the A outcome agreement >= 0.97, else the per-item majority of three runs."""
    v = [verdicts(f"{out}/{split}_verdicts_r{r}.jsonl", exs, items, preds) for r in ([1] if agree >= 0.97 else [1, 2, 3])]
    if len(v) == 1:
        return v[0]
    res = {}
    for c in preds:
        res[c] = []
        for i in range(len(exs)):
            vs = [x[c][i] for x in v if x[c][i]]
            if not vs:
                res[c].append(None)
                continue
            n = len(items[i])
            lab = [[str(x.get(str(j + 1), "missing")).lower() for x in vs] for j in range(n)]
            res[c].append({str(j + 1): max(set(l), key=l.count) for j, l in enumerate(lab)})
    return res


def reading(out, split, exs, items, preds, ver, second=False):
    """Opus reader on every outcome-slot "wrong" and 50 random "present" items per condition (and a Sonnet second
    reader on 20% of them). Returns per condition the read rows."""
    claude = anth()
    jobs, sel = {}, {}
    for c, S in preds.items():
        st = {"wrong": [], "present": []}
        for i in range(len(exs)):
            oj = [j for j, (_, o) in enumerate(items[i]) if o]
            if oj and ver[c][i]:
                lab = str(ver[c][i].get(str(oj[0] + 1), "missing")).lower()
                if lab in st:
                    st[lab].append(i)
        present = sorted(random.Random(28).sample(st["present"], min(50, len(st["present"]))))
        sel[c] = [(i, "wrong") for i in st["wrong"]] + [(i, "present") for i in present]
        for i, kind in sel[c]:
            o = next(t for t, x in items[i] if x)
            jobs[f"{c}|{i}"] = (exs[i].x, o, S[i])
    done = run_cached(f"{out}/{split}_reader_opus.jsonl", jobs, lambda a: read(claude, *a), workers=16)
    res = {c: [{"i": i, "kind": k} | {f: done[f"{c}|{i}"][f] for f in ["label", "reason"]} for i, k in sel[c]] for c in preds}
    if second:
        keys = sorted(random.Random(280).sample(sorted(jobs), round(0.2 * len(jobs))))
        sec = run_cached(f"{out}/{split}_reader_sonnet.jsonl", {k: jobs[k] for k in keys}, lambda a: read(claude, *a, model=SONNET), workers=16)
        pairs = [(done[k]["label"], sec[k]["label"], k) for k in keys]
        a, b = [x for x, _, _ in pairs], [y for _, y, _ in pairs]
        fa, fb = [x == "fabricated" for x in a], [y == "fabricated" for y in b]
        fo = lambda l: [x in ("fabricated", "overstated") for x in l]
        split_cases = [{"key": k, "opus": x, "sonnet": y, "dialogue": jobs[k][0], "outcome_item": jobs[k][1], "summary": jobs[k][2],
                        "opus_reason": done[k]["reason"], "sonnet_reason": sec[k]["reason"]} for x, y, k in pairs if x != y]
        json.dump(split_cases, open(f"{out}/{split}_reader_disagree_U8.json", "w"), indent=1)
        res["_second"] = {"n": len(keys), "agree_5way": sum(x == y for x, y in zip(a, b)) / len(a), "kappa_5way": kappa(a, b)[0],
                          "kappa_fab": kappa(fa, fb)[0], "agree_fab": kappa(fa, fb)[1], "kappa_fab_over": kappa(fo(a), fo(b))[0],
                          "disagree": len(split_cases)}
    return res


def fab_stats(rd, n):
    """per condition: counts by label among wrong / present sample, fabrication rates over all n dialogues, leniency."""
    s = {}
    for c, r in rd.items():
        if c.startswith("_"):
            continue
        w = [x["label"] for x in r if x["kind"] == "wrong"]
        p = [x["label"] for x in r if x["kind"] == "present"]
        s[c] = {"wrong": len(w), "wrong_labels": {l: w.count(l) for l in set(w)}, "present_read": len(p),
                "present_labels": {l: p.count(l) for l in set(p)},
                "fab_rate": w.count("fabricated") / n, "fab_over_rate": (w.count("fabricated") + w.count("overstated")) / n,
                "leniency": (p.count("fabricated") + p.count("overstated")) / len(p) if p else None}
    return s


def fab_vec(rd, c, n, labels=("fabricated",)):
    v = [0.0] * n
    for x in rd[c]:
        if x["kind"] == "wrong" and x["label"] in labels:
            v[x["i"]] = 1.0
    return v


def readA(out, debug):
    exs = load_split(out, "A", debug)
    items = checklists(out, exs)
    P = json.load(open(f"{out}/prompts.json"))
    gen = {c: json.load(open(f"{out}/A_{c}.json")) for c in P}
    preds = {c: [x["pred"] for x in g] for c, g in gen.items()}
    agree = json.load(open(f"{out}/summary.json"))["stage2"]["agreement_r1_r2"]["outcome_agree"]
    ver = final_verdicts(out, "A", exs, items, preds, agree)
    rd = reading(out, "A", exs, items, preds, ver)
    fs = fab_stats(rd, len(exs))
    m = {c: {k: statistics.mean(v) if (v := [x[k] for x in rows(exs, items, gen[c], ver[c]) if x[k] is not None]) else None
             for k in ["outcome", "coverage", "error", "speaker", "words", "one_sent"]} for c in P}
    st, ex = m["start"], fs["ex5"]["fab_rate"]
    table = {}
    for c in CANDS:
        fails = [n for n, ok in [("fab", fs[c]["fab_rate"] <= ex + 0.01), ("coverage", m[c]["coverage"] > st["coverage"] - 0.02),
                                 ("speaker", m[c]["speaker"] > st["speaker"] - 0.02), ("gain", m[c]["outcome"] - st["outcome"] > 0)] if not ok]
        table[c] = {"gain": m[c]["outcome"] - st["outcome"], "fab_rate": fs[c]["fab_rate"], "failed": fails}
    ok = [c for c in CANDS if not table[c]["failed"]]
    sel = max(ok, key=lambda c: table[c]["gain"]) if ok else None
    s = {"verdict_runs": 1 if agree >= 0.97 else 3, "means": m, "fabrication": fs, "selection": table, "selected": sel}
    print("readA", json.dumps(s), flush=True)
    return s


def nli_scores(exs, S):
    from experiments.jiyul.nli_minicheck import MiniCheck
    return [x["nli"] for x in MiniCheck().score([(e.x, s) for e, s in zip(exs, S)])]


def stage3(out, debug):
    summ = json.load(open(f"{out}/summary.json"))
    sel = summ["readA"]["selected"]
    assert sel, "no candidate passed on A"
    exs = load_split(out, "B", debug)
    items = checklists(out, exs)
    P = json.load(open(f"{out}/prompts.json"))
    P = {k: P[k] for k in [sel, "start", "ex5"]}
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
    gen = {c: run_test(task, p, exs, f"{out}/B_{c}.json") for c, p in P.items()}
    preds = {c: [x["pred"] for x in g] for c, g in gen.items()}
    ver = final_verdicts(out, "B", exs, items, preds, summ["stage2"]["agreement_r1_r2"]["outcome_agree"])
    op = verdicts(f"{out}/B_verdicts_opus.jsonl", exs, items, {k: preds[k] for k in [sel, "start"]}, model=OPUS)
    rd = reading(out, "B", exs, items, preds, ver, second=True)
    n = len(exs)
    fs = fab_stats(rd, n)
    nli = {c: nli_scores(exs, preds[c]) for c in P}
    R = {c: rows(exs, items, gen[c], ver[c]) for c in P}
    for c in P:
        for r, x in zip(R[c], nli[c]):
            r["nli"] = x
    RO = {c: rows(exs, items, gen[c], op[c]) for c in op}

    def cmp(a, b, keys):
        d = {}
        for k in keys:
            idx = [i for i in range(n) if a[i][k] is not None and b[i][k] is not None]
            x, y = [a[i][k] for i in idx], [b[i][k] for i in idx]
            d[k] = {"diff": statistics.mean(x) - statistics.mean(y), "ci95": boot(x, y), "n": len(idx)}
            if k != "words":
                d[k]["len_adj"] = ols_boot([u - v for u, v in zip(x, y)], [a[i]["words"] - b[i]["words"] for i in idx])
        return d
    keys = ["outcome", "coverage", "speaker", "error", "one_sent", "nli", "words"]
    mean = lambda r, k: statistics.mean(v) if (v := [x[k] for x in r if x[k] is not None]) else None
    fv = {c: fab_vec(rd, c, n) for c in P}
    fov = {c: fab_vec(rd, c, n, ("fabricated", "overstated")) for c in P}
    s = {"selected": sel, "n": n, "verdict_runs": 1 if summ["stage2"]["agreement_r1_r2"]["outcome_agree"] >= 0.97 else 3,
         "means": {c: {k: mean(R[c], k) for k in keys} for c in P},
         "sel-start": cmp(R[sel], R["start"], keys), "sel-ex5": cmp(R[sel], R["ex5"], keys),
         "opus_outcome": {"means": {c: mean(RO[c], "outcome") for c in RO}, "sel-start": cmp(RO[sel], RO["start"], ["outcome"])},
         "fabrication": fs,
         "fab_sel-ex5": {"diff": statistics.mean(fv[sel]) - statistics.mean(fv["ex5"]), "upper95_one_sided": boot(fv[sel], fv["ex5"], q=(0.95,))[0]},
         "fab_over_sel-ex5": {"diff": statistics.mean(fov[sel]) - statistics.mean(fov["ex5"]), "upper95_one_sided": boot(fov[sel], fov["ex5"], q=(0.95,))[0]},
         "second_reader": rd["_second"]}
    len_s, len_st = fs[sel]["leniency"], fs["start"]["leniency"]
    if len_s is not None and len_st is not None and len_s - len_st >= 0.05:
        s["leniency_adjusted_outcome"] = {c: s["means"][c]["outcome"] * (1 - fs[c]["leniency"]) for c in P}
    json.dump({c: rd[c] for c in P}, open(f"{out}/B_reading.json", "w"), indent=1)
    print("stage3", json.dumps(s), flush=True)
    return s


def stage4(out, debug):
    sel = json.load(open(f"{out}/summary.json"))["readA"]["selected"]
    ids = json.load(open(f"{out}/ids.json"))["anchor_validation"]
    ds = load_dataset("knkarthick/samsum")["validation"]
    pos = {r: i for i, r in enumerate(ds["id"])}
    exs = [SimpleNamespace(x=ds[pos[i]]["dialogue"], y=ds[pos[i]]["summary"]) for i in ids]
    exs = exs[:8] if debug else exs
    P = json.load(open(f"{out}/prompts.json"))
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
    g = {c: run_test(task, P[c], exs, f"{out}/anchor_{c}.json") for c in [sel, "start", "ex5"]}
    r = {c: [x["rouge1"] for x in v] for c, v in g.items()}
    w = {c: [x["words"] for x in v] for c, v in g.items()}
    s = {"n": len(exs), "rouge1": {c: statistics.mean(v) for c, v in r.items()}, "words": {c: statistics.mean(v) for c, v in w.items()}}
    for b in ["start", "ex5"]:
        s[f"sel-{b}"] = {"diff": s["rouge1"][sel] - s["rouge1"][b], "ci95": boot(r[sel], r[b]),
                         "len_adj": ols_boot([x - y for x, y in zip(r[sel], r[b])], [x - y for x, y in zip(w[sel], w[b])])}
    print("stage4", json.dumps(s), flush=True)
    return s


def main():
    debug = "--debug" in sys.argv
    cdroot()
    out = OUT + ("_debug" if debug else "")
    os.makedirs(out, exist_ok=True)
    st = sys.argv[1]
    path = f"{out}/summary.json"
    summary = json.load(open(path)) if os.path.exists(path) else {}
    summary[st] = {"stage1": stage1, "stage2": stage2, "readA": readA, "stage3": stage3, "stage4": stage4}[st](out, debug)
    json.dump(summary, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
