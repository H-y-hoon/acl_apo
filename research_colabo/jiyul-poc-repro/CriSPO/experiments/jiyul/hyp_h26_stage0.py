# H26 stage 0 (experiment session 2):
#   (1) second judge: claude-opus-5-5 re-judges H24 summaries with the H24 verdict prompt unchanged (hyp_h24.VERDICT),
#       on (a) the outcome / value synthetic pairs (ex5 originals and edits, test first 100) and (b) guide_len20_copy
#       (H22 r0) and ex5 (noise_floor r0) on test 500. Agreement with Sonnet: outcome-slot agreement and Cohen's kappa,
#       all-item kappa (present / missing / wrong), and whether the outcome gap reproduces (paired bootstrap).
#       Opus 5.5 rejects `temperature` (400) and always thinks, so it runs with its defaults; only text blocks are parsed.
#   (2) test 319: the SAMSum test dialogues not in test 500; checklists made with the H24 stage-1 method (dialogue only,
#       Sonnet 4.6, T=0) and frozen. No summaries or ROUGE here.
# Design card: jiyul-poc-repro/design_cards/H26.md (stage 0)
#   ../.venv/bin/python -m experiments.jiyul.hyp_h26_stage0 [--debug]
import argparse
import collections
import json
import os
import statistics

from experiments import cdroot
from experiments.jiyul.hyp_common import HYP, USAGE, paired_boot, record
from experiments.jiyul.hyp_h21 import ols_boot
from experiments.jiyul.hyp_h24 import CHECKLIST, OUTPUTS, VERDICT, ask, checklist_items, parse_json, run_cached, score
from experiments.jiyul.metamorphic_loop import anth
from experiments.jiyul.run import load_samsum, load_samsum_train_dev_test

OUT = f"{HYP}/H26_stage0"
H24 = f"{HYP}/H24_checklist"
OPUS = "claude-opus-5-5"
OPUS_PRICE = (4.0, 20.0)  # USD per million tokens (input, output); not in hyp_common.PRICE, so computed here


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else 1.0, po


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    cdroot()
    out = OUT + ("_debug" if a.debug else "")
    os.makedirs(out, exist_ok=True)
    _, _, test = load_samsum_train_dev_test(42)
    n = 6 if a.debug else len(test)
    claude = anth()

    # (1) second judge
    cls = {json.loads(l)["key"]: json.loads(l) for l in open(f"{H24}/checklists.jsonl")}
    items = [checklist_items(cls[str(i)]["checklist"] or {}) for i in range(len(test))]
    syn = {json.loads(l)["key"]: json.loads(l) for l in open(f"{H24}/synthetic.jsonl")}
    son = {json.loads(l)["key"]: json.loads(l) for l in open(f"{H24}/verdicts.jsonl")}
    outs = {k: json.load(open(OUTPUTS[k])) for k in ["ex5", "guide_len20_copy"]}
    jobs = {f"{k}|{i}": (i, outs[k][i]["pred"]) for k in outs for i in range(n)}
    jobs |= {f"syn_{kind}|{i}": (i, syn[f"{kind}|{i}"]["edit"]) for kind in ["outcome", "value"] for i in range(min(n, 100))
             if syn[f"{kind}|{i}"].get("edit")}

    def verdict(args):
        i, s = args
        it = items[i]
        m = claude.messages.create(model=OPUS, max_tokens=16000, messages=[{"role": "user", "content": VERDICT.format(
            d=test[i].x, s=s, items="\n".join(f"{j + 1}. {t}" for j, (t, _) in enumerate(it)),
            keys=", ".join(f'"{j + 1}": "present|missing|wrong"' for j in range(len(it))))}])
        text = "".join(b.text for b in m.content if b.type == "text")
        v = parse_json(text)
        return {"verdict": v, "raw": None if v else text, "in": m.usage.input_tokens, "out": m.usage.output_tokens, "stop": m.stop_reason}
    opus = run_cached(f"{out}/verdicts_opus.jsonl", jobs, verdict)

    def labels(store, key, i):
        v = store[key]["verdict"]
        return [str(v.get(str(j + 1), "missing")).lower() for j in range(len(items[i]))] if v else None
    s1 = {"jobs": len(jobs), "opus_unparsed": sum(x["verdict"] is None for x in opus.values()),
          "opus_max_tokens_stops": sum(x.get("stop") == "max_tokens" for x in opus.values())}
    out_s, out_o, all_s, all_o = [], [], [], []
    by_set = collections.defaultdict(lambda: [[], []])
    for key in jobs:
        i = jobs[key][0]
        ls, lo = labels(son, key, i), labels(opus, key, i)
        if ls is None or lo is None:
            continue
        all_s += ls
        all_o += lo
        oj = [j for j, (_, o) in enumerate(items[i]) if o]
        if oj:
            out_s.append(ls[oj[0]])
            out_o.append(lo[oj[0]])
            grp = key.split("|")[0]
            by_set[grp][0].append(ls[oj[0]])
            by_set[grp][1].append(lo[oj[0]])
    k3, p3 = kappa(out_s, out_o)
    k2, p2 = kappa([x == "present" for x in out_s], [x == "present" for x in out_o])
    ka, pa = kappa(all_s, all_o)
    s1 |= {"outcome_slot": {"n": len(out_s), "agree_3way": p3, "kappa_3way": k3, "agree_present_vs_not": p2, "kappa_present_vs_not": k2,
                            "confusion_sonnet_to_opus": collections.Counter(f"{x}->{y}" for x, y in zip(out_s, out_o)),
                            "by_set": {g: dict(zip(["agree_3way", "kappa_3way"][::-1], kappa(*v))) | {"n": len(v[0])} for g, v in by_set.items()}},
           "all_items": {"n": len(all_s), "agree": pa, "kappa": ka}}

    # (b) outcome gap with each judge
    def rows(store, k):
        r = []
        for i in range(n):
            sc = score(items[i], store[f"{k}|{i}"]["verdict"]) or {}
            r.append({"outcome": sc.get("outcome"), "coverage": sc.get("coverage"), "error": sc.get("error"), "words": outs[k][i]["words"]})
        return r
    gap = {}
    for name, store in [("sonnet", son), ("opus", opus)]:
        A, B = rows(store, "guide_len20_copy"), rows(store, "ex5")
        gap[name] = {}
        for key in ["outcome", "coverage", "error"]:
            idx = [i for i in range(n) if A[i][key] is not None and B[i][key] is not None]
            x, y = [A[i][key] for i in idx], [B[i][key] for i in idx]
            gap[name][key] = {"guide_len20_copy": statistics.mean(x), "ex5": statistics.mean(y), "diff": statistics.mean(x) - statistics.mean(y),
                              "ci95": list(paired_boot(x, y)), "len_adj": ols_boot([u - v for u, v in zip(x, y)], [A[i]["words"] - B[i]["words"] for i in idx]), "n": len(idx)}
    s1["gap_guide_len20_copy-ex5"] = gap
    # synthetic direction with the second judge (same metric as H24 stage 3)
    syn_dir = {}
    for kind, metric in [("outcome", "outcome"), ("value", "error")]:
        b = w = t = 0
        for i in range(min(n, 100)):
            if f"syn_{kind}|{i}" not in jobs:
                continue
            o, e = score(items[i], opus[f"ex5|{i}"]["verdict"]), score(items[i], opus[f"syn_{kind}|{i}"]["verdict"])
            if not o or not e or o[metric] is None or e[metric] is None:
                continue
            d = (o[metric] - e[metric]) * (-1 if kind == "value" else 1)
            b, w, t = b + (d > 0), w + (d < 0), t + (d == 0)
        syn_dir[kind] = {"orig_better": b, "edit_better": w, "tie": t, "agree_all": b / (b + w + t) if b + w + t else None,
                         "agree_excl_ties": b / (b + w) if b + w else None}
    s1["synthetic_direction_opus"] = syn_dir
    k = s1["outcome_slot"]["kappa_3way"]
    same_dir = (gap["opus"]["outcome"]["diff"] < 0) == (gap["sonnet"]["outcome"]["diff"] < 0)
    s1["criterion"] = {"outcome_kappa_3way_ge_0.6": k >= 0.6, "outcome_kappa_binary_ge_0.6": s1["outcome_slot"]["kappa_present_vs_not"] >= 0.6,
                       "gap_same_direction": same_dir}
    tin = sum(x.get("in", 0) for x in opus.values())
    tout = sum(x.get("out", 0) for x in opus.values())
    s1["opus_tokens"] = {"in": tin, "out": tout, "usd": (tin * OPUS_PRICE[0] + tout * OPUS_PRICE[1]) / 1e6}
    print("second judge", json.dumps(s1, default=str), flush=True)

    # (2) test 319 checklists
    full = load_samsum(split="test")
    used = {e.x for e in test}
    rest = [(i, e) for i, e in enumerate(full) if e.x not in used]
    rest = rest[:4] if a.debug else rest

    def make_cl(idx):
        text = ask(claude, CHECKLIST.format(d=full[idx].x))
        cl = parse_json(text)
        return {"full_test_index": idx, "x": full[idx].x, "checklist": cl, "raw": None if cl else text}
    cl319 = run_cached(f"{out}/checklists_test319.jsonl", {str(i): i for i, _ in rest}, make_cl)
    json.dump([i for i, _ in rest], open(f"{out}/test319_full_index.json", "w"))
    it319 = [checklist_items(cl319[str(i)]["checklist"] or {}) for i, _ in rest]
    s2 = {"n": len(rest), "parsed": sum(cl319[str(i)]["checklist"] is not None for i, _ in rest),
          "mean_items": statistics.mean(len(x) for x in it319), "outcome_none": sum(not any(o for _, o in x) for x in it319)}
    print("test319", json.dumps(s2), flush=True)
    summary = {"second_judge": s1, "test319_checklists": s2}
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1, default=str)
    if not a.debug:
        o = s1["outcome_slot"]
        record("H26", "stage0_second_judge", "test", {"outcome_kappa_3way": o["kappa_3way"], "outcome_agree_3way": o["agree_3way"],
               "outcome_kappa_binary": o["kappa_present_vs_not"], "all_items_kappa": s1["all_items"]["kappa"],
               "opus_outcome_gap": gap["opus"]["outcome"]["diff"], "sonnet_outcome_gap": gap["sonnet"]["outcome"]["diff"]},
               {"opus_outcome_gap": gap["opus"]["outcome"]["ci95"], "opus_outcome_gap_len_adj": gap["opus"]["outcome"]["len_adj"][1]},
               note=f"second judge {OPUS} (no temperature: rejected by the model); criterion {s1['criterion']}")
        record("H26", "stage0_test319_checklists", "test319", s2, note="frozen, Sonnet 4.6 T=0, dialogue only")


if __name__ == "__main__":
    main()
