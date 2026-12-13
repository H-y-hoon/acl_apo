# H24 (hypothesis ledger): a label-free key-fact checklist to re-measure content parity (tool validation, then comparison).
#   stage 0  fact extractor format fixes (values3 / fact_acc3; values2 and hyp_h21.fact_acc are left unchanged):
#            a clock time h:00 and a bare number h (or h+12) count as the same value; ordinals count as numbers
#            ("third", "3rd" -> 3); dotted/slashed dates in the dialogue ("21.11", "21/11") give the day number and month.
#   stage 1  checklist: Sonnet 4.6, T=0, dialogue only, 3-6 key facts with a mandatory outcome/decision slot ("none" if
#            there is none), saved once for test 500.
#   stage 2  per-summary item verdicts (not pairwise): present / missing / wrong. coverage = present / items,
#            outcome inclusion = outcome item present (dialogues with outcome "none" excluded), error = any item wrong.
#   stage 3  sensitivity checks: synthetic edits of the ex5 outputs (test first 100) - outcome replaced by a "discuss"
#            sentence, one speaker name replaced by a pronoun, one number/time/date changed; natural pair len20 vs ex5;
#            null pair guide_len20 r1 vs r2 (H22 noise check).
#   stage 4  comparison on test 500: guide_len20_copy (H22 r0) vs ex5 (main); guide_len20, len20, copy_inform (H23 r1).
# Circularity: Sonnet is also the optimizer of H19; mark it if this tool is used as a selection signal.
# Design card: jiyul-poc-repro/design_cards/H24.md
#   ../.venv/bin/python -m experiments.jiyul.hyp_h24 [--debug]
import argparse
import json
import os
import random
import re
import statistics
from concurrent.futures import ThreadPoolExecutor

from rouge_score.rouge_scorer import RougeScorer

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_b1v2 as B
from experiments.jiyul import metamorphic_pilot as M
from experiments.jiyul.hyp_common import HYP, paired_boot, record
from experiments.jiyul.hyp_h21 import fact_acc, ols_boot
from experiments.jiyul.metamorphic_loop import anth
from experiments.jiyul.run import load_samsum_train_dev_test

OUT = f"{HYP}/H24_checklist"
KINDS = ["number", "day", "time", "month"]
OUTPUTS = {"ex5": f"{HYP}/noise_floor/P0_ex5_test_r0.json", "guide_len20_copy": f"{HYP}/H22_copy_words/test_guide_len20_copy.json",
           "guide_len20": f"{HYP}/H18_guide_len20/test_guide_len20.json", "len20": f"{HYP}/H16_annotator_guide/test_len20.json",
           "copy_inform": f"{HYP}/H23_informative/test_copy_inform_r1.json",
           "guide_len20_r1": f"{HYP}/H22_copy_words/noise_check/test_guide_len20_r1.json",
           "guide_len20_r2": f"{HYP}/H22_copy_words/noise_check/test_guide_len20_r2.json"}
N_SYN = 100

# ---------- stage 0 ----------
ORD_WORDS = {w: i + 1 for i, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split())}
ORD_RE = re.compile(r"\b(\d{1,4})(?:st|nd|rd|th)\b", re.I)
DATE_RE = re.compile(r"\b(\d{1,2})[./](\d{1,2})\b(?![./:]\d)")


def values3(text):
    """{(kind, value)} with ordinals as numbers and dotted/slashed dates as (day number, month)."""
    vals = {(k, v) for k in KINDS for v in B.values2(text, k)}
    t = text.lower()
    vals |= {("number", int(m.group(1))) for m in ORD_RE.finditer(text)}
    vals |= {("number", n) for w, n in ORD_WORDS.items() if re.search(rf"\b{w}\b", t)}
    for m in DATE_RE.finditer(text):
        if TIME_LIKE.match(text, m.start()):
            continue
        a, b = int(m.group(1)), int(m.group(2))
        for d, mo in ((a, b), (b, a)):
            if 1 <= d <= 31 and 1 <= mo <= 12:
                vals |= {("number", d), ("month", mo - 1)}
    return vals


TIME_LIKE = re.compile(r"\d{1,2}[.:]\d{2}\s?(am|pm|a\.m\.|p\.m\.)", re.I)


def supported(kv, facts):
    k, v = kv
    if kv in facts:
        return True
    if k == "time" and v[1] == 0:  # "9 pm" against a bare "9" (or "21") in the dialogue
        return any(fk == "number" and fv % 12 == v[0] for fk, fv in facts)
    if k == "number":  # bare number in the summary against a clock time in the dialogue
        return any(fk == "time" and fv == (v % 12, 0) for fk, fv in facts)
    return False


def fact_acc3(dialogue, summary):
    vals = values3(summary)
    if not vals:
        return None
    facts = values3(dialogue)
    return sum(supported(x, facts) for x in vals) / len(vals)


# ---------- stage 1-2 ----------
CHECKLIST = """Read this chat dialogue and list its key facts: the information a good summary must contain.

<dialogue>
{d}
</dialogue>

Give 2 to 5 key facts as short sentences (who did, said, wants or plans what; important numbers, times, places), and separately the outcome: how the conversation ended or what was decided, as one short sentence, or "none" if nothing was decided or concluded. Answer with JSON only:
{{"facts": ["...", "..."], "outcome": "..." }}"""

VERDICT = """Check a summary of a chat dialogue against a checklist of key facts.

<dialogue>
{d}
</dialogue>

<checklist>
{items}
</checklist>

<summary>{s}</summary>

For each checklist item decide whether the summary states it ("present"), does not state it ("missing"), or states it incorrectly or contradicts it ("wrong"). Judge meaning, not wording. Answer with JSON only, one key per item number:
{{{keys}}}"""

SYN = {
    "outcome": "Rewrite the summary so that it no longer states how the conversation ended or what was decided: remove the clause with the outcome or decision and replace it with a sentence of the form \"<speakers> discuss ...\". Keep about the same number of words ({n}).",
    "speaker": "Rewrite the summary replacing exactly one speaker's name with a pronoun (he, she or they), so that this person is no longer named. Change nothing else.",
    "value": "Change exactly one number, time or date in the summary to a different, wrong value. Change nothing else.",
}


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def ask(claude, content, max_tokens=1000):
    m = claude.messages.create(model=C.META_MODEL, max_tokens=max_tokens, extra_body={"temperature": 0},
                               messages=[{"role": "user", "content": content}])
    return "".join(b.text for b in m.content if b.type == "text")


def jsonl_cache(path):
    done = {}
    if os.path.exists(path):
        for line in open(path):
            x = json.loads(line)
            done[x["key"]] = x
    return done


def run_cached(path, jobs, fn, workers=8):
    """jobs: {key: args}; fn(args) -> dict. Results are appended to path as they finish."""
    done = jsonl_cache(path)
    todo = [k for k in jobs if k not in done]

    def one(k):
        return {"key": k} | fn(jobs[k])
    with ThreadPoolExecutor(workers) as pool, open(path, "a") as f:
        for x in pool.map(one, todo):
            done[x["key"]] = x
            f.write(json.dumps(x) + "\n")
            f.flush()
    return done


def checklist_items(cl):
    """[(text, is_outcome)]; outcome kept only if not 'none'."""
    items = [(t, False) for t in cl.get("facts", [])][:5]
    o = (cl.get("outcome") or "").strip()
    if o and o.lower().strip(".") != "none":
        items.append((o, True))
    return items


def score(items, verdict):
    if not items or verdict is None:
        return None
    v = [str(verdict.get(str(j + 1), "missing")).lower() for j in range(len(items))]
    out_idx = [j for j, (_, o) in enumerate(items) if o]
    return {"coverage": sum(x == "present" for x in v) / len(v), "error": float(any(x == "wrong" for x in v)),
            "outcome": (float(v[out_idx[0]] == "present") if out_idx else None), "verdicts": v}


# ---------- comparison helpers ----------
def compare(a, b, keys):
    d = {}
    for key in keys:
        idx = [i for i in range(len(a)) if a[i].get(key) is not None and b[i].get(key) is not None]
        if len(idx) < 2:
            continue
        x, y = [a[i][key] for i in idx], [b[i][key] for i in idx]
        d[key] = {"diff": statistics.mean(x) - statistics.mean(y), "ci95": list(paired_boot(x, y)), "n": len(idx)}
        if key != "words":
            d[key]["len_adj"] = ols_boot([u - v for u, v in zip(x, y)], [a[i]["words"] - b[i]["words"] for i in idx])
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    cdroot()
    out = OUT + ("_debug" if a.debug else "")
    os.makedirs(out, exist_ok=True)
    _, _, test = load_samsum_train_dev_test(42)
    n_test, n_syn = (6, 6) if a.debug else (len(test), N_SYN)
    test = test[:n_test]
    outs = {k: json.load(open(p))[:n_test] for k, p in OUTPUTS.items()}
    claude = anth()
    summary = {}

    # stage 0: H21 fact accuracy re-computed with the fixed extractor
    s0 = {}
    for k in ["guide_len20", "ex5"]:
        old = [fact_acc(e.x, r["pred"]) for e, r in zip(test, outs[k])]
        new = [fact_acc3(e.x, r["pred"]) for e, r in zip(test, outs[k])]
        s0[k] = {"old_mean": statistics.mean([x for x in old if x is not None] or [0]), "old_n": sum(x is not None for x in old),
                 "new_mean": statistics.mean([x for x in new if x is not None] or [0]), "new_n": sum(x is not None for x in new)}
    rows0 = {k: [{"fact_acc3": fact_acc3(e.x, r["pred"]), "fact_acc_old": fact_acc(e.x, r["pred"]), "words": r["words"]} for e, r in zip(test, outs[k])]
             for k in ["guide_len20", "ex5"]}
    s0["guide_len20-ex5"] = compare(rows0["guide_len20"], rows0["ex5"], ["fact_acc_old", "fact_acc3"])
    summary["stage0"] = s0
    print("stage0", json.dumps(s0), flush=True)

    # stage 1: checklists
    def make_cl(i):
        text = ask(claude, CHECKLIST.format(d=test[i].x))
        cl = parse_json(text)
        return {"checklist": cl, "raw": None if cl else text}
    cls = run_cached(f"{out}/checklists.jsonl", {str(i): i for i in range(n_test)}, make_cl)
    items = [checklist_items(cls[str(i)]["checklist"] or {}) for i in range(n_test)]
    summary["stage1"] = {"parsed": sum(cls[str(i)]["checklist"] is not None for i in range(n_test)),
                         "mean_items": statistics.mean(len(x) for x in items),
                         "outcome_none": sum(not any(o for _, o in x) for x in items)}
    print("stage1", json.dumps(summary["stage1"]), flush=True)

    # stage 3a: synthetic edits of ex5 outputs (test first n_syn)
    def make_syn(args):
        kind, i = args
        orig = outs["ex5"][i]["pred"]
        n = len(orig.split())
        if kind == "value" and not values3(orig):
            return {"edit": None, "skip": "no value"}
        if kind == "outcome" and not any(o for _, o in items[i]):
            return {"edit": None, "skip": "outcome none"}
        for t in range(3):
            text = ask(claude, f"<dialogue>\n{test[i].x}\n</dialogue>\n\n<summary>{orig}</summary>\n\n{SYN[kind].format(n=n)} "
                       "Answer with the rewritten summary only, inside <summary> tags.")
            e = M.extract(text)
            if e and abs(len(e.split()) - n) <= 0.2 * n and e != orig:
                return {"edit": e, "tries": t + 1}
        return {"edit": None, "skip": f"length check failed: {e}"}
    syn = run_cached(f"{out}/synthetic.jsonl", {f"{k}|{i}": (k, i) for k in SYN for i in range(min(n_syn, n_test))}, make_syn)

    # stage 2: verdicts for every summary needed
    jobs = {f"{k}|{i}": (i, outs[k][i]["pred"]) for k in OUTPUTS for i in range(n_test)}
    jobs |= {f"syn_{key}": (int(key.split("|")[1]), x["edit"]) for key, x in syn.items() if x.get("edit")}

    def verdict(args):
        i, s = args
        it = items[i]
        if not it:
            return {"verdict": None}
        text = ask(claude, VERDICT.format(d=test[i].x, s=s, items="\n".join(f"{j + 1}. {t}" for j, (t, _) in enumerate(it)),
                                          keys=", ".join(f'"{j + 1}": "present|missing|wrong"' for j in range(len(it)))))
        v = parse_json(text)
        return {"verdict": v, "raw": None if v else text}
    vs = run_cached(f"{out}/verdicts.jsonl", jobs, verdict)
    summary["stage2"] = {"calls": len(vs), "unparsed": sum(x["verdict"] is None for x in vs.values())}

    scorer = RougeScorer(["rouge1"], use_stemmer=True)

    def rows(name):
        r = []
        for i in range(n_test):
            pred = outs[name][i]["pred"]
            sc = score(items[i], vs[f"{name}|{i}"]["verdict"]) or {}
            r.append({"coverage": sc.get("coverage"), "outcome": sc.get("outcome"), "error": sc.get("error"),
                      "fact_acc3": fact_acc3(test[i].x, pred), "rouge1": outs[name][i]["rouge1"], "words": outs[name][i]["words"]})
        return r
    R = {k: rows(k) for k in OUTPUTS}

    # stage 3: sensitivity
    metric = {"outcome": "outcome", "speaker": "coverage", "value": "error"}
    s3 = {"synthetic": {}}
    for kind in SYN:
        better = worse = tie = 0
        examples = []
        for i in range(min(n_syn, n_test)):
            x = syn[f"{kind}|{i}"]
            if not x.get("edit"):
                continue
            o = score(items[i], vs[f"ex5|{i}"]["verdict"])
            e = score(items[i], vs[f"syn_{kind}|{i}"]["verdict"])
            if not o or not e or o[metric[kind]] is None or e[metric[kind]] is None:
                continue
            # original is better: higher outcome / coverage, lower error
            d = (o[metric[kind]] - e[metric[kind]]) * (-1 if kind == "value" else 1)
            better, worse, tie = better + (d > 0), worse + (d < 0), tie + (d == 0)
            examples.append({"i": i, "orig": outs["ex5"][i]["pred"], "edit": x["edit"], "orig_score": o[metric[kind]], "edit_score": e[metric[kind]]})
        n = better + worse + tie
        s3["synthetic"][kind] = {"metric": metric[kind], "n": n, "orig_better": better, "edit_better": worse, "tie": tie,
                                 "agree_all": better / n if n else None, "agree_excl_ties": better / (better + worse) if better + worse else None,
                                 "skipped": sum(1 for i in range(min(n_syn, n_test)) if not syn[f"{kind}|{i}"].get("edit")),
                                 "examples": random.Random(42).sample(examples, min(4, len(examples)))}
    s3["natural_len20-ex5"] = compare(R["len20"], R["ex5"], ["coverage", "outcome", "error"])
    s3["null_r1-r2"] = compare(R["guide_len20_r1"], R["guide_len20_r2"], ["coverage", "outcome", "error"])
    null_ok = all(s3["null_r1-r2"][k]["ci95"][0] <= 0 <= s3["null_r1-r2"][k]["ci95"][1] for k in ["coverage", "outcome"] if k in s3["null_r1-r2"])
    syn_ok_all = all((v["agree_all"] or 0) >= 0.8 for v in s3["synthetic"].values())
    syn_ok_excl = all((v["agree_excl_ties"] or 0) >= 0.8 for v in s3["synthetic"].values())
    s3["pass"] = {"synthetic_all_pairs": syn_ok_all, "synthetic_excl_ties": syn_ok_excl, "null": null_ok,
                  "pass_strict": syn_ok_all and null_ok, "pass_excl_ties": syn_ok_excl and null_ok}
    summary["stage3"] = s3
    print("stage3", json.dumps({k: v for k, v in s3.items() if k != "synthetic"} | {"synthetic": {k: {kk: vv for kk, vv in v.items() if kk != "examples"} for k, v in s3["synthetic"].items()}}), flush=True)

    # stage 4: comparison
    keys = ["coverage", "outcome", "error", "fact_acc3", "rouge1"]
    s4 = {"conditions": {k: {key: (statistics.mean(v) if (v := [x[key] for x in R[k] if x[key] is not None]) else None) for key in keys + ["words"]}
                         for k in ["ex5", "guide_len20_copy", "guide_len20", "len20", "copy_inform"]}}
    for p in ["guide_len20_copy", "guide_len20", "len20", "copy_inform"]:
        s4[f"{p}-ex5"] = compare(R[p], R["ex5"], keys)
    summary["stage4"] = s4
    print("stage4", json.dumps(s4), flush=True)
    if not a.debug:
        note = f"checklist tool; validation pass_strict={s3['pass']['pass_strict']} pass_excl_ties={s3['pass']['pass_excl_ties']}"
        for k, v in s3["synthetic"].items():
            record("H24", f"stage3_synthetic_{k}", "test[:100]", {kk: vv for kk, vv in v.items() if kk != "examples"}, note=note)
        record("H24", "stage3_null_r1-r2", "test", {k: v["diff"] for k, v in s3["null_r1-r2"].items()}, {k: v["ci95"] for k, v in s3["null_r1-r2"].items()}, note=note)
        for p in ["guide_len20_copy", "guide_len20", "len20", "copy_inform"]:
            d = s4[f"{p}-ex5"]
            record("H24", f"{p}-ex5", "test", {k: v["diff"] for k, v in d.items()} | {f"{k}_len_adj": v["len_adj"][0] for k, v in d.items() if "len_adj" in v},
                   {k: v["ci95"] for k, v in d.items()} | {f"{k}_len_adj": v["len_adj"][1] for k, v in d.items() if "len_adj" in v}, note=note)
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
