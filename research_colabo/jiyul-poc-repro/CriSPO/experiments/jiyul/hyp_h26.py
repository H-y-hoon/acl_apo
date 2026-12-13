# H26 (hypothesis ledger): a label-free loop that selects on the checklist outcome-inclusion rate behind
# conservative multi-signal gates. Stages 1-3 (experiment session 1); stage 4 (test 319) is added after the
# second session's stage 0 files exist. Design card: jiyul-poc-repro/design_cards/H26.md
#   stage 1  dev 300 = dev 100 + 200 more SAMSum validation dialogues (random.Random(26), ids saved);
#            checklists (H24 stage-1 prompt, Sonnet 4.6, T=0, dialogue only) for train 200 and dev 300, fixed once.
#   stage 2  start prompt guide_len20_copy (H22, verbatim) generated twice on dev 300 (r1, r2); per metric the noise
#            delta = half-width of the paired bootstrap 95% interval of r1 - r2; start value = mean of r1 and r2.
#   stage 3  loop: 15 steps x 3 candidates, Claude optimizer unchanged (Loop.propose). Feedback: 100 train dialogues
#            drawn anew each step (random.Random(step)) with the current prompt's summary and only "outcome stated:
#            yes/no" (no checklist text). A candidate is scored on dev 300 and accepted only if
#              outcome - current accepted value > delta_outcome, and
#              (1) words in [0.85, 1.15] x start and one-sentence share <= start + delta
#              (2) speaker inclusion >= start - 0.02   (3) coverage >= start - delta_coverage
#              (4) judge >= start - delta_judge and NLI >= start - delta_nli
#            Every candidate's metrics and failed gates are kept. No test scoring inside the loop.
# Run via: ../.venv/bin/python -m experiments.jiyul.metamorphic_loop --signal checklist_outcome [--debug]
import hashlib
import json
import os
import random
import statistics
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import nltk
from datasets import load_dataset

from experiments import cdroot
from experiments.jiyul.hyp_common import HYP, paired_boot
from experiments.jiyul.hyp_h12 import speakers
from experiments.jiyul.hyp_h24 import CHECKLIST, VERDICT, ask, checklist_items, parse_json, run_cached, score
from experiments.jiyul.metamorphic_loop import Loop, anth
from experiments.jiyul.nli_minicheck import MiniCheck
from experiments.jiyul.run import load_samsum_train_dev_test

OUT = f"{HYP}/H26_checklist_loop"
STEPS, N_FEEDBACK, BAND = 15, 100, (0.85, 1.15)
METRICS = ["outcome", "coverage", "error", "speaker", "words", "one_sent", "judge", "nli"]


def samsum_ids(split, examples):
    ds = load_dataset("knkarthick/samsum")[split]
    idx = {d: i for i, d in enumerate(ds["dialogue"])}
    return ds, [ds[idx[e.x]]["id"] for e in examples]


def dev300():
    _, dev, _ = load_samsum_train_dev_test(42)
    ds, ids = samsum_ids("validation", dev)
    rest = sorted(set(range(len(ds))) - {i for i, r in enumerate(ds["id"]) if r in set(ids)})
    extra = random.Random(26).sample(rest, 200)
    exs = dev + [SimpleNamespace(x=ds[i]["dialogue"], y=ds[i]["summary"]) for i in extra]
    return exs, ids + [ds[i]["id"] for i in extra]


class Scorer:
    """Checklist verdicts, judge and NLI for one split; generations and judge calls are cached by Loop."""

    def __init__(self, exs, ids, out, claude_cls):
        self.exs, self.ids, self.out = exs, ids, out
        self.loop = Loop("judge", None, exs, out)  # target None: no length gate; used for gen, judge, propose
        cls = run_cached(f"{out}/checklists.jsonl", {i: e.x for i, e in zip(ids, exs)}, claude_cls, workers=16)
        self.items = [checklist_items(cls[i]["checklist"] or {}) for i in ids]
        self.parsed = sum(cls[i]["checklist"] is not None for i in ids)

    def verdicts(self, idx, summaries):
        jobs = {hashlib.sha256(f"{self.ids[i]}|{s}".encode()).hexdigest()[:16]: (i, s) for i, s in zip(idx, summaries)}

        def one(args):
            i, s = args
            it = self.items[i]
            if not it:
                return {"verdict": None}
            text = ask(self.loop.claude, VERDICT.format(d=self.exs[i].x, s=s, items="\n".join(f"{j + 1}. {t}" for j, (t, _) in enumerate(it)),
                                                        keys=", ".join(f'"{j + 1}": "present|missing|wrong"' for j in range(len(it)))))
            v = parse_json(text)
            return {"verdict": v, "raw": None if v else text}
        done = run_cached(f"{self.out}/verdicts.jsonl", jobs, one, workers=16)
        return [score(self.items[i], done[k]["verdict"]) or {} for k, (i, _) in jobs.items()]

    def summaries(self, pid, prompt, idx):
        S = self.loop.gen([(f"{pid}|orig|{i}", prompt, self.exs[i].x) for i in idx])
        return [S[f"{pid}|orig|{i}"] for i in idx]


def measure(sc, pid, prompt, nli):
    """Per-item metrics of one prompt on every item of the scorer's split."""
    idx = list(range(len(sc.exs)))
    S = sc.summaries(pid, prompt, idx)
    rows = [{"i": i, "summary": s} for i, s in zip(idx, S)]
    with ThreadPoolExecutor(2) as pool:
        fj = pool.submit(sc.loop.add_judge, pid, rows)
        fv = pool.submit(sc.verdicts, idx, S)
        fj.result()
        ver = fv.result()
    ns = nli.score([(sc.exs[i].x, s) for i, s in zip(idx, S)])
    out = []
    for i, s, v, r, n in zip(idx, S, ver, rows, ns):
        sp = speakers(sc.exs[i].x)
        out.append({"summary": s, "outcome": v.get("outcome"), "coverage": v.get("coverage"), "error": v.get("error"),
                    "speaker": (sum(x.lower() in s.lower() for x in sp) / len(sp)) if sp else None, "words": len(s.split()),
                    "one_sent": float(len(nltk.sent_tokenize(s)) == 1), "judge": r["judge"], "nli": n["nli"]})
    return out


def means(rows):
    return {k: statistics.mean(v) if (v := [r[k] for r in rows if r[k] is not None]) else None for k in METRICS}


def gates(m, start, delta, current):
    failed = []
    if m["outcome"] - current <= delta["outcome"]:
        failed.append("select")
    if not (BAND[0] * start["words"] <= m["words"] <= BAND[1] * start["words"]) or m["one_sent"] > start["one_sent"] + delta["one_sent"]:
        failed.append("1")
    if m["speaker"] < start["speaker"] - 0.02:
        failed.append("2")
    if m["coverage"] < start["coverage"] - delta["coverage"]:
        failed.append("3")
    if m["judge"] < start["judge"] - delta["judge"] or m["nli"] < start["nli"] - delta["nli"]:
        failed.append("4")
    return failed


def feedback(sc, idx, S, ver, lo, hi):
    shown = [(i, s, v["outcome"]) for i, s, v in zip(idx, S, ver) if v.get("outcome") is not None]
    rate = statistics.mean(o for _, _, o in shown) if shown else 0.0
    lines = ["Each summary was checked for one thing: whether it states how the conversation ended or what was decided (the outcome). "
             f"Dialogues with no outcome are left out. Outcome stated in {sum(o for _, _, o in shown):.0f} of {len(shown)} summaries ({rate:.2f}).",
             "",
             "A new instruction is accepted only if its summaries state the outcome more often, while the mean summary length stays "
             f"between {lo} and {hi} words, the summaries keep naming the speakers and the other key information, and their overall "
             "quality and faithfulness to the dialogue do not drop."]
    for i, s, o in shown:
        lines += ["", f"<dialogue>\n{sc.exs[i].x}\n</dialogue>", f"<summary>{s}</summary>", f"Outcome stated: {'yes' if o else 'no'}"]
    return "\n".join(lines)


def run(debug):
    cdroot()
    out = OUT + ("_debug" if debug else "")
    os.makedirs(f"{out}/dev", exist_ok=True)
    os.makedirs(f"{out}/train", exist_ok=True)
    train, _, _ = load_samsum_train_dev_test(42)
    _, train_ids = samsum_ids("train", train)
    dev, dev_ids = dev300()
    json.dump({"dev300_ids": dev_ids, "train200_ids": train_ids, "extra_seed": 26}, open(f"{out}/ids.json", "w"), indent=1)
    if debug:
        train, train_ids, dev, dev_ids = train[:10], train_ids[:10], dev[:12], dev_ids[:12]
    n_fb, steps = (5, 1) if debug else (N_FEEDBACK, STEPS)

    claude = anth()

    def make_cl(d):  # H24 stage 1, verbatim
        text = ask(claude, CHECKLIST.format(d=d))
        cl = parse_json(text)
        return {"checklist": cl, "raw": None if cl else text}
    tr = Scorer(train, train_ids, f"{out}/train", make_cl)
    dv = Scorer(dev, dev_ids, f"{out}/dev", make_cl)
    nli = MiniCheck()
    summary = {"stage1": {"train_parsed": tr.parsed, "dev_parsed": dv.parsed,
                          "train_outcome_none": sum(not any(o for _, o in x) for x in tr.items),
                          "dev_outcome_none": sum(not any(o for _, o in x) for x in dv.items)}}
    print("stage1", json.dumps(summary["stage1"]), flush=True)

    # stage 2: start noise on dev
    start_prompt = json.load(open(f"{HYP}/H22_copy_words/prompts.json"))["guide_len20_copy"]
    r1, r2 = measure(dv, "start_r1", start_prompt, nli), measure(dv, "start_r2", start_prompt, nli)
    start, delta, s2 = {}, {}, {}
    for k in METRICS:
        idx = [i for i in range(len(dev)) if r1[i][k] is not None and r2[i][k] is not None]
        lo, hi = paired_boot([r1[i][k] for i in idx], [r2[i][k] for i in idx])
        m1, m2 = means(r1)[k], means(r2)[k]
        start[k], delta[k] = (m1 + m2) / 2, (hi - lo) / 2
        s2[k] = {"r1": m1, "r2": m2, "diff": m1 - m2, "ci95": [lo, hi], "delta": delta[k], "n": len(idx)}
    summary["stage2"] = s2
    print("stage2", json.dumps(s2), flush=True)

    # stage 3: loop
    lo, hi = round(BAND[0] * start["words"]), round(BAND[1] * start["words"])
    current, cur_val = start_prompt, start["outcome"]
    hist = [{"step": 0, "j": 0, "prompt": start_prompt, "metrics": start, "failed": [], "accepted": True}]
    for step in range(1, steps + 1):
        idx = random.Random(step).sample(range(len(train)), min(n_fb, len(train)))
        pid = hashlib.sha256(current.encode()).hexdigest()[:12]
        S = tr.summaries(pid, current, idx)
        fb = feedback(tr, idx, S, tr.verdicts(idx, S), lo, hi)
        cands = tr.loop.propose(current, fb)
        best = None
        for j, c in enumerate(cands):
            rows = measure(dv, f"s{step}c{j}", c, nli)
            m = means(rows)
            failed = gates(m, start, delta, cur_val)
            hist.append({"step": step, "j": j, "prompt": c, "metrics": m, "failed": failed, "accepted": False,
                         "outcome_gain": m["outcome"] - cur_val})
            if not failed and (best is None or m["outcome"] > best[1]):
                best = (c, m["outcome"], len(hist) - 1)
        if best:
            current, cur_val = best[0], best[1]
            hist[best[2]]["accepted"] = True
        print(f"step {step}: " + "; ".join(f"c{h['j']} out={h['metrics']['outcome']:.3f} w={h['metrics']['words']:.1f} failed={h['failed']}"
                                          for h in hist if h["step"] == step) + f" | current {cur_val:.3f}", flush=True)
        json.dump(hist, open(f"{out}/history.json", "w"), indent=1)
    acc = [h for h in hist if h["accepted"]]
    summary["stage3"] = {"start": start, "delta": delta, "band_words": [lo, hi], "accepted": len(acc) - 1,
                         "final": {"step": acc[-1]["step"], "prompt": acc[-1]["prompt"], "metrics": acc[-1]["metrics"]},
                         "gate_failures": {g: sum(g in h["failed"] for h in hist[1:]) for g in ["select", "1", "2", "3", "4"]},
                         "candidates": len(hist) - 1}
    json.dump(hist, open(f"{out}/history.json", "w"), indent=1)
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    print("stage3", json.dumps({k: v for k, v in summary["stage3"].items() if k != "start"}), flush=True)
