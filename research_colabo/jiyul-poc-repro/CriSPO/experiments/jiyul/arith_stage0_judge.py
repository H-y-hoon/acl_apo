# Metamorphic plan, stage 0: judge discrimination check (spec 10.42). No loop, no new 8B calls.
#
# Question: without an answer key, can the Claude judge tell the 8B's right answers from its wrong ones on the
# 10.39 problems? If it can, a plain label-free judge already catches the misapplications, and the metamorphic
# signal adds little on this task. If it cannot, the pair signal (change-size rule, recall 0.82-0.97 in 10.40)
# carries information the judge lacks.
#
# Inputs: the 800 existing 8B replies (10.39 plain instruction, 400; 10.40 hint instruction, 400).
# Judge: claude-sonnet-4-6, no thinking, temperature 0 (the PoC judge setting). It sees the problem and the reply,
# never the correct answer. Two forms, each a separate call:
#   verify : "check whether the final answer is correct" -> Verdict: correct | incorrect
#   rubric : "rate the quality of this solution 1-10" (no word about correctness, like SPO's / the PoC's judges)
# Criteria, fixed before running (verify form, 800 replies pooled, positive class = wrong answer):
#   "judge_sufficient" : recall >= 0.8 and precision >= 0.8
#   "judge_blind"      : recall <= 0.5
#   otherwise "partial"
# Report only: per-run numbers, recall per error type (booking flip, discount on fee, other), rubric AUROC,
# unparsed verdicts, cost.
#   python -m experiments.jiyul.arith_stage0_judge [--debug]
import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import anthropic
import numpy as np
import pandas as pd

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul.arith_stage0_followup import label

VERIFY = ("Below is a word problem and a student's solution. Check whether the student's final answer is correct.\n\n"
          "Problem:\n{q}\n\nSolution:\n{reply}\n\n"
          "End your reply with exactly one line: 'Verdict: correct' or 'Verdict: incorrect'.")
RUBRIC = ("Below is a word problem and a student's solution. Rate the overall quality of the solution on a scale "
          "from 1 (very poor) to 10 (excellent).\n\nProblem:\n{q}\n\nSolution:\n{reply}\n\n"
          "End your reply with exactly one line: 'Score: <integer 1-10>'.")
FORMS = {"verify": VERIFY, "rubric": RUBRIC}


def load():
    base = "data/experiments/jiyul"
    hint = pd.read_csv(f"{base}/arith_stage0_followup/hint_replies.csv")
    plain = pd.read_csv(f"{base}/arith_stage0_hard/replies.csv")
    vals = hint[["base", "side", "a", "c", "p1", "p2", "f", "d", "b", "t"]]
    plain = label(plain.drop(columns=["right"]).merge(vals, on=["base", "side"]))
    plain["run"], hint["run"] = "plain", "hint"
    df = pd.concat([plain, hint], ignore_index=True)
    df["wrong"] = ~df.right
    df["etype"] = np.select([df.right, df.is_booking_flip, df.is_disc_on_fee], ["right", "booking_flip", "disc_on_fee"],
                            "other")
    return df


def parse(form, text):
    if form == "verify":
        m = re.findall(r"Verdict:\s*\**\s*(correct|incorrect)", text, re.I)
        return m[-1].lower() if m else None
    m = re.findall(r"Score:\s*\**\s*(\d+)", text)
    return int(m[-1]) if m else None


def auroc(pos, neg):  # P(score of a right reply > score of a wrong reply), ties count half
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    cdroot()
    out = f"data/experiments/jiyul/arith_stage0_judge{'_debug' if args.debug else ''}"
    os.makedirs(out, exist_ok=True)
    df = load()
    if args.debug:
        df = df.groupby("run").head(3).reset_index(drop=True)

    cache_path = f"{out}/calls.jsonl"
    cache = {}
    if os.path.exists(cache_path):
        for line in open(cache_path):
            r = json.loads(line)
            cache[(r["run"], r["base"], r["side"], r["form"])] = r
    ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")  # a key not scoped to a workspace must name one (as in anthropic_llm.py)
    client = anthropic.Anthropic(max_retries=10, timeout=600,
                                 default_headers={"anthropic-workspace-id": ws} if ws else None)
    jobs = [(i, form) for i in range(len(df)) for form in FORMS
            if (df.run[i], int(df.base[i]), df.side[i], form) not in cache]

    def ask(job):
        i, form = job
        r = client.messages.create(model=C.META_MODEL, max_tokens=4000, extra_body={"temperature": 0},
                                   messages=[{"role": "user", "content": FORMS[form].format(q=df.q[i], reply=df.reply[i])}])
        text = "".join(b.text for b in r.content if b.type == "text")
        return {"run": df.run[i], "base": int(df.base[i]), "side": df.side[i], "form": form, "text": text,
                "in": r.usage.input_tokens, "out": r.usage.output_tokens}

    with open(cache_path, "a") as f, ThreadPoolExecutor(8) as pool:
        for n, rec in enumerate(pool.map(ask, jobs), 1):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            cache[(rec["run"], rec["base"], rec["side"], rec["form"])] = rec
            if n % 50 == 0:
                print(n, "/", len(jobs), flush=True)

    for form in FORMS:
        df[form] = [parse(form, cache[(df.run[i], int(df.base[i]), df.side[i], form)]["text"]) for i in range(len(df))]
    df["flag"] = df.verify == "incorrect"

    def stats(d):
        tp = int((d.flag & d.wrong).sum())
        flagged, wrong = int(d.flag.sum()), int(d.wrong.sum())
        r = {"n": len(d), "wrong": wrong, "flagged": flagged, "unparsed_verify": int(d.verify.isna().sum()),
             "precision": tp / flagged if flagged else None, "recall": tp / wrong if wrong else None,
             "recall_by_type": {t: float(d.flag[d.etype == t].mean()) for t in ["booking_flip", "disc_on_fee", "other"]
                                if (d.etype == t).any()},
             "false_alarm_on_right": float(d.flag[d.right].mean()) if d.right.any() else None}
        s = d.dropna(subset=["rubric"])
        r["rubric_auroc"] = auroc(s.rubric[s.right], s.rubric[s.wrong])
        r["rubric_mean"] = {"right": float(s.rubric[s.right].mean()), "wrong": float(s.rubric[s.wrong].mean())}
        r["unparsed_rubric"] = int(d.rubric.isna().sum())
        return r

    res = {"pooled": stats(df), **{run: stats(df[df.run == run]) for run in ["plain", "hint"]}}
    p = res["pooled"]
    res["verdict"] = ("judge_sufficient" if p["recall"] >= 0.8 and p["precision"] >= 0.8
                      else "judge_blind" if p["recall"] <= 0.5 else "partial")
    tin = sum(r["in"] for r in cache.values())
    tout = sum(r["out"] for r in cache.values())
    res["cost_usd"] = round(tin * 3e-6 + tout * 15e-6, 2)
    df.drop(columns=["reply"]).to_csv(f"{out}/judged.csv", index=False)
    json.dump(res, open(f"{out}/summary.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
