# Metamorphic plan, stage 0 (spec 10.38): base omission rate of Llama-3.1-8B on templated arithmetic. No loop, no Claude.
# Four problem types, 100 base problems each, every base paired with a partner that changes one value:
#   fee      : N tickets at $P plus $F service fee per ticket. correct N*(P+F), omission N*P. Partner: F changed.
#   discount : N items at $P, D% off the whole order.          correct N*P*(1-D), omission N*P. Partner: D changed.
#   shipping : N items at $P, shipping $S, free from $T.       base is above T: correct N*P, omission N*P+S.
#              Partner: T raised above N*P, so the correct answer becomes N*P+S.
#   irrelevant: N tickets at $P, plus an unrelated number.      correct N*P. Partner: the unrelated number changed.
# Sensitivity failure (fee, discount, shipping): both answers of a pair equal although the correct answers differ.
# Invariance failure (irrelevant): the two answers differ.
# One instruction, temperature 0, max 512 tokens; answer parsed from "Answer: <number>", else the last number.
# Pass criteria, fixed before running:
#   "go"        : fee omission >= 10% with Wilson 95% lower bound >= 5%, and discount omission >= 10%
#   "too_easy"  : fee and discount omission both < 5%  (then: harder problems or a smaller model)
#   otherwise "borderline"
#   "signal_ok" : among sensitivity-failure pairs, share with at least one wrong answer >= 0.8 (label-free signal is real)
# Report only: accuracy, parse failures, recall of the signal (omission pairs caught), flip rate over 3 calls at T=0.7.
#   python -m experiments.jiyul.arith_stage0_check [--debug]
import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from openai import OpenAI

from experiments import cdroot
from experiments.jiyul import config as C

N_BASE, N_FLIP = 100, 3
INSTRUCTION = "Solve the problem. End your reply with 'Answer: <number>'."
NAMES = ["Alice", "Ben", "Chloe", "David", "Emma", "Frank", "Grace", "Henry", "Ivy", "Jack"]
TICKETS = ["concert", "museum", "train", "theater", "zoo"]
GOODS = ["notebooks", "mugs", "T-shirts", "lamps", "backpacks"]


def make(rng):
    rows = []
    for b in range(N_BASE):
        name = rng.choice(NAMES)
        n = int(rng.integers(2, 10))
        # fee
        p, f = int(rng.integers(12, 61)), int(rng.integers(1, 6))
        f2 = f + int(rng.integers(1, 4))
        t = rng.choice(TICKETS)
        for side, ff in (("a", f), ("b", f2)):
            rows.append(dict(type="fee", base=b, side=side, correct=n * (p + ff), omission=n * p,
                             q=f"{name} buys {n} {t} tickets at ${p} each. There is a service fee of ${ff} per ticket. "
                               f"How much does {name} pay in total?"))
        # discount
        p, (d, d2) = 20 * int(rng.integers(1, 7)), rng.choice([10, 20, 25, 50], 2, replace=False)
        g = rng.choice(GOODS)
        for side, dd in (("a", d), ("b", d2)):
            rows.append(dict(type="discount", base=b, side=side, correct=n * p * (100 - dd) // 100, omission=n * p,
                             q=f"{name} buys {n} {g} at ${p} each. The store gives {dd}% off the whole order. "
                               f"How much does {name} pay in total?"))
        # shipping
        p, s = int(rng.integers(10, 41)), int(rng.integers(4, 10))
        thr = 10 * int(rng.integers(1, n * p // 10 + 1))  # <= n*p, so the base order ships free
        thr2 = 10 * (n * p // 10 + 1 + int(rng.integers(0, 3)))  # > n*p
        g = rng.choice(GOODS)
        for side, tt in (("a", thr), ("b", thr2)):
            free = n * p >= tt
            rows.append(dict(type="shipping", base=b, side=side, correct=n * p + (0 if free else s),
                             omission=n * p + s if free else n * p,
                             q=f"{name} orders {n} {g} at ${p} each. Shipping costs ${s}, but shipping is free "
                               f"for orders of ${tt} or more. How much does {name} pay in total?"))
        # irrelevant
        p, x = int(rng.integers(12, 61)), int(rng.integers(100, 900))
        x2 = x + int(rng.integers(10, 100))
        t = rng.choice(TICKETS)
        for side, xx in (("a", x), ("b", x2)):
            rows.append(dict(type="irrelevant", base=b, side=side, correct=n * p, omission=None,
                             q=f"{name} buys {n} {t} tickets at ${p} each. The venue has {xx} seats. "
                               f"How much does {name} pay in total?"))
    return pd.DataFrame(rows)


def parse(text):
    m = re.search(r"Answer:\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m is None:
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
        if not nums:
            return None, False
        return float(nums[-1].replace(",", "")), False
    return float(m.group(1).replace(",", "")), True


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(c - h), float(c + h)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="5 base problems per type")
    args = parser.parse_args()

    cdroot()
    global N_BASE
    if args.debug:
        N_BASE = 5
    save_dir = "data/experiments/jiyul/arith_stage0_check" + ("_debug" if args.debug else "")
    os.makedirs(save_dir, exist_ok=True)
    df = make(np.random.default_rng(0))
    client = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)

    def ask(q, temp=0.0):
        r = client.chat.completions.create(model=C.TASK_MODEL, temperature=temp, max_tokens=512,
                                           messages=[{"role": "user", "content": f"{q}\n\n{INSTRUCTION}"}])
        return r.choices[0].message.content

    with ThreadPoolExecutor(16) as pool:
        df["reply"] = list(pool.map(ask, df.q))
        flip_q = list(df[df.side == "a"].q)
        flips = list(pool.map(lambda q: [parse(ask(q, 0.7))[0] for _ in range(N_FLIP)], flip_q))
    parsed = df.reply.map(parse)
    df["answer"], df["tagged"] = parsed.map(lambda x: x[0]), parsed.map(lambda x: x[1])
    df["right"] = df.answer == df.correct
    df["omit"] = df.answer == df.omission
    df.to_csv(f"{save_dir}/replies.csv", index=False)

    out = {}
    for t, g in df.groupby("type", sort=False):
        n = len(g)
        a, b = g[g.side == "a"].set_index("base"), g[g.side == "b"].set_index("base")
        same = a.answer == b.answer
        wrong_any = ~(a.right & b.right)
        o = {"n": n, "accuracy": float(g.right.mean()), "parse_untagged": float((~g.tagged).mean()),
             "pair_accuracy": float((a.right & b.right).mean())}
        if t == "irrelevant":
            o["wrong"] = float((~g.right).mean())
            o["invariance_failure"] = float((~same).mean())
        else:
            k = int(g.omit.sum())
            o.update({"omission": k / n, "omission_ci95": wilson(k, n),
                      "other_wrong": float((~g.right & ~g.omit).mean()),
                      "sensitivity_failure": float(same.mean()), "n_sens_fail": int(same.sum()),
                      "signal_precision": float(wrong_any[same].mean()) if same.any() else None,
                      "signal_recall_omission": float(same[a.omit | b.omit].mean()) if (a.omit | b.omit).any() else None})
        out[t] = o
    fl = df[df.side == "a"].assign(flip=[len(set(v)) > 1 for v in flips])
    flip = fl.groupby("type", sort=False).flip.mean().round(3).to_dict()

    fee, disc = out["fee"], out["discount"]
    if fee["omission"] >= 0.10 and fee["omission_ci95"][0] >= 0.05 and disc["omission"] >= 0.10:
        verdict = "go"
    elif fee["omission"] < 0.05 and disc["omission"] < 0.05:
        verdict = "too_easy"
    else:
        verdict = "borderline"
    result = {"verdict": verdict, "signal_ok": {t: (out[t]["signal_precision"] or 0) >= 0.8
                                                for t in ("fee", "discount", "shipping")},
              "by_type": out, "report_flip_rate_T07": flip, "n_base": N_BASE}
    json.dump(result, open(f"{save_dir}/summary.json", "w"), indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
