# Metamorphic plan, stage 0 retry with harder problems (spec 10.39). No loop, no Claude. 10.38 was too easy
# (single-condition problems, fee and discount never missed), so every problem now carries three conditions at once,
# two ticket kinds and two unrelated sentences:
#   tickets  : A adult tickets at $P1, C child tickets at $P2           -> subtotal S = A*P1 + C*P2
#   fee      : service fee $F per ticket (not discounted)              -> + (A+C)*F
#   discount : coupon D% off the ticket prices only                    -> S*(1-D)
#   booking  : booking fee $B, waived if S (before discount) >= $T     -> + B if S < T
# correct = S*(1-D) + (A+C)*F + (B if S < T else 0). Omission answer for a condition = the answer with that condition
# dropped (fee: no fee; discount: no discount; booking: rule flipped, i.e. waived <-> charged).
# 100 base problems (half above T, half below), each with three partners that change one value:
#   fee partner: F changed; discount partner: D changed; booking partner: T moved to the other side of S.
# Sensitivity failure of a partner kind: base and partner answers equal although the correct answers differ.
# Same instruction, parser and settings as 10.38 (temperature 0, 512 tokens).
# Pass criteria, fixed before running (omission rates over all 400 answers):
#   "go"       : fee omission >= 10% with Wilson 95% lower bound >= 5%, and discount omission >= 10%
#   "too_easy" : fee and discount omission both < 5%
#   otherwise "borderline"
#   "signal_ok": per partner kind, share of sensitivity-failure pairs with at least one wrong answer >= 0.8
# Report only: accuracy, booking omission, other wrong answers (e.g. discount applied to the fees), signal recall,
# flip rate over 3 calls at T=0.7 on the base problems.
#   python -m experiments.jiyul.arith_stage0_hard [--debug]
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from openai import OpenAI

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul.arith_stage0_check import INSTRUCTION, NAMES, N_FLIP, parse, wilson

PLACES = ["zoo", "water park", "science museum", "aquarium", "theme park"]
KINDS = ["fee", "discount", "booking"]


def answers(a, c, p1, p2, f, d, b, t):
    s = a * p1 + c * p2
    disc, fee, book = s * (100 - d) // 100, (a + c) * f, (b if s < t else 0)
    return {"correct": disc + fee + book, "omit_fee": disc + book, "omit_discount": s + fee + book,
            "omit_booking": disc + fee + (b - book)}


def text(name, place, a, c, p1, p2, f, d, b, t, year, rides):
    return (f"{name} is taking the family to the {place}. {name} buys {a} adult tickets at ${p1} each and {c} child "
            f"tickets at ${p2} each. The {place} opened in {year} and has {rides} attractions. Every ticket also "
            f"carries a service fee of ${f}. {name} has a coupon for {d}% off the ticket prices; the coupon does not "
            f"apply to service fees. There is a booking fee of ${b}, but it is waived when the ticket prices add up "
            f"to ${t} or more before the coupon. Parking is ${int(rides) % 7 + 5} but {name} takes the bus. "
            f"How much does {name} pay in total?")


def make(rng, n_base):
    rows = []
    for base in range(n_base):
        name, place = rng.choice(NAMES), rng.choice(PLACES)
        a, c = int(rng.integers(1, 5)), int(rng.integers(1, 5))
        p1, p2 = 20 * int(rng.integers(2, 5)), 20 * int(rng.integers(1, 3))
        f, b = int(rng.integers(2, 7)), int(rng.integers(5, 16))
        d, d2 = (int(x) for x in rng.choice([10, 20, 25, 50], 2, replace=False))
        f2 = f + int(rng.integers(1, 4))
        s = a * p1 + c * p2
        lo, hi = 10 * int(rng.integers(max(1, s // 10 - 10), s // 10 + 1)), 10 * (s // 10 + 1 + int(rng.integers(0, 5)))
        t, t2 = (lo, hi) if base % 2 == 0 else (hi, lo)  # half the bases above T (booking waived), half below
        year, rides = int(rng.integers(1950, 2020)), int(rng.integers(10, 60))
        for side, vals in (("base", (f, d, t)), ("fee", (f2, d, t)), ("discount", (f, d2, t)), ("booking", (f, d, t2))):
            ff, dd, tt = vals
            rows.append({"base": base, "side": side, "q": text(name, place, a, c, p1, p2, ff, dd, b, tt, year, rides),
                         **answers(a, c, p1, p2, ff, dd, b, tt),
                         "a": a, "c": c, "p1": p1, "p2": p2, "f": ff, "d": dd, "b": b, "t": tt})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="5 base problems")
    args = parser.parse_args()

    cdroot()
    n_base = 5 if args.debug else 100
    save_dir = "data/experiments/jiyul/arith_stage0_hard" + ("_debug" if args.debug else "")
    os.makedirs(save_dir, exist_ok=True)
    df = make(np.random.default_rng(0), n_base)
    client = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)

    def ask(q, temp=0.0):
        r = client.chat.completions.create(model=C.TASK_MODEL, temperature=temp, max_tokens=512,
                                           messages=[{"role": "user", "content": f"{q}\n\n{INSTRUCTION}"}])
        return r.choices[0].message.content

    with ThreadPoolExecutor(16) as pool:
        df["reply"] = list(pool.map(ask, df.q))
        flips = list(pool.map(lambda q: [parse(ask(q, 0.7))[0] for _ in range(N_FLIP)], df[df.side == "base"].q))
    parsed = df.reply.map(parse)
    df["answer"], df["tagged"] = parsed.map(lambda x: x[0]), parsed.map(lambda x: x[1])
    df["right"] = df.answer == df.correct
    for k in KINDS:
        df[f"is_omit_{k}"] = df.answer == df[f"omit_{k}"]
    df["other_wrong"] = ~df.right & ~df[[f"is_omit_{k}" for k in KINDS]].any(axis=1)
    df.to_csv(f"{save_dir}/replies.csv", index=False)

    n = len(df)
    omission = {k: {"rate": float(df[f"is_omit_{k}"].mean()), "ci95": wilson(int(df[f"is_omit_{k}"].sum()), n)}
                for k in KINDS}
    base = df[df.side == "base"].set_index("base")
    signal = {}
    for k in KINDS:
        p = df[df.side == k].set_index("base")
        same = base.answer == p.answer
        wrong_any = ~(base.right & p.right)
        omit_k = base[f"is_omit_{k}"] | p[f"is_omit_{k}"]
        signal[k] = {"sensitivity_failure": float(same.mean()), "n": int(same.sum()),
                     "precision": float(wrong_any[same].mean()) if same.any() else None,
                     "recall_omission_k": float(same[omit_k].mean()) if omit_k.any() else None,
                     "recall_any_wrong": float(same[wrong_any].mean()) if wrong_any.any() else None}
    fee, disc = omission["fee"], omission["discount"]
    if fee["rate"] >= 0.10 and fee["ci95"][0] >= 0.05 and disc["rate"] >= 0.10:
        verdict = "go"
    elif fee["rate"] < 0.05 and disc["rate"] < 0.05:
        verdict = "too_easy"
    else:
        verdict = "borderline"
    result = {"verdict": verdict, "signal_ok": {k: (signal[k]["precision"] or 0) >= 0.8 for k in KINDS},
              "omission": omission, "signal": signal,
              "report": {"accuracy": float(df.right.mean()), "accuracy_by_side": df.groupby("side").right.mean().round(3).to_dict(),
                         "other_wrong": float(df.other_wrong.mean()), "untagged": float((~df.tagged).mean()),
                         "unparsed": float(df.answer.isna().mean()),
                         "flip_rate_T07": float(np.mean([len(set(v)) > 1 for v in flips]))},
              "n_base": n_base}
    json.dump(result, open(f"{save_dir}/summary.json", "w"), indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
