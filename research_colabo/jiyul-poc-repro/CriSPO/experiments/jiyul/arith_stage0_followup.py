# Metamorphic plan, stage 0 follow-up (spec 10.40). No loop, no Claude. Two checks on the 10.39 problems.
#
# Part A, change-size rule (offline, reuses the 10.39 replies). 10.39's signal only asked "did the answer change?",
# so the fee and discount partners caught almost nothing. Here a pair also fails when the answer moved by the wrong
# amount or in the wrong direction:
#   direction rule: fee up -> total up; discount up -> total down; threshold raised -> total not lower (and vice versa)
#   exact rule    : change must equal the change the problem's own numbers imply
#                   fee: (A+C)*dF (needs only the ticket count); discount: S*dD/100 (needs the subtotal S);
#                   booking: +-B or 0 (needs the threshold judgment itself)
# Part B, hint instruction (new 8B run, same 400 problems, temperature 0). Do the misapplications drop when the
# instruction asks to state what each condition applies to and what each threshold is compared with? If not, the
# failure signal has nothing for a prompt optimizer to fix.
# Criteria, fixed before running:
#   A, per partner kind and rule: "ok" if precision >= 0.8 and recall over pairs with a wrong answer >= 0.5
#   B: booking misjudgment rate (answer == booking-rule-flipped answer) over 400 answers, baseline 10.39 = 0.21
#      "fixable"     : rate <= 0.105 and Wilson upper bound < baseline Wilson lower bound
#      "not_fixable" : rate >= baseline Wilson lower bound
#      otherwise "partial"
#   Report only: accuracy, discount-on-fee rate, other wrong, untagged, Part A rules on the hint replies.
#   python -m experiments.jiyul.arith_stage0_followup [--debug]
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from openai import OpenAI

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul.arith_stage0_check import parse, wilson
from experiments.jiyul.arith_stage0_hard import KINDS, make

HINT = ("Solve the problem step by step. Before calculating, list each condition and state exactly which amounts it "
        "applies to and, for any threshold, which amount it is compared with. Ignore information that does not affect "
        "the price. End your reply with 'Answer: <number>'.")
TOL = 0.01


def label(df):
    s = df.a * df.p1 + df.c * df.p2
    df["disc_on_fee"] = (s + (df.a + df.c) * df.f) * (100 - df.d) / 100 + np.where(s < df.t, df.b, 0)
    df["right"] = (df.answer - df.correct).abs() < TOL
    df["is_booking_flip"] = (df.answer - df.omit_booking).abs() < TOL
    df["is_disc_on_fee"] = (df.answer - df.disc_on_fee).abs() < TOL
    return df


def rules(df):
    base = df[df.side == "base"].set_index("base")
    out = {}
    for k in KINDS:
        p = df[df.side == k].set_index("base")
        got = p.answer - base.answer
        exp = p.correct - base.correct
        if k == "fee":
            sign = np.sign(p.f - base.f)
        elif k == "discount":
            sign = -np.sign(p.d - base.d)
        else:
            sign = np.sign(p.t - base.t)  # raising the threshold can only add the booking fee
        direction_bad = (np.sign(got) != sign) if k != "booking" else (np.sign(got) == -sign)
        flags = {"unchanged": got.abs() < TOL, "direction": direction_bad | (got.abs() < TOL) & (exp.abs() >= TOL),
                 "exact": (got - exp).abs() >= TOL}
        wrong = ~(base.right & p.right)
        out[k] = {}
        for name, flag in flags.items():
            prec = float(wrong[flag].mean()) if flag.any() else None
            rec = float(flag[wrong].mean()) if wrong.any() else None
            out[k][name] = {"n_flag": int(flag.sum()), "n_wrong_pairs": int(wrong.sum()), "precision": prec,
                            "recall": rec, "ok": prec is not None and rec is not None and prec >= 0.8 and rec >= 0.5}
    return out


def rates(df):
    n = len(df)
    return {"accuracy": float(df.right.mean()), "booking_flip": float(df.is_booking_flip.mean()),
            "booking_flip_ci95": wilson(int(df.is_booking_flip.sum()), n),
            "disc_on_fee": float(df.is_disc_on_fee.mean()),
            "other_wrong": float((~df.right & ~df.is_booking_flip & ~df.is_disc_on_fee).mean()),
            "untagged": float((~df.tagged).mean()), "unparsed": float(df.answer.isna().mean())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="5 base problems")
    args = parser.parse_args()

    cdroot()
    n_base = 5 if args.debug else 100
    save_dir = "data/experiments/jiyul/arith_stage0_followup" + ("_debug" if args.debug else "")
    os.makedirs(save_dir, exist_ok=True)

    old = pd.read_csv("data/experiments/jiyul/arith_stage0_hard/replies.csv")
    df = make(np.random.default_rng(0), n_base)
    assert (df.q.values == old.q.values[:len(df)]).all(), "problems differ from 10.39"
    base_df = df.copy()
    base_df["answer"], base_df["tagged"] = old.answer.values[:len(df)], old.tagged.values[:len(df)]
    base_df = label(base_df)

    client = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)

    def ask(q):
        r = client.chat.completions.create(model=C.TASK_MODEL, temperature=0.0, max_tokens=768,
                                           messages=[{"role": "user", "content": f"{q}\n\n{HINT}"}])
        return r.choices[0].message.content

    with ThreadPoolExecutor(16) as pool:
        df["reply"] = list(pool.map(ask, df.q))
    parsed = df.reply.map(parse)
    df["answer"], df["tagged"] = parsed.map(lambda x: x[0]), parsed.map(lambda x: x[1])
    df = label(df)
    df.to_csv(f"{save_dir}/hint_replies.csv", index=False)

    base_r, hint_r = rates(base_df), rates(df)
    lo_base = base_r["booking_flip_ci95"][0]
    if hint_r["booking_flip"] <= 0.105 and hint_r["booking_flip_ci95"][1] < lo_base:
        verdict = "fixable"
    elif hint_r["booking_flip"] >= lo_base:
        verdict = "not_fixable"
    else:
        verdict = "partial"
    result = {"A_change_rules_baseline": rules(base_df), "B_verdict": verdict,
              "B_rates": {"baseline": base_r, "hint": hint_r}, "report_A_rules_on_hint": rules(df),
              "n_base": n_base}
    json.dump(result, open(f"{save_dir}/summary.json", "w"), indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
