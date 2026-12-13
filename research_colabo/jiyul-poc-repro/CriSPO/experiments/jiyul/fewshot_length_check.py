# Few-label length check (spec 10.36). No model calls, no loop.
# Idea: length is the one thing label-free scores cannot set, so take it from a handful of reference summaries
# (5 SAMSum train references, mean Llama-token length = L*). Every output is cut to L*, and within that length the
# content is judged label-free by the consensus score of 10.35.
# Target: ROUGE-1 of the cut output (in a loop the output would be cut the same way).
# Pass criteria, fixed before running: the same table as 10.35 (consensus design 6.1, `consensus_check.analyze`),
# with ROUGE-1 of the cut text as the reference and the length baselines L-, L+, Lmid recomputed on the cut lengths.
# Report only: selection check (ROUGE of the kind / per-dialogue summary the score would pick) and L* over 10 draws.
#   python -m experiments.jiyul.fewshot_length_check [--debug]
import argparse
import json
import os

import numpy as np
import pandas as pd
from tokenizers import Tokenizer

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul.consensus_check import SCORE_KINDS, SUMMARIES, analyze, pair_table, score_table
from experiments.jiyul.info_gain_check import GENUINE
from experiments.samsum.dataset import load_samsum

N_REF = 5


def length_from_refs(train, tok, seed):
    pick = np.random.default_rng(seed).choice(len(train), N_REF, replace=False)
    return int(round(np.mean([len(tok.encode(train[j].y, add_special_tokens=False).ids) for j in pick])))


def selection(df):
    """ROUGE (cut) of what each score would pick among the genuine kinds, kind level and per dialogue."""
    g = df[df.kind.isin(GENUINE)]
    m = g.groupby("kind").mean(numeric_only=True)
    pick = lambda d, col: d.loc[d.groupby("i")[col].idxmax(), "rouge1"].mean()
    return {"kind_top_by_consensus": m.cons_f1.idxmax(), "its_rouge1": float(m.rouge1[m.cons_f1.idxmax()]),
            "best_kind": m.rouge1.idxmax(), "best_rouge1": float(m.rouge1.max()), "mean_kind_rouge1": float(m.rouge1.mean()),
            "per_dialogue_pick_consensus": float(pick(g, "cons_f1")), "per_dialogue_pick_L_mid": float(pick(g, "L_mid")),
            "per_dialogue_oracle": float(g.groupby("i").rouge1.max().mean()), "per_dialogue_random": float(g.rouge1.mean())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="first 3 dialogues")
    args = parser.parse_args()

    cdroot()
    tok = Tokenizer.from_file(C.TASK_TOKENIZER)
    train = load_samsum(split="train")
    budget = length_from_refs(train, tok, seed=0)
    draws = [length_from_refs(train, tok, s) for s in range(10)]
    data = load_samsum(split="validation")
    dev = [type(e)(x=e.x.replace("\r\n", "\n"), y=e.y) for e in (data[:3] if args.debug else data)]
    save_dir = "data/experiments/jiyul/fewshot_length_check" + ("_debug" if args.debug else "")
    os.makedirs(save_dir, exist_ok=True)
    rows = [r for r in pd.read_csv(SUMMARIES, keep_default_na=False).to_dict("records") if r["i"] < len(dev)]
    pairs, by = pair_table(dev, rows, budget)
    df = score_table(dev, rows, pairs, by, budget)

    # reference = ROUGE-1 of the cut text; lengths = cut lengths
    df["rouge1_full"], df["rouge1"] = df.rouge1, df.rouge1_32
    df["s_tokens_full"] = df.s_tokens
    df["s_tokens"] = df.s_tokens.clip(upper=budget)
    med = df[df.kind.isin(GENUINE)].groupby("i").s_tokens.median()
    df["L_minus"], df["L_plus"] = -df.s_tokens, df.s_tokens
    df["L_mid"] = -(df.s_tokens - df.i.map(med)).abs()
    df["log_dev_mid"] = (np.log(df.s_tokens.clip(lower=1)) - np.log(df.i.map(med))).abs()

    df.to_csv(f"{save_dir}/scores.csv", index=False)
    means = df.groupby("kind").mean(numeric_only=True).loc[SCORE_KINDS]
    means.to_csv(f"{save_dir}/kind_means.csv")
    result = {"budget_L_star": budget, "budget_over_10_draws": draws,
              **analyze(df, n_boot=100 if args.debug else 1000), "selection": selection(df)}
    json.dump(result, open(f"{save_dir}/summary.json", "w"), indent=2)
    print("L* =", budget, "draws", draws)
    print(means[["s_tokens_full", "s_tokens", "rouge1_full", "rouge1", "cons_f1", "family"]].round(3).to_string())
    print(json.dumps(result["checks"], indent=2), json.dumps(result["selection"], indent=2))


if __name__ == "__main__":
    main()
