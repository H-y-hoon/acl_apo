# Label-free signal check, consensus score (spec 10.35; design: critic-apo-novelty/reports/합의 점수 검증 실험 설계안.md).
# No model calls, no loop. Each summary of info_gain_check is scored by its mean ROUGE-1 F1 against the other genuine
# summaries of the same dialogue (all cut to 32 Llama tokens), then judged by design 6.1 like 10.33 and 10.34.
#   python -m experiments.jiyul.consensus_check [--debug]
import argparse
import json
import os
import re

import numpy as np
import pandas as pd
from rouge_score.rouge_scorer import RougeScorer
from tokenizers import Tokenizer

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul.info_gain_check import GENUINE, speakers, spearman
from experiments.samsum.dataset import load_samsum

SUMMARIES = "data/experiments/jiyul/info_gain_check/summaries.csv"
BUDGET = 32  # design 5.2, same as the judged budget of 10.34
FAMILY = ["O1", "O2", "O3"]  # same OPRO run, counted as one vote in Q-D (design 6.1)
SCORE_KINDS = GENUINE + ["R", "C", "N", "X"]
METRICS = ["f1", "recall", "precision", "r2", "full", "noname"]  # f1 is judged, the rest are report only


def strip_names(text, names):
    for n in names:
        text = re.sub(rf"\b{re.escape(n)}\b", " ", text, flags=re.IGNORECASE)
    return text


def pair_table(dev, rows, budget=BUDGET):
    """ROUGE of every scored summary (prediction) against every other genuine summary (target) of the same dialogue."""
    tok = Tokenizer.from_file(C.TASK_TOKENIZER)
    sc = RougeScorer(["rouge1", "rouge2"], use_stemmer=True)
    sc1 = RougeScorer(["rouge1"], use_stemmer=True)
    by = {}
    for r in rows:
        names = speakers(dev[r["i"]].x)
        ids = tok.encode(r["summary"], add_special_tokens=False).ids
        cut = tok.decode(ids[:budget])
        by[(r["i"], r["kind"])] = {"full": r["summary"], "cut": cut, "noname": strip_names(cut, names), "n": len(ids)}
    pairs = []
    for i in sorted({r["i"] for r in rows}):
        for k in SCORE_KINDS:
            p = by[(i, k)]
            for g in GENUINE:
                if g == k:
                    continue
                t = by[(i, g)]
                s = sc.score(t["cut"], p["cut"])
                pairs.append({"i": i, "kind": k, "other": g, "f1": s["rouge1"].fmeasure, "recall": s["rouge1"].recall,
                              "precision": s["rouge1"].precision, "r2": s["rouge2"].fmeasure,
                              "full": sc1.score(t["full"], p["full"])["rouge1"].fmeasure,
                              "noname": sc1.score(t["noname"], p["noname"])["rouge1"].fmeasure})
    return pd.DataFrame(pairs), by


def consensus(pairs, pool, family=False):
    """Mean pair score against the pool; with family=True O1-O3 count as one vote and an O summary skips the other Os."""
    p = pairs[pairs.other.isin(pool)]
    if not family:
        return p.groupby(["i", "kind"])[METRICS].mean()
    p = p[~(p.kind.isin(FAMILY) & p.other.isin(FAMILY))].assign(vote=p.other.where(~p.other.isin(FAMILY), "O"))
    return p.groupby(["i", "kind", "vote"])[METRICS].mean().groupby(["i", "kind"]).mean()


def score_table(dev, rows, pairs, by, budget=BUDGET):
    rouge = RougeScorer(["rouge1"], use_stemmer=True)
    main, fam = consensus(pairs, GENUINE), consensus(pairs, GENUINE, family=True)
    med = {i: np.median([by[(i, g)]["n"] for g in GENUINE]) for i in {r["i"] for r in rows}}
    out = []
    for r in rows:
        i, k, b = r["i"], r["kind"], by[(r["i"], r["kind"])]
        o = {"kind": k, "i": i, "s_tokens": b["n"], "rouge1": rouge.score(dev[i].y, b["full"])["rouge1"].fmeasure,
             "rouge1_32": rouge.score(dev[i].y, b["cut"])["rouge1"].fmeasure,
             "L_minus": -b["n"], "L_plus": min(b["n"], budget), "L_mid": -abs(b["n"] - med[i]),
             "log_dev_mid": abs(np.log(max(b["n"], 1)) - np.log(med[i])), "family": fam.loc[(i, k), "f1"]}
        o.update({f"cons_{m}": main.loc[(i, k), m] for m in METRICS})
        out.append(o)
    return pd.DataFrame(out)


def per_dialogue(df, col, ref="rouge1"):
    g = df[df.kind.isin(GENUINE)]
    return g.groupby("i").apply(lambda d: spearman(d[ref], d[col]))


def residual_spearman(g, col="cons_f1"):
    """Row-level Spearman of col and ROUGE-1 after regressing out log length and |log length - log median| (Q-A 3)."""
    X = np.column_stack([np.ones(len(g)), np.log(g.s_tokens.clip(lower=1)), g.log_dev_mid])
    res = lambda y: y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return spearman(pd.Series(res(g[col].values)), pd.Series(res(g.rouge1.values)))


def stats(df):
    """Every quantity the pass criteria (design 6.1) read, from one (possibly resampled) score table."""
    m = df.groupby("kind").mean(numeric_only=True)
    g = m.loc[GENUINE]
    below = lambda k, f="cons_f1": m.loc[k, f] - min(m.loc["R", f], m.loc["P1", f])  # < 0: k is below R and P1
    pd_ = {c: per_dialogue(df, c).mean() for c in ("cons_f1", "family", "L_minus", "L_plus", "L_mid")}
    best_len = max(pd_["L_minus"], pd_["L_plus"], pd_["L_mid"])
    out = {
        "QA1_kind_spearman": spearman(g.rouge1, g.cons_f1),
        "QA2_per_dialogue": pd_["cons_f1"], "QA2_per_dialogue_L_minus": pd_["L_minus"],
        "QA2_per_dialogue_L_plus": pd_["L_plus"], "QA2_per_dialogue_L_mid": pd_["L_mid"],
        "QA2_margin_over_best_length": pd_["cons_f1"] - best_len,
        "QA3_residual_spearman": residual_spearman(df[df.kind.isin(GENUINE)]),
        "QA_prime_per_dialogue_vs_rouge1_32": per_dialogue(df, "cons_f1", "rouge1_32").mean(),
        "QB_R_minus_P0": m.loc["R", "cons_f1"] - m.loc["P0", "cons_f1"],
        "QB_P1_minus_P3": m.loc["P1", "cons_f1"] - m.loc["P3", "cons_f1"],
        "QC_C_below": below("C"), "QC_PS_below": below("PS"),
        "QD_kind_spearman_family": spearman(g.rouge1, g.family),
        "QD_margin_family": pd_["family"] - best_len,
        "names_N_below": below("N"), "names_kind_spearman_noname": spearman(g.rouge1, g.cons_noname),
        "sanity_X_minus_min_genuine": m.loc["X", "cons_f1"] - g.cons_f1.min(),
    }
    for f in ("cons_recall", "cons_precision", "cons_r2", "cons_full", "L_minus", "L_plus", "L_mid"):  # report only
        out[f"report_kind_spearman_{f}"] = spearman(g.rouge1, g[f])
    return out


def analyze(df, n_boot=1000, seed=0):
    point = stats(df)
    groups = {i: d for i, d in df.groupby("i")}
    ids = np.array(list(groups))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(ids, len(ids))
        boots.append(stats(pd.concat([groups[i].assign(i=k) for k, i in enumerate(pick)])))  # resampled copies count apart
    ci = {k: [float(np.nanpercentile([b[k] for b in boots], q)) for q in (2.5, 97.5)] for k in point}
    e = {k: {"point": float(v), "ci95": ci[k]} for k, v in point.items()}
    lo, hi = (lambda k: e[k]["ci95"][0]), (lambda k: e[k]["ci95"][1])
    checks = {  # design 6.1, fixed before running
        "QA1": e["QA1_kind_spearman"]["point"] >= 0.6,
        "QA2": lo("QA2_margin_over_best_length") > 0,
        "QA3": lo("QA3_residual_spearman") > 0,
        "QA_prime": lo("QA_prime_per_dialogue_vs_rouge1_32") > 0,
        "QB_R_ge_P0": lo("QB_R_minus_P0") >= 0,
        "QB_P1_gt_P3": lo("QB_P1_minus_P3") > 0,
        "QC": hi("QC_C_below") < 0 and hi("QC_PS_below") < 0,
        "QD": e["QD_kind_spearman_family"]["point"] >= 0.6
              and np.sign(e["QD_margin_family"]["point"]) == np.sign(e["QA2_margin_over_best_length"]["point"]),
        "names": hi("names_N_below") < 0 and e["names_kind_spearman_noname"]["point"] >= 0.6,
        "sanity_X": hi("sanity_X_minus_min_genuine") < 0,
    }
    return {"estimates": e, "checks": {k: bool(v) for k, v in checks.items()}}


def reports(df, pairs, n_pools=200, seed=0):
    """Design 6.2, not judged: random 4-of-7 pools, the four similar-length kinds, and the top kind per dialogue."""
    rng = np.random.default_rng(seed)
    rouge = df.set_index(["i", "kind"]).rouge1
    kind_rouge = df[df.kind.isin(GENUINE)].groupby("kind").rouge1.mean()
    pool_rho = []
    for _ in range(n_pools):
        c = consensus(pairs[pairs.kind.isin(GENUINE)], list(rng.choice(GENUINE, 4, replace=False))).f1
        pool_rho.append(spearman(kind_rouge, c.groupby("kind").mean().loc[kind_rouge.index]))
    four = df[df.kind.isin(["P1"] + FAMILY)].groupby("i").apply(lambda d: spearman(d.rouge1, d.cons_f1)).mean()
    g = df[df.kind.isin(GENUINE)]
    top = g.loc[g.groupby("i").cons_f1.idxmax(), "kind"].value_counts(normalize=True)
    return {"random_pool_QA1": {"mean": float(np.nanmean(pool_rho)),
                                "quantiles_5_50_95": [float(np.nanpercentile(pool_rho, q)) for q in (5, 50, 95)],
                                "share_ge_0.6": float(np.nanmean(np.array(pool_rho) >= 0.6))},
            "per_dialogue_P1_O1_O3": float(four), "top_kind_share": top.round(3).to_dict(),
            "rows_scored": int(len(rouge))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="first 3 dialogues")
    args = parser.parse_args()

    cdroot()
    data = load_samsum(split="validation")  # all 818, same order as info_gain_check
    dev = [type(e)(x=e.x.replace("\r\n", "\n"), y=e.y) for e in (data[:3] if args.debug else data)]
    save_dir = "data/experiments/jiyul/consensus_check" + ("_debug" if args.debug else "")
    os.makedirs(save_dir, exist_ok=True)
    rows = [r for r in pd.read_csv(SUMMARIES, keep_default_na=False).to_dict("records") if r["i"] < len(dev)]
    pairs, by = pair_table(dev, rows)
    pairs.to_csv(f"{save_dir}/pairs.csv", index=False)
    df = score_table(dev, rows, pairs, by)
    df.to_csv(f"{save_dir}/scores.csv", index=False)
    means = df.groupby("kind").mean(numeric_only=True).loc[SCORE_KINDS]
    means.to_csv(f"{save_dir}/kind_means.csv")
    result = {**analyze(df, n_boot=100 if args.debug else 1000), "reports": reports(df, pairs, 20 if args.debug else 200)}
    json.dump(result, open(f"{save_dir}/summary.json", "w"), indent=2)
    print(means[["s_tokens", "rouge1", "cons_f1", "family", "cons_noname", "cons_recall", "cons_precision"]].round(3).to_string())
    print(json.dumps(result["checks"], indent=2), json.dumps(result["reports"], indent=2))


if __name__ == "__main__":
    main()
