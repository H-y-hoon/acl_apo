# Few-label use comparison (spec 10.37). No model calls, no loop, reuses the summaries of info_gain_check.
# Question: with only 5 reference summaries, where are they best spent when choosing one of the 7 genuine prompts?
#   (a) rouge : mean ROUGE-1 of each prompt's output against the 5 references (plain few-label APO)
#   (b) len   : references set the length only (L* = their mean Llama-token length), content by consensus at L* (10.36)
#   (c) mix   : mean of the rank under (a) and the rank under (b); ties go to (a)
#   (d) none  : no references, fixed length 32, content by consensus (10.35)
# One draw = 5 validation dialogues S as the labelled set; the chosen prompt is scored by full-text ROUGE-1 on the other
# 813 dialogues. Consensus is label-free, so it is averaged over all dialogues. 200 draws.
# Pass criteria, fixed before running (bootstrap of the mean over draws, 1000 resamples):
#   "b beats a"   : lower 95% CI of mean(b - a) > 0
#   "d matches b" : 95% CI of mean(b - d) contains 0
# Report only: share of draws picking the best prompt, worst draw, per-dialogue consensus pick, ROUGE with the cut text.
#   python -m experiments.jiyul.fewlabel_use_check [--debug]
import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd
from rouge_score.rouge_scorer import RougeScorer
from tokenizers import Tokenizer

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul.consensus_check import SUMMARIES
from experiments.jiyul.info_gain_check import GENUINE
from experiments.samsum.dataset import load_samsum

N_REF, N_DRAWS, FIXED = 5, 200, 32
METHODS = ["a_rouge", "b_len", "c_mix", "d_none"]


def consensus_at(ids, budget, tok, sc):
    """Per (dialogue, kind) mean ROUGE-1 F1 against the other genuine kinds, all cut to `budget` tokens."""
    out = {}
    for i, d in ids.items():
        cut = {k: tok.decode(v[:budget]) for k, v in d.items()}
        f = {}
        for a, b in itertools.combinations(GENUINE, 2):
            f[(a, b)] = f[(b, a)] = sc.score(cut[a], cut[b])["rouge1"].fmeasure
        out[i] = {k: np.mean([f[(k, g)] for g in GENUINE if g != k]) for k in GENUINE}
    return pd.DataFrame(out).T[GENUINE]  # rows: dialogue, cols: kind


def boot_ci(x, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="first 30 dialogues, 10 draws")
    args = parser.parse_args()

    cdroot()
    tok = Tokenizer.from_file(C.TASK_TOKENIZER)
    sc = RougeScorer(["rouge1"], use_stemmer=True)
    data = load_samsum(split="validation")
    n = 30 if args.debug else len(data)
    dev = [type(e)(x=e.x.replace("\r\n", "\n"), y=e.y) for e in data[:n]]
    n_draws = 10 if args.debug else N_DRAWS
    save_dir = "data/experiments/jiyul/fewlabel_use_check" + ("_debug" if args.debug else "")
    os.makedirs(save_dir, exist_ok=True)

    rows = pd.read_csv(SUMMARIES, keep_default_na=False)
    rows = rows[rows.kind.isin(GENUINE) & (rows.i < n)]
    text = {(r.i, r.kind): r.summary for r in rows.itertuples()}
    ids = {i: {k: tok.encode(text[(i, k)], add_special_tokens=False).ids for k in GENUINE} for i in range(n)}
    rouge = pd.DataFrame({i: {k: sc.score(dev[i].y, text[(i, k)])["rouge1"].fmeasure for k in GENUINE}
                          for i in range(n)}).T[GENUINE]  # full-text ROUGE-1, rows dialogue
    ref_len = np.array([len(tok.encode(e.y, add_special_tokens=False).ids) for e in dev])

    rng = np.random.default_rng(0)
    draws = [rng.choice(n, N_REF, replace=False) for _ in range(n_draws)]
    budgets = [int(round(ref_len[s].mean())) for s in draws]
    cons = {b: consensus_at(ids, b, tok, sc) for b in sorted(set(budgets) | {FIXED})}
    kind_cons = {b: c.mean() for b, c in cons.items()}

    recs = []
    for s, b in zip(draws, budgets):
        rest = np.setdiff1d(np.arange(n), s)
        on_rest = rouge.iloc[rest].mean()
        a_score, b_score = rouge.iloc[s].mean(), kind_cons[b]
        mix = (a_score.rank(ascending=False) + b_score.rank(ascending=False)) / 2
        mix = mix[mix == mix.min()]
        pick = {"a_rouge": a_score.idxmax(), "b_len": b_score.idxmax(),
                "c_mix": a_score[mix.index].idxmax(), "d_none": kind_cons[FIXED].idxmax()}
        rec = {"L_star": b, **{f"pick_{m}": k for m, k in pick.items()},
               **{m: float(on_rest[k]) for m, k in pick.items()},
               "best": float(on_rest.max()), "best_kind": on_rest.idxmax(), "random": float(on_rest.mean())}
        for m, bud in (("b_len", b), ("d_none", FIXED)):  # report only: per-dialogue consensus pick
            c = cons[bud].iloc[rest]
            rec[f"perdlg_{m}"] = float(np.mean([rouge.iloc[r][c.iloc[j].idxmax()] for j, r in enumerate(rest)]))
        recs.append(rec)
    df = pd.DataFrame(recs)
    df.to_csv(f"{save_dir}/draws.csv", index=False)

    diff = lambda x, y: (df[x] - df[y]).values
    est = {f"{x}_minus_{y}": {"mean": float(diff(x, y).mean()), "ci95": boot_ci(diff(x, y))}
           for x, y in [("b_len", "a_rouge"), ("b_len", "d_none"), ("c_mix", "a_rouge"), ("c_mix", "b_len")]}
    checks = {"b_beats_a": est["b_len_minus_a_rouge"]["ci95"][0] > 0,
              "d_matches_b": est["b_len_minus_d_none"]["ci95"][0] <= 0 <= est["b_len_minus_d_none"]["ci95"][1]}
    result = {
        "n_dialogues": n, "n_draws": n_draws, "estimates": est, "checks": checks,
        "report": {
            "mean_rouge1_on_rest": {m: float(df[m].mean()) for m in METHODS + ["best", "random"]},
            "worst_draw": {m: float(df[m].min()) for m in METHODS},
            "share_picking_best": {m: float((df[f"pick_{m}"] == df.best_kind).mean()) for m in METHODS},
            "pick_counts": {m: df[f"pick_{m}"].value_counts().to_dict() for m in METHODS},
            "per_dialogue_pick": {m: float(df[f"perdlg_{m}"].mean()) for m in ("b_len", "d_none")},
            "L_star_quantiles_5_50_95": [float(np.percentile(budgets, q)) for q in (5, 50, 95)],
            "kind_rouge1_all": rouge.mean().round(4).to_dict(),
            "kind_consensus_fixed32": kind_cons[FIXED].round(4).to_dict(),
        }}
    json.dump(result, open(f"{save_dir}/summary.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
