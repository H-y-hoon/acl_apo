# H6 (hypothesis ledger): is the relation score a quality signal once length is controlled?
# Reuses the guard and relation-v2 loop outputs (spec 10.47, 10.48): every candidate prompt already has train
# summaries and relation scores on train 100. Here we add train ROUGE-1 per candidate and compute the
# Spearman correlation between relation score and ROUGE-1, raw and partialled on mean summary length.
# No new generation. Design card: jiyul-poc-repro/design_cards/H6.md
import json
import os
import random
import statistics

from rouge_score.rouge_scorer import RougeScorer

from experiments import cdroot
from experiments.jiyul import metamorphic_pilot as M
from experiments.jiyul.run import load_samsum_train_dev_test

LOOP = "data/experiments/jiyul/metamorphic_loop"
OUT = "data/experiments/jiyul/hyp/H6_relation_vs_rouge"
# (run dir, signal name in info, sign so that higher = better)
SIGNALS = {"guard": [("b1_fail", -1), ("a1_change", -1), ("judge", 1)], "relation_b1v2_len": [("b1v2", 1)]}


def ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def pearson(a, b):
    ma, mb = statistics.mean(a), statistics.mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return num / den if den else 0.0


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def partial_spearman(a, b, z):
    """Spearman of a and b with z partialled out (first-order partial correlation on ranks)."""
    rab, raz, rbz = spearman(a, b), spearman(a, z), spearman(b, z)
    den = ((1 - raz ** 2) * (1 - rbz ** 2)) ** 0.5
    return (rab - raz * rbz) / den if den else 0.0


def boot_ci(fn, n, reps=2000):
    rng = random.Random(42)
    vals = sorted(fn([rng.randrange(n) for _ in range(n)]) for _ in range(reps))
    return vals[int(0.025 * reps)], vals[int(0.975 * reps)]


def main():
    cdroot()
    os.makedirs(OUT, exist_ok=True)
    train, _, _ = load_samsum_train_dev_test(42)
    refs = [e.y for e in train[:100]]
    scorer = RougeScorer(["rouge1"], use_stemmer=True)
    result = {}
    for run, sigs in SIGNALS.items():
        cache = {}
        for line in open(f"{LOOP}/{run}/generations.jsonl"):
            r = json.loads(line)
            cache[r["key"]] = r["text"]
        hist = json.load(open(f"{LOOP}/{run}/history.json"))
        cands, j_in_step = [], {}
        for h in hist:
            j = j_in_step.get(h["step"], 0)
            j_in_step[h["step"]] = j + 1
            pid = f"s{h['step']}c{j}" if h["step"] else "s0c0"
            summ = [M.extract(cache[f"{pid}|orig|{i}"]) for i in range(100)]
            rouge = statistics.mean(scorer.score(refs[i], s)["rouge1"].fmeasure for i, s in enumerate(summ))
            cands.append({"pid": pid, "rouge1": rouge, "words": h["info"]["words"],
                          **{k: h["info"][k] for k, _ in sigs}})
        rows = {}
        R, W = [c["rouge1"] for c in cands], [c["words"] for c in cands]
        rows["words_vs_rouge"] = spearman(W, R)
        for k, sign in sigs:
            S = [sign * c[k] for c in cands]
            pick = lambda idx, S=S: partial_spearman([S[i] for i in idx], [R[i] for i in idx], [W[i] for i in idx])
            rows[k] = {"spearman": spearman(S, R), "partial_on_words": partial_spearman(S, R, W),
                       "partial_ci95": boot_ci(pick, len(cands)), "vs_words": spearman(S, W)}
        result[run] = {"n_candidates": len(cands), "corr": rows, "candidates": cands}
        print(run, len(cands), json.dumps(rows, indent=1))
    json.dump(result, open(f"{OUT}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
