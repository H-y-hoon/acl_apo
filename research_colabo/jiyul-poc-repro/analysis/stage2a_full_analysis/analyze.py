"""Compare frozen 2-A importance scores without loading any reference texts."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from stage21_compare.analyze import LABELS, evaluate

LOGS = HERE.parents[1] / "logs"
QWEN = LOGS / "stage2a_full_qwen"
CLAUDE = LOGS / "stage2a_full_labels"
ARMS = "ABC"
PAIRS = [(1, 0), (2, 0), (1, 2)]


def read(path):
    return json.loads(path.read_bytes())


def inputs():
    seal = read(QWEN / "qwen_seal.json")
    for key in ("scores", "facts", "sample"):
        assert sha256((QWEN / (key + ".json")).read_bytes()).hexdigest() == seal[key + "_sha256"]
    samples = read(QWEN / "sample.json")["samples"]
    ids = [s["id"] for s in samples]
    assert len(set(ids)) == 300 and ids == read(LOGS / "stage1_echo/validation_ids.json")
    old = {s["id"] for s in read(LOGS / "stage2a_event/sample.json")["samples"]}
    assert len(old) == 20 and old <= set(ids)
    scores = read(QWEN / "scores.json")
    labels = read(CLAUDE / "labels.json")
    facts = read(QWEN / "facts.json")
    assert set(scores) == set(facts) == set(labels) == {f"{i:03}" for i in range(1, 301)}
    rows = []
    for i, sample in enumerate(samples, 1):
        key = f"{i:03}"
        assert sample["number"] == i
        fids = [f["id"] for f in facts[key]]
        assert fids and len(fids) == len(set(fids)) and set(fids) == set(labels[key])
        assert set(labels[key].values()) <= LABELS and set(scores[key]) == set(ARMS)
        for arm in ARMS:
            arm_scores = scores[key][arm]
            assert set(arm_scores) == set(fids)
            assert all(type(s) is int and 0 <= s <= 3 for s in arm_scores.values())
        rows.append((key, ids[i-1] in old, scores[key], labels[key]))
    return rows


def top_k(scores, labels, partial):
    groups = [[0, 0] for _ in range(4)]
    for fid, value in scores.items():
        label = partial if labels[fid] == "Partial" else labels[fid]
        if label in ("Included", "Absent"):
            groups[value][label == "Included"] += 1
    k = sum(n_pos for _, n_pos in groups)
    left, hits = k, 0.0
    for neg, pos in reversed(groups):
        if neg + pos:
            take = min(left, neg + pos)
            hits += take * pos / (neg + pos)
            left -= take
    return hits / k


def contrasts(means, draws):
    result = {}
    for i, j in PAIRS:
        delta = draws[:, i] - draws[:, j]
        result[ARMS[i] + "-" + ARMS[j]] = {
            "delta": float(means[i] - means[j]),
            "ci": np.quantile(delta, [.025, .975]).tolist(),
        }
    return result


def aggregate(rows, partial, rng):
    counts, ranks, top, selected = [], [], [], []
    for key, old, arms, labels in rows:
        metrics = [evaluate(arms[a], labels, partial) for a in ARMS]
        counts.append([c for _, c in metrics])
        selected.append([sum(s >= 2 for s in arms[a].values()) for a in ARMS])
        if metrics[0][0] is not None:
            ranks.append([r for r, _ in metrics])
            top.append([top_k(arms[a], labels, partial) for a in ARMS])
    out = {"n": len(rows), "rankable": len(ranks)}
    if ranks:
        picks = rng.integers(len(ranks), size=(10000, len(ranks)))
        for metric, values in (("rank", ranks), ("top_k", top)):
            x = np.array(values)
            means = x.mean(axis=0)
            out[metric] = dict(zip(ARMS, means.tolist()))
            out[metric + "_differences"] = contrasts(means, x[picks].mean(axis=1))
            for i, j in PAIRS:
                d = x[:, i] - x[:, j]
                out[metric + "_differences"][ARMS[i] + "-" + ARMS[j]].update(
                    wins=int(sum(d > 1e-12)), ties=int(sum(abs(d) <= 1e-12)), losses=int(sum(d < -1e-12)))
    counts = np.array(counts)
    # Use the same sampled dialogue multiplicities for all arms, preserving the pairing.
    weights = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), size=10000)
    boot = (weights @ counts.reshape(len(rows), -1)).reshape(-1, 3, 4)
    sums = counts.sum(axis=0)
    out["confusion_tp_fp_fn_tn"] = dict(zip(ARMS, sums.tolist()))
    out["selected_all"] = dict(zip(ARMS, np.sum(selected, axis=0).tolist()))
    for name, coeff in (("precision", [1, 1, 0, 0]), ("recall", [1, 0, 1, 0]), ("f1", [2, 1, 1, 0])):
        means = coeff[0] * sums[:, 0] / (sums @ coeff)
        den = boot @ coeff
        draws = (coeff[0] * boot[:, :, 0] / np.where(den > 0, den, np.nan))
        out[name] = dict(zip(ARMS, means.tolist()))
        out[name + "_differences"] = contrasts(means, draws[np.isfinite(draws).all(axis=1)])
    return out


def main():
    rows = inputs()
    rng = np.random.default_rng(35)
    audit = read(QWEN / "decomposition_audit.json")
    assert set(audit) == {row[0] for row in rows}
    clean = [r for r in rows if not audit[r[0]]["issues"]]
    quotes = read(CLAUDE / "audit.json")
    reused = read(CLAUDE / "reused.json")
    flagged_quotes = {k for k, v in {**quotes, **reused}.items() if v["quote_issues"]}
    result = {}
    for name, sample in (("all", rows), ("outside_pilot", [r for r in rows if not r[1]]),
                         ("pilot", [r for r in rows if r[1]]), ("unflagged", clean),
                         ("clean_and_exact_quotes", [r for r in clean if r[0] not in flagged_quotes])):
        result[name] = {"labels": dict(Counter(v for _, _, _, labels in sample for v in labels.values()))}
        for partial in (None, "Included", "Absent"):
            result[name][partial or "strict"] = aggregate(sample, partial, rng)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
