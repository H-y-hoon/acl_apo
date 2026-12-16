"""Score frozen 2-B-1 decisions against the prior reference annotations."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
LOGS = HERE.parents[1] / "logs"
KNOWN = {"Included", "Absent"}
DECISIONS = {"keep", "swap"}


def read(path):
    return json.loads(path.read_bytes())


def matched_rows(digest):
    path = LOGS / "stage2b1_judge/predictions.json"
    assert sha256(path.read_bytes()).hexdigest() == digest
    predictions = read(path)
    mapped = read(LOGS / "stage2b1_mapping/labels.json")
    facts = read(LOGS / "stage2a_full_qwen/facts.json")
    assert set(mapped) == set(predictions) == set(facts) == {f"{i:03}" for i in range(1, 301)}
    rows = []
    for n, pred in predictions.items():
        size = {f["id"]: len(f["statement"].split()) for f in facts[n]}
        assert set(size) == set(mapped[n])
        included = [i for i in size if mapped[n][i] == "Included"]
        missing = [i for i in size if mapped[n][i] == "Absent"]
        assert len(pred["pairs"]) == (len(missing) if included else 0)
        if not included or not missing:
            continue
        assert set(pred["A"]) == set(missing) and set(pred["B"]) == set(size)
        assert all(type(s) is int and 0 <= s <= 3 for arm in "AB" for s in pred[arm].values())
        assert sorted(p["out"] for p in pred["pairs"]) == sorted(missing)
        for pair in pred["pairs"]:
            i, o = pair["in"], pair["out"]
            assert i == min(included, key=lambda k: abs(size[k] - size[o]))
            f, r = pair["forward"], pair["reverse"]
            assert {f, r} <= DECISIONS | {"both", "neither", "uncertain"}
            delta = pred["B"][o] - pred["B"][i]
            rows.append(dict(n=n, i=i, o=o, gap=abs(size[i] - size[o]), agree=f == r,
                             forward=f, reverse=r, A="swap" if pred["A"][o] >= 2 else "pass",
                             B="swap" if delta > 0 else "keep" if delta < 0 else "pass",
                             C=f if f == r and f in DECISIONS else "pass"))
    labels = read(LOGS / "stage2a_full_labels/labels.json")
    assert set(mapped) == set(labels) and all(set(mapped[n]) == set(labels[n]) for n in labels)
    for row in rows:
        row.update(current=labels[row["n"]][row["i"]], missed=labels[row["n"]][row["o"]])
    return rows


def ratio(a, b):
    return a / b if b else None


def percentile(x):
    return np.nanquantile(x, [.025, .975]).tolist()


def omission(rows, rng):
    per_dialogue = defaultdict(lambda: np.zeros((3, 3), dtype=int))
    for row in rows:
        if row["missed"] not in KNOWN:
            continue
        for arm, name in enumerate("ABC"):
            yes, selected = row["missed"] == "Included", row[name] == "swap"
            per_dialogue[row["n"]][arm] += (yes and selected, selected, yes)
    counts = np.array(list(per_dialogue.values()))
    w = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), size=10000)
    samples = (w @ counts.reshape(len(counts), -1)).reshape(-1, 3, 3)
    result = {"eligible": sum(r["missed"] in KNOWN for r in rows)}
    for arm, (tp, chosen, pos) in zip("ABC", counts.sum(axis=0).tolist()):
        result[arm] = dict(hit=tp, selected=chosen, positive=pos, precision=ratio(tp, chosen),
                           recall=ratio(tp, pos), f1=ratio(2 * tp, chosen + pos))
    with np.errstate(invalid="ignore", divide="ignore"):
        for name, denominator in [("precision", samples[:, :, 1]), ("recall", samples[:, :, 2]),
                                  ("f1", samples[:, :, 1:].sum(axis=2) / 2)]:
            rates = samples[:, :, 0] / denominator
            result[name + "_diff_ci"] = {a + "-" + b: percentile(rates[:, i] - rates[:, j])
                                         for i, a in enumerate("ABC") for j, b in enumerate("ABC") if i > j}
    return result


def truth(row):
    current, missed = row["current"], row["missed"]
    if not {current, missed} <= KNOWN:
        return "unresolved"
    if current == missed:
        return "both" if current == "Included" else "neither"
    return "keep" if current == "Included" else "swap"


def direction(rows, rng):
    stats = {a: defaultdict(Counter) for a in ("B", "C", "always_keep")}
    scores = defaultdict(list)
    for row in rows:
        target = truth(row)
        values = []
        for arm, table in stats.items():
            pred = "keep" if arm == "always_keep" else row[arm]
            table[target][pred] += 1
            values.append(0.5 if pred == "pass" else float(pred == target))
        if target in DECISIONS:
            scores[row["n"]].append(values)
    x = np.array([np.mean(v, axis=0) for v in scores.values()])
    diff = x[:, 1] - x[:, 0]
    picks = rng.integers(len(x), size=(10000, len(x)))
    out = {"dialogues": len(x), "pairs": sum(map(len, scores.values())),
           "C-B": float(diff.mean()), "ci": percentile(diff[picks].mean(axis=1))}
    for arm, macro in zip(stats, x.mean(axis=0).tolist()):
        t = stats[arm]
        right = t["swap"]["swap"]
        harm = t["keep"]["swap"]
        correct = right + t["keep"]["keep"]
        decided = sum(t[k][a] for k in DECISIONS for a in DECISIONS)
        out[arm] = dict(table=t, macro=macro, decided=decided, coverage=ratio(decided, out["pairs"]),
                        correct=correct, accuracy=ratio(correct, decided), swap_precision=ratio(right, right+harm),
                        harmful_rate=ratio(harm, right+harm), opportunity_recall=ratio(right, sum(t["swap"].values())),
                        net=right-harm)
    return out


def main():
    seal = read(LOGS / "stage2b1_judge/seal.json")
    digest = seal["predictions_sha256"]
    assert sum(seal["request_count_by_arm"].values()) == seal["validated_response_count"]
    rows = matched_rows(digest)
    assert seal["matched_pair_count"] == len(rows)
    summary = dict(predictions_sha256=digest, pairs=len(rows), dialogues=len({r["n"] for r in rows}),
                   gaps=Counter(r["gap"] for r in rows),
                   order=Counter(r["forward"] if r["agree"] else "differ" for r in rows),
                   swaps={arm: sum(r[arm] == "swap" for r in rows) for arm in "ABC"})
    rng = np.random.default_rng(35)
    for option in ("Partial", "Absent", "Included"):
        data = [dict(r, **{k: option if r[k] == "Partial" else r[k] for k in ("current", "missed")})
                for r in rows]
        summary[option] = dict(omission=omission(data, rng), direction=direction(data, rng))
    # Exploratory diagnostics for the reversal and length matching.
    single = [dict(r, C=r["forward"] if r["forward"] in DECISIONS else "pass") for r in rows]
    summary["single_order"] = direction(single, rng)
    summary["gap_at_most_two"] = direction([r for r in rows if r["gap"] <= 2], rng)
    (HERE / "results.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
