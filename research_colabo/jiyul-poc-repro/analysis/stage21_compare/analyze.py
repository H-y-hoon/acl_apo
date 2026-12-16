"""Compare frozen scores on common items and separate changes in the item pool."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LOGS = HERE.parents[1] / "logs"
RUN = LOGS / "stage21_importance"
MAP = LOGS / "stage21_design/mapping.json"
LABELS = {"Included", "Absent", "Partial", "Contradicted", "Uncertain"}


def rank(positive, negative):
    if not positive or not negative:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in positive for n in negative) / (len(positive) * len(negative))


def evaluate(scores, labels, partial=None):
    buckets = {"Included": [], "Absent": []}
    for fact, score in scores.items():
        label = labels[fact]
        if label == "Partial":
            label = partial
        if label in buckets:
            buckets[label].append(score)
    pos, neg = buckets.values()
    tp = sum(s >= 2 for s in pos)
    fp = sum(s >= 2 for s in neg)
    return rank(pos, neg), (tp, fp, len(pos) - tp, len(neg) - fp)


def summarize(rows, partial, rng):
    counts = Counter()
    matrices = []
    ranks = []
    for key, a, b, labels in rows:
        common = {f: a[f] for f in b}
        values = [evaluate(scores, labels, partial) for scores in (a, common, b)]
        matrices.append([item[1] for item in values])
        if all(item[0] is not None for item in values):
            ranks.append([item[0] for item in values])
        for f in b:
            if common[f] != b[f]:
                counts["raised" if b[f] > common[f] else "lowered"] += 1
            if (common[f] >= 2) != (b[f] >= 2):
                counts["added" if b[f] >= 2 else "dropped"] += 1
    results = {"dialogues": len(rows), "rankable": len(ranks), "changes": dict(counts)}
    for col, name in enumerate(("A_all", "A_common", "B_common")):
        tp, fp, fn, tn = map(int, np.sum(matrices, axis=0)[col])
        results[name] = dict(tp=tp, fp=fp, fn=fn, tn=tn,
                             precision=tp/(tp+fp) if tp+fp else None,
                             recall=tp/(tp+fn) if tp+fn else None,
                             f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                             rank=float(np.mean([r[col] for r in ranks])) if ranks else None)
    if ranks:
        diffs = np.array([r[2]-r[1] for r in ranks])
        means = rng.choice(diffs, size=(10000, len(diffs)), replace=True).mean(axis=1)
        results.update(delta=float(np.mean(diffs)), ci=np.quantile(means, [.025, .975]).tolist(),
                       wins=int(sum(diffs > 0)), ties=int(sum(diffs == 0)), losses=int(sum(diffs < 0)))
    return results


def main():
    assert sha256(MAP.read_bytes()).hexdigest() == 'cc57691315be8f58bf0b998cbcc428a7b6adfe21c5784b0bcde8dc8c308c50dd'
    mapping = json.loads(MAP.read_bytes())
    scores = json.loads((RUN / "scores.json").read_bytes())
    labels = json.loads((RUN / "labels.json").read_bytes())
    assert set(mapping) == set(scores) == set(labels) == {f"{n:02}" for n in range(1, 21)}
    rows = []
    for k in mapping:
        a, b = scores[k]["A"], scores[k]["B"]
        assert set(a) == set(labels[k]) and set(a)-mapping[k].keys() == set(b)
        assert set(mapping[k].values()) <= set(b)
        assert all(type(v) is int and 0 <= v <= 3 for v in [*a.values(), *b.values()])
        assert set(labels[k].values()) <= LABELS
        rows.append((k, a, b, labels[k]))
    assert sum(len(row[1]) for row in rows) == 251 and sum(len(row[2]) for row in rows) == 220
    rng = np.random.default_rng(35)
    result = {}
    for group, subset in (("all", rows), ("changed", [r for r in rows if mapping[r[0]]]),
                          ("control", [r for r in rows if not mapping[r[0]]])):
        result[group] = {p or "strict": summarize(subset, p, rng) for p in (None, "Included", "Absent")}
    result["removed"] = dict(Counter(labels[k][f] for k in mapping for f in mapping[k]))
    result["common"] = dict(Counter(labels[k][f] for k in mapping for f in scores[k]["B"]))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
