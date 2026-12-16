"""Describe threshold changes separately from the preplanned ranking analysis."""

from collections import Counter
import json

from analyze import ARMS, CLAUDE, LOGS, PAIRS, QWEN, inputs, read


def changes(a, b, labels):
    counts = Counter()
    for fid, score in a.items():
        if score != b[fid]:
            counts["score_changed"] += 1
        if (score >= 2) != (b[fid] >= 2):
            counts["new_selection" if b[fid] >= 2 else "deselection"] += 1
            counts[("add_" if b[fid] >= 2 else "drop_") + labels[fid]] += 1
    return counts


def main():
    rows = inputs()
    result = {}
    old = read(LOGS / "stage21_importance/scores.json")
    old_requests = read(LOGS / "stage21_importance/qwen_requests.json")
    requests = read(QWEN / "qwen_requests.json")
    reused = read(CLAUDE / "reused.json")
    original = {s["id"]: f"{s['number']:02d}" for s in read(LOGS / "stage2a_event/sample.json")["samples"]}
    samples = read(QWEN / "sample.json")["samples"]
    replay = Counter()
    for key, pilot, scores, labels in rows:
        if pilot:
            n = original[samples[int(key)-1]["id"]]
            assert key in reused and requests[key + "_B"] == old_requests[n + "_A"]
            replay.update(changes(old[n]["A"], scores["B"], labels))
            replay.update(dialogues_changed=int(old[n]["A"] != scores["B"]), facts=len(labels))
    result["replay"] = dict(replay)
    for i, j in PAIRS:
        source, dest = ARMS[j], ARMS[i]
        counts = Counter()
        for _, _, scores, labels in rows:
            counts.update(changes(scores[source], scores[dest], labels))
            counts.update(dialogues_changed=int(scores[source] != scores[dest]))
        result[source + "_to_" + dest] = dict(counts)
    for a in ARMS:
        result[a] = {name: dict(Counter(s[a][fid] for _, _, s, labels in rows for fid in labels
                                        if name == "all" or labels[fid] == name))
                     for name in ("all", "Included", "Absent", "Partial")}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
