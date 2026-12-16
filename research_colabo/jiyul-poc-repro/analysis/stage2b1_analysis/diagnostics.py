"""Exploratory checks after the primary evaluation, without new model calls."""

from collections import Counter
import json
import numpy as np

from analysis.stage2b1_analysis.analyze import HERE, LOGS, direction, matched_rows, read, truth


def main():
    rows = matched_rows(read(HERE / "results.json")["predictions_sha256"])
    old = read(LOGS / "stage2a_full_qwen/scores.json")
    ref = read(LOGS / "stage2a_full_labels/labels.json")
    generated = read(LOGS / "stage2b1_mapping/labels.json")
    counts = Counter()
    independent = []
    for r in rows:
        n = r["n"]
        if r["missed"] == "Included":
            counts["reference_missing"] += 1
            if any(ref[n][i] == "Absent" and v == "Included" for i, v in generated[n].items()):
                counts["has_removable"] += 1
                counts["paired_" + truth(r)] += 1
        prev = old[n]["B"]
        diff = prev[r["o"]] - prev[r["i"]]
        independent.append(dict(r, C="swap" if diff > 0 else "keep" if diff < 0 else "pass"))
    result = {"pairing": counts, "stage2a_vs_B": direction(independent, np.random.default_rng(35)),
              "swap_dialogues": len({r["n"] for r in rows if truth(r) == "swap"}),
              "proposal_dialogues": {a: len({r["n"] for r in rows if r[a] == "swap"}) for a in "ABC"}}
    (HERE / "diagnostics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
