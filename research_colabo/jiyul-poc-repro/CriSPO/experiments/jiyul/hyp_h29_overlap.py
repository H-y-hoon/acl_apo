# H29 stage 1 report (design card jiyul-poc-repro/design_cards/H29.md): candidate overlap of a loop's history.json.
# Per step, each candidate's maximum word-3-gram Jaccard against every candidate of earlier steps (start prompt
# excluded; step 1 has no earlier candidate and is skipped), averaged over the step's candidates; then the mean over
# steps. The variant "with_start" also counts the start prompt as an earlier candidate (step 1 included).
# Words: lowercased whitespace tokens.
#   ../.venv/bin/python -m experiments.jiyul.hyp_h29_overlap <history.json> [<history.json> ...]
import json
import statistics
import sys


def grams(text):
    w = text.lower().split()
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def jac(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def overlap(hist, with_start=False):
    prev = [grams(hist[0]["prompt"])] if with_start else []
    per_step = {}
    for st in sorted({h["step"] for h in hist[1:]}):
        cur = [grams(h["prompt"]) for h in hist if h["step"] == st]
        if prev:
            per_step[st] = statistics.mean(max(jac(c, p) for p in prev) for c in cur)
        prev += cur
    return {"mean": statistics.mean(per_step.values()), "per_step": per_step}


if __name__ == "__main__":
    for path in sys.argv[1:]:
        hist = json.load(open(path))
        print(json.dumps({"path": path, "candidates": len(hist) - 1, "overlap": overlap(hist), "overlap_with_start": overlap(hist, True)}))
