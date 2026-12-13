# Test BERTScore of the current prompt at every step and of the final prompt (2026-11-06 사용자 요청), for logging only.
# Reuses the test outputs already saved as CSVs; no task-model calls. Each CSV is matched to its prompt through the
# JSON record that wrote it, and checked by recomputing ROUGE-1 from its predictions.
# BERTScore: roberta-large (the package default for English), F1, rescaled with the package's baseline.
#   python -m experiments.jiyul.bertscore_current RUN_DIR [RUN_DIR ...]
import argparse
import csv
import json
import os
import statistics

from bert_score import BERTScorer
from rouge_score.rouge_scorer import RougeScorer

from experiments import cdroot

csv.field_size_limit(10**9)


def test_csvs(run):
    """prompt -> (csv path, recorded test ROUGE-1) for every prompt this run scored on test."""
    out = {}
    if os.path.exists(f"{run}/dev_test.json"):  # one entry per dev evaluation, numbered within its step
        n = {}
        for e in json.load(open(f"{run}/dev_test.json")):
            n[e["step"]] = n.get(e["step"], 0) + 1
            out[e["prompt"]] = (f"{run}/step-{e['step']:03}/test-of-dev-prompt-{n[e['step']]:03}.csv", e["test"]["rouge"]["rouge1"])
    if os.path.exists(f"{run}/test-dev-first50.json"):  # test_dev_top output, numbered by dev rank
        for rank, e in enumerate(json.load(open(f"{run}/test-dev-first50.json")), 1):
            out[e["prompt"]] = (f"{run}/test-dev-first50{rank}.csv", e["test"]["rouge"]["rouge1"])
    for e in json.load(open(f"{run}/test-current.json")):  # scored by test_current only when not above
        path = f"{run}/test-current-step{e['step']:03}.csv"
        if os.path.exists(path):
            out[e["prompt"]] = (path, e["test"]["rouge"]["rouge1"])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()

    cdroot()
    scorer = BERTScorer(lang="en", rescale_with_baseline=True)
    rouge = RougeScorer(["rouge1"], use_stemmer=True)
    cache = {}

    def score(path, recorded):
        if path not in cache:
            rows = list(csv.DictReader(open(path)))
            r1 = statistics.mean(rouge.score(x["y"], x["prediction"])["rouge1"].fmeasure for x in rows)
            assert abs(r1 - recorded) < 1e-9, f"{path}: ROUGE-1 {r1} differs from the record {recorded}"
            _, _, f1 = scorer.score([x["prediction"] for x in rows], [x["y"] for x in rows])
            cache[path] = {"bertscore_f1": f1.mean().item(), "rouge1": r1, "csv": path}
        return cache[path]

    for run in args.runs:
        known = test_csvs(run)
        steps = [{"step": e["step"], **score(*known[e["prompt"]])} for e in json.load(open(f"{run}/test-current.json"))]
        summary = json.load(open(f"{run}/summary.json"))
        result = {
            "model": scorer.model_type, "rescaled": True,
            "initial": score(f"{run}/test-initial.csv", summary["test_initial"]["rouge"]["rouge1"]),
            "final": score(f"{run}/test-final.csv", summary["test_final"]["rouge"]["rouge1"]),
            "current": steps,
        }
        with open(f"{run}/bertscore-current.json", "w") as f:
            json.dump(result, f, indent=2)
        print(run, "initial %.3f final %.3f step50 %.3f" % (result["initial"]["bertscore_f1"], result["final"]["bertscore_f1"], steps[-1]["bertscore_f1"]), flush=True)


if __name__ == "__main__":
    main()
