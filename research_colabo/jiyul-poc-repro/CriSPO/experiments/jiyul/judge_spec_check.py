# Does the judge prefer long summaries because it does not know the wanted form? (2026-11-06 사용자 요청, 진단)
# Re-scores saved test outputs with the loop's judge twice: as is, and with one paragraph describing the wanted
# summary form (written from SAMSum reference statistics, not from any single reference). No loop, no task model.
#   python -m experiments.jiyul.judge_spec_check
import asyncio
import csv
import json
import statistics
from concurrent.futures import ThreadPoolExecutor

from rouge_score.rouge_scorer import RougeScorer

from experiments import cdroot
from crispo.llms.anthropic_llm import AnthropicLLM
from crispo.task.example import Example
from experiments.jiyul import config as C
from experiments.jiyul.judge_metric import RubricJudgeMetric

# test references: mean 20.4 words, about 2 sentences, 38% one sentence (2026-11-05 count)
SPEC = (
    "In this task, a good summary is one or two short sentences (about 15-25 words) in the third person. "
    "It states only the main point of the dialogue (what happened, was decided or was planned) and leaves out "
    "greetings, side remarks and minor details."
)
R = "data/experiments/jiyul/compare"
SETS = {  # name -> saved test outputs (x, y, prediction per row)
    "initial": f"{R}/poc_keep_jr_concise_lines_zerarca_rw1_nostop_50steps_seed42/test-initial.csv",
    "w0.3 final": f"{R}/poc_keep_jr_concise_lines_zerarca_rw0.3_nostop_50steps_seed42/test-final.csv",
    "w0.7 final": f"{R}/poc_keep_jr_concise_lines_zerarca_rw0.7_nostop_50steps_seed42/test-final.csv",
    "w1.0 final": f"{R}/poc_keep_jr_concise_lines_zerarca_rw1_nostop_50steps_seed42/test-final.csv",
    "w0.7 step18 (Speaker:)": f"{R}/poc_keep_jr_concise_lines_zerarca_rw0.7_nostop_50steps_seed42/step-020/test-of-dev-prompt-004.csv",
}


class SpecJudge(RubricJudgeMetric):
    """The loop's judge with the wanted form stated before the criteria; rubric and format unchanged."""

    def fill(self, pred, x) -> str:
        return super().fill(pred, x).replace(
            "Evaluate the summary on each criterion below.", f"{SPEC}\n\nEvaluate the summary on each criterion below.", 1
        )


def main():
    cdroot()
    csv.field_size_limit(10**9)
    asyncio.get_event_loop().set_default_executor(ThreadPoolExecutor(64))
    rouge = RougeScorer(["rouge1"], use_stemmer=True)
    rows = {name: list(csv.DictReader(open(path))) for name, path in SETS.items()}
    first = rows["initial"]
    sets = {"reference": [(r["x"], r["y"], r["y"]) for r in first]}
    for name, rs in rows.items():  # each CSV keeps its own row order; align on the dialogue text
        by_x = {r["x"]: r for r in rs}
        assert len(by_x) == len(rs) == len(first) and set(by_x) == {r["x"] for r in first}, f"{name}: different test set"
        sets[name] = [(r["x"], r["y"], by_x[r["x"]]["prediction"]) for r in first]

    results = {}
    for judge_name, cls in [("judge", RubricJudgeMetric), ("judge + form", SpecJudge)]:
        llm = AnthropicLLM(C.META_MODEL, temperature=0.0, concurrency=64)
        judge = cls(llm, C.RUBRIC)
        for name, items in sets.items():
            scores = judge.batch_score([p for _, _, p in items], [Example(x=x, y=y) for x, y, _ in items])
            results.setdefault(name, {})[judge_name] = scores
        results.setdefault("_meta", {})[judge_name] = {"parse_failures": judge.parse_failures}

    summary = {}
    for name, items in sets.items():
        j0, j1 = results[name]["judge"], results[name]["judge + form"]
        summary[name] = {
            "words": statistics.mean(len(p.split()) for _, _, p in items),
            "rouge1": statistics.mean(rouge.score(y, p)["rouge1"].fmeasure for _, y, p in items),
            "judge": statistics.mean(j0),
            "judge + form": statistics.mean(j1),
            # per dialogue: how often this summary scores above the reference
            "beats reference (judge)": statistics.mean(a > b for a, b in zip(j0, results["reference"]["judge"])),
            "beats reference (judge + form)": statistics.mean(a > b for a, b in zip(j1, results["reference"]["judge + form"])),
        }
        print(name, {k: round(v, 3) for k, v in summary[name].items()}, flush=True)
    out = {"spec": SPEC, "sets": SETS, "summary": summary, "meta": results.pop("_meta"), "scores": results}
    with open(f"{R}/judge_spec_check.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
