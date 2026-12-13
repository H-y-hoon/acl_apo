# Is the word count what made the reference-statistics paragraph work? (2026-11-06 사용자 요청, 진단, 루프 없음)
# judge_spec_check's paragraph with "(about 15-25 words)" removed, everything else word for word; same re-scoring.
#   python -m experiments.jiyul.judge_spec_nonumber
import asyncio
import csv
import json
import statistics
from concurrent.futures import ThreadPoolExecutor

from experiments import cdroot
from crispo.llms.anthropic_llm import AnthropicLLM
from crispo.task.example import Example
from experiments.jiyul import config as C
from experiments.jiyul.judge_induced_spec import InducedSpecJudge
from experiments.jiyul.judge_spec_check import R, SETS, SPEC

NO_NUMBER = SPEC.replace(" (about 15-25 words)", "")
assert NO_NUMBER != SPEC


def main():
    cdroot()
    csv.field_size_limit(10**9)
    asyncio.get_event_loop().set_default_executor(ThreadPoolExecutor(64))
    rows = {name: list(csv.DictReader(open(path))) for name, path in SETS.items()}
    first = rows["initial"]  # row order of the earlier checks; align on the dialogue text
    sets = {"reference": [(r["x"], r["y"], r["y"]) for r in first]}
    for name, rs in rows.items():
        by_x = {r["x"]: r for r in rs}
        sets[name] = [(r["x"], r["y"], by_x[r["x"]]["prediction"]) for r in first]

    prior = json.load(open(f"{R}/judge_induced_spec.json"))
    scores = {name: dict(prior["scores"][name]) for name in sets}
    llm = AnthropicLLM(C.META_MODEL, temperature=0.0, concurrency=64)
    judge = InducedSpecJudge(llm, C.RUBRIC, NO_NUMBER)
    k = "judge + form (no number)"
    for name, items in sets.items():
        scores[name][k] = judge.batch_score([p for _, _, p in items], [Example(x=x, y=y) for x, y, _ in items])

    summary = {}
    for name in sets:
        summary[name] = {j: statistics.mean(v) for j, v in scores[name].items()}
        summary[name][f"beats reference ({k})"] = statistics.mean(a > b for a, b in zip(scores[name][k], scores["reference"][k]))
        print(name, {j: round(v, 3) for j, v in summary[name].items()}, flush=True)
    for j in ["judge", "judge + form", k, "judge + A"]:
        print(j, " > ".join(sorted((n for n in sets if n != "reference"), key=lambda n: -summary[n][j])), flush=True)

    with open(f"{R}/judge_spec_nonumber.json", "w") as f:
        json.dump({"spec": NO_NUMBER, "summary": summary, "parse_failures": judge.parse_failures, "scores": scores}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
