# A again, with one task-independent principle in the instruction: keep the least content that serves the reader
# and say what to leave out (2026-11-06 사용자 요청, 루프 없는 거르기). Same 20 dialogues and re-scoring as
# judge_induced_spec; no reference summary is read. One draw.
#   python -m experiments.jiyul.judge_induced_min
import asyncio
import csv
import json
import random
import statistics
from concurrent.futures import ThreadPoolExecutor

from experiments import cdroot
from crispo.llms.anthropic_llm import AnthropicLLM
from crispo.task.example import Example
from experiments.jiyul import config as C
from experiments.jiyul.judge_induced_spec import _A, INITIAL_TRAIN, N_DIALOGUES, InducedSpecJudge, ask
from experiments.jiyul.judge_spec_check import R, SETS

PRINCIPLE = (
    "Apply this principle: a summary should contain the least content that still serves its reader. Every detail "
    "must earn its place, and the description must say what to leave out, not only what to include."
)
_A_MIN = _A.replace("Write your reasoning first.", f"{PRINCIPLE}\n\nWrite your reasoning first.", 1)
assert _A_MIN != _A


def main():
    cdroot()
    csv.field_size_limit(10**9)
    asyncio.get_event_loop().set_default_executor(ThreadPoolExecutor(64))
    random.seed(42)  # same draw as judge_induced_spec, so the same 20 dialogues
    meta = AnthropicLLM(C.META_MODEL, C.REASONING_EFFORT, thinking=True, temperature=C.META_TEMPERATURE)
    judge_llm = AnthropicLLM(C.META_MODEL, temperature=0.0, concurrency=64)

    train = [(r["x"], r["prediction"]) for r in csv.DictReader(open(INITIAL_TRAIN))]
    shown = random.sample(train, N_DIALOGUES)
    prior = json.load(open(f"{R}/judge_spec_nonumber.json"))
    assert [x for x, _ in shown] == json.load(open(f"{R}/judge_induced_spec.json"))["inputs"]["A dialogues"]
    dialogues = "\n\n".join(f"<input>\n{x}\n</input>" for x, _ in shown)
    spec, generation = ask(meta, _A_MIN.format(n=N_DIALOGUES, dialogues=dialogues))
    print("A min:", spec, flush=True)

    rows = {name: list(csv.DictReader(open(path))) for name, path in SETS.items()}
    first = rows["initial"]  # row order of the earlier checks; align on the dialogue text
    sets = {"reference": [(r["x"], r["y"], r["y"]) for r in first]}
    for name, rs in rows.items():
        by_x = {r["x"]: r for r in rs}
        sets[name] = [(r["x"], r["y"], by_x[r["x"]]["prediction"]) for r in first]

    scores = {name: dict(prior["scores"][name]) for name in sets}
    judge = InducedSpecJudge(judge_llm, C.RUBRIC, spec)
    k = "judge + A min"
    for name, items in sets.items():
        scores[name][k] = judge.batch_score([p for _, _, p in items], [Example(x=x, y=y) for x, y, _ in items])

    summary = {}
    for name in sets:
        summary[name] = {j: statistics.mean(v) for j, v in scores[name].items()}
        summary[name][f"beats reference ({k})"] = statistics.mean(a > b for a, b in zip(scores[name][k], scores["reference"][k]))
        print(name, {j: round(v, 3) for j, v in summary[name].items()}, flush=True)
    for j in ["judge", "judge + form", "judge + form (no number)", "judge + A", k]:
        print(j, " > ".join(sorted((n for n in sets if n != "reference"), key=lambda n: -summary[n][j])), flush=True)

    with open(f"{R}/judge_induced_min.json", "w") as f:
        json.dump({"principle": PRINCIPLE, "spec": spec, "generation": generation, "summary": summary,
                   "parse_failures": judge.parse_failures, "scores": scores}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
