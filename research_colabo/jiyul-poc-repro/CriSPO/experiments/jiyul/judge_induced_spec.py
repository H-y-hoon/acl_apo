# Can the optimizer LLM write the form paragraph itself, with no reference signal? (2026-11-06 사용자 요청, 루프 없는 거르기)
# Same re-scoring as judge_spec_check, but the paragraph before the judge's criteria is written by the RCA model:
#   A    from train dialogues only: who reads these summaries and why -> the summary form that serves them.
#   A+B  A's paragraph revised with the plain judge's comments on the initial prompt's train outputs: where the
#        criteria pull against each other, which one wins (decided from A's reader and use).
# Nothing here sees a reference summary. One draw per paragraph (META_TEMPERATURE, as in the loop).
#   python -m experiments.jiyul.judge_induced_spec
import asyncio
import csv
import json
import random
import statistics
from concurrent.futures import ThreadPoolExecutor

from experiments import cdroot
from crispo.llms.anthropic_llm import AnthropicLLM
from crispo.task.example import Example
from crispo.utilities.prompt_util import extract_xml_tag
from experiments.jiyul import config as C
from experiments.jiyul.judge_metric import RubricJudgeMetric
from experiments.jiyul.judge_spec_check import R, SETS

N_DIALOGUES, N_JUDGMENTS = 20, 30
INITIAL_TRAIN = f"{R}/poc_keep_jr_concise_lines_zerarca_rw1_nostop_50steps_seed42/step-000/train-prompt-001.csv"

_A = """
Below are {n} inputs from a summarization task. No example summaries are available.

{dialogues}

Infer who would read summaries of inputs like these and what they would use them for. Then describe the summary
form that would serve that reader best: its length, its point of view, and what it should include and leave out.

Write your reasoning first. Then write the description as one short paragraph that starts with
"In this task, a good summary is", inside <spec></spec> tags.
""".strip()

_B = """
A judge scores summaries of the inputs of a summarization task with this rubric:
{rubric}

Before the rubric, the judge is told what a good summary looks like in this task:
<spec>
{spec}
</spec>

Below are {n} of the judge's evaluations of summaries written by the current prompt (inputs, summaries, the
judge's comment per criterion, and its overall score).

{judgments}

Find where the criteria pull against each other (for example, one comment asks for less while another asks for
more) and how the judge settled each conflict in its overall score. Decide which criterion should win in each
conflict, based on the reader and use stated in the description. Then revise the description so that it states
these priorities.

Write your reasoning first. Then write the revised description as one short paragraph that starts with
"In this task, a good summary is", inside <spec></spec> tags.
""".strip()


class InducedSpecJudge(RubricJudgeMetric):
    """The loop's judge with a given paragraph stated before the criteria; rubric and format unchanged."""

    def __init__(self, llm, rubric, spec):
        super().__init__(llm, rubric)
        self.spec = spec

    def fill(self, pred, x) -> str:
        return super().fill(pred, x).replace(
            "Evaluate the summary on each criterion below.", f"{self.spec}\n\nEvaluate the summary on each criterion below.", 1
        )


def ask(llm, prompt, tries=3):
    for _ in range(tries):  # the model sometimes leaves out the tags; ask again (temperature 1.0)
        generation = llm.generate(prompt)
        spec = extract_xml_tag(generation, "spec")
        if spec:
            return spec.strip(), generation
        print("no <spec>, asking again", flush=True)
    raise RuntimeError(f"no <spec> after {tries} tries: {generation[-500:]}")


def main():
    cdroot()
    csv.field_size_limit(10**9)
    asyncio.get_event_loop().set_default_executor(ThreadPoolExecutor(64))
    random.seed(42)
    meta = AnthropicLLM(C.META_MODEL, C.REASONING_EFFORT, thinking=True, temperature=C.META_TEMPERATURE)
    judge_llm = AnthropicLLM(C.META_MODEL, temperature=0.0, concurrency=64)

    # initial prompt's train outputs (dialogue, prediction); the reference column is not read
    train = [(r["x"], r["prediction"]) for r in csv.DictReader(open(INITIAL_TRAIN))]

    # A: reader and use from dialogues only
    shown = random.sample(train, N_DIALOGUES)
    dialogues = "\n\n".join(f"<input>\n{x}\n</input>" for x, _ in shown)
    spec_a, gen_a = ask(meta, _A.format(n=N_DIALOGUES, dialogues=dialogues))
    print("A:", spec_a, flush=True)

    # B on top of A: plain judge's comments on the initial train outputs
    plain = RubricJudgeMetric(judge_llm, C.RUBRIC)
    plain.batch_score([p for _, p in train], [Example(x=x, y="") for x, _ in train])
    picked = random.sample(train, N_JUDGMENTS)
    judgments = "\n\n".join(
        f"[{i}]\n<input>\n{x}\n</input>\n<summary>\n{p}\n</summary>\n"
        + "\n".join(f"- {k}: {v}" for k, v in plain.judgments[(x, p)]["comments"].items())
        + f"\noverall score: {plain.judgments[(x, p)]['score']}"
        for i, (x, p) in enumerate(picked, 1)
    )
    rubric = "\n".join(f"- {k}: {v}" for k, v in C.RUBRIC.items())
    spec_ab, gen_ab = ask(meta, _B.format(rubric=rubric, spec=spec_a, n=N_JUDGMENTS, judgments=judgments))
    print("A+B:", spec_ab, flush=True)

    # re-score the saved test outputs; rows aligned on the dialogue text as in judge_spec_check
    rows = {name: list(csv.DictReader(open(path))) for name, path in SETS.items()}
    first = rows["initial"]
    sets = {"reference": [(r["x"], r["y"], r["y"]) for r in first]}
    for name, rs in rows.items():
        by_x = {r["x"]: r for r in rs}
        sets[name] = [(r["x"], r["y"], by_x[r["x"]]["prediction"]) for r in first]

    prior = json.load(open(f"{R}/judge_spec_check.json"))
    scores = {name: dict(prior["scores"][name]) for name in sets}  # "judge", "judge + form" (reference statistics)
    parse_failures = {}
    for judge_name, spec in [("judge + A", spec_a), ("judge + A+B", spec_ab)]:
        judge = InducedSpecJudge(judge_llm, C.RUBRIC, spec)
        for name, items in sets.items():
            scores[name][judge_name] = judge.batch_score([p for _, _, p in items], [Example(x=x, y=y) for x, y, _ in items])
        parse_failures[judge_name] = judge.parse_failures

    summary = {}
    for name in sets:
        summary[name] = {k: statistics.mean(v) for k, v in scores[name].items()}
        for k in ["judge + A", "judge + A+B"]:
            summary[name][f"beats reference ({k})"] = statistics.mean(
                a > b for a, b in zip(scores[name][k], scores["reference"][k])
            )
        print(name, {k: round(v, 3) for k, v in summary[name].items()}, flush=True)
    for k in ["judge", "judge + form", "judge + A", "judge + A+B"]:
        order = sorted((n for n in sets if n != "reference"), key=lambda n: -summary[n][k])
        print(k, " > ".join(order), flush=True)

    out = {
        "specs": {"A": spec_a, "A+B": spec_ab},
        "generations": {"A": gen_a, "A+B": gen_ab},
        "inputs": {"A dialogues": [x for x, _ in shown], "B judgments": judgments},
        "summary": summary, "parse_failures": parse_failures, "scores": scores,
    }
    with open(f"{R}/judge_induced_spec.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
