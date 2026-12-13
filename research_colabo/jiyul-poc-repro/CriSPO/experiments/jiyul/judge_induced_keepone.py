# "If only one thing could be kept": the form paragraph without inferring a reader (2026-11-07 사용자 요청, 루프 없는 거르기).
# A, A+B and A+principle (judge_induced_spec, judge_induced_min) all failed the same way: once the model imagines a
# reader, it adds whatever that reader needs. Here the model never names a reader:
#   1. per dialogue: if its summary could keep only one thing, what is it, and what would be lost first
#   2. from the 20 dialogues and those picks: the summary form they imply (one paragraph)
# Same 20 train dialogues and re-scoring as judge_induced_spec; no reference summary is read. One draw.
#   python -m experiments.jiyul.judge_induced_keepone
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
from experiments.jiyul.judge_induced_spec import INITIAL_TRAIN, N_DIALOGUES, InducedSpecJudge, ask
from experiments.jiyul.judge_spec_check import R, SETS

_KEEP = """
Below is an input from a summarization task.

<input>
{dialogue}
</input>

If a summary of this input could keep only one thing, what should it be? Write that one thing as it would appear
in the summary, inside <keep></keep> tags. Then list what else the input contains, in the order you would drop it
first, inside <drop></drop> tags.
""".strip()

_FORM = """
Below are {n} inputs from a summarization task. For each, you chose the one thing a summary should keep if it
could keep only one, and what you would drop first.

{picks}

Look at what your choices have in common. Describe the summary form they imply: what a summary contains, what it
leaves out, how long it is and from which point of view it is written. Base the description on these choices only.

Write your reasoning first. Then write the description as one short paragraph that starts with
"In this task, a good summary is", inside <spec></spec> tags.
""".strip()


def main():
    cdroot()
    csv.field_size_limit(10**9)
    asyncio.get_event_loop().set_default_executor(ThreadPoolExecutor(64))
    random.seed(42)  # same draw as judge_induced_spec, so the same 20 dialogues
    meta = AnthropicLLM(C.META_MODEL, C.REASONING_EFFORT, thinking=True, temperature=C.META_TEMPERATURE, concurrency=N_DIALOGUES)
    judge_llm = AnthropicLLM(C.META_MODEL, temperature=0.0, concurrency=64)

    train = [(r["x"], r["prediction"]) for r in csv.DictReader(open(INITIAL_TRAIN))]
    shown = [x for x, _ in random.sample(train, N_DIALOGUES)]
    assert shown == json.load(open(f"{R}/judge_induced_spec.json"))["inputs"]["A dialogues"]

    # 1. one thing to keep per dialogue
    keeps = meta.batch_generate([_KEEP.format(dialogue=x) for x in shown], desc="Keep one")
    picks = [{"keep": extract_xml_tag(g, "keep") or "", "drop": extract_xml_tag(g, "drop") or ""} for g in keeps]
    missing = sum(not p["keep"] for p in picks)
    print("keep picks without <keep>:", missing, flush=True)
    assert missing <= 2, "too many picks without <keep>"

    # 2. the form those picks imply
    block = "\n\n".join(
        f"[{i}]\n<input>\n{x}\n</input>\n<keep>{p['keep'].strip()}</keep>\n<drop>{p['drop'].strip()}</drop>"
        for i, (x, p) in enumerate(zip(shown, picks), 1) if p["keep"]
    )
    spec, generation = ask(meta, _FORM.format(n=sum(bool(p["keep"]) for p in picks), picks=block))
    print("keep-one:", spec, flush=True)

    # re-score the saved test outputs; rows aligned on the dialogue text as in the earlier checks
    rows = {name: list(csv.DictReader(open(path))) for name, path in SETS.items()}
    first = rows["initial"]
    sets = {"reference": [(r["x"], r["y"], r["y"]) for r in first]}
    for name, rs in rows.items():
        by_x = {r["x"]: r for r in rs}
        sets[name] = [(r["x"], r["y"], by_x[r["x"]]["prediction"]) for r in first]

    prior = json.load(open(f"{R}/judge_induced_min.json"))
    scores = {name: dict(prior["scores"][name]) for name in sets}
    judge = InducedSpecJudge(judge_llm, C.RUBRIC, spec)
    k = "judge + keep-one"
    for name, items in sets.items():
        scores[name][k] = judge.batch_score([p for _, _, p in items], [Example(x=x, y=y) for x, y, _ in items])

    summary = {}
    for name in sets:
        summary[name] = {j: statistics.mean(v) for j, v in scores[name].items()}
        summary[name][f"beats reference ({k})"] = statistics.mean(a > b for a, b in zip(scores[name][k], scores["reference"][k]))
        print(name, {j: round(v, 3) for j, v in summary[name].items()}, flush=True)
    for j in ["judge", "judge + form (no number)", "judge + A", "judge + A min", k]:
        print(j, " > ".join(sorted((n for n in sets if n != "reference"), key=lambda n: -summary[n][j])), flush=True)

    with open(f"{R}/judge_induced_keepone.json", "w") as f:
        json.dump({"picks": picks, "keep_generations": keeps, "spec": spec, "generation": generation, "summary": summary,
                   "parse_failures": judge.parse_failures, "scores": scores}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
