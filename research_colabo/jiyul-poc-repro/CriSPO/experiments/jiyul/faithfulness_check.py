# Is step 35's higher test ROUGE paid for with faithfulness errors? (2026-11-08 사용자 요청, 진단, 루프 없음)
# keep-one loop (spec 10.31): step 35 dev candidate 3 (test ROUGE-1 0.423) vs step 40 candidate 4 (final, 0.375),
# plus the test references as a baseline for the checker. On the same 500 test dialogues:
#   1. the loop's judge (keep-one form), overall 0-100
#   2. a separate faithfulness check (diagnostic only, never used in a loop): every summary statement not
#      supported by the dialogue, typed as attribution / added / contradicted
#   python -m experiments.jiyul.faithfulness_check
import asyncio
import csv
import json
import re
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from experiments import cdroot
from crispo.llms.anthropic_llm import AnthropicLLM
from crispo.task.example import Example
from crispo.utilities.prompt_util import extract_xml_tag
from experiments.jiyul import config as C
from experiments.jiyul.judge_metric import RubricJudgeMetric

RUN = "data/experiments/jiyul/compare/poc_keep_jr_concise_lines_zerarca_rw0_nostop_formkeep_norouge_50steps_seed42"
SETS = {"step 35": f"{RUN}/step-035/test-of-dev-prompt-003.csv", "step 40": f"{RUN}/step-040/test-of-dev-prompt-004.csv"}
TYPES = ["attribution", "added", "contradicted"]

_F = """
Below are a dialogue and a summary of it. Check whether every statement in the summary is supported by the dialogue.

<dialogue>
{dialogue}
</dialogue>
<summary>
{summary}
</summary>

List each error in the summary on its own line inside <errors></errors> tags, as "type | the wrong statement | why".
The type is one of:
- attribution: something said, done, owned or felt is credited to the wrong person
- added: a detail that is not in the dialogue and does not follow from it
- contradicted: the dialogue says otherwise (wrong time, number, place, decision, ...)
Do not count omissions, style or length. Write <errors>none</errors> if there are no errors.
""".strip()


def parse(generation):
    block = extract_xml_tag(generation, "errors")
    if block is None:
        return None
    lines = [l.strip() for l in block.strip().splitlines() if l.strip() and l.strip().lower() != "none"]
    return [l.split("|")[0].strip().lower() for l in lines]


def main():
    cdroot()
    csv.field_size_limit(10**9)
    asyncio.get_event_loop().set_default_executor(ThreadPoolExecutor(64))
    llm = AnthropicLLM(C.META_MODEL, temperature=0.0, concurrency=64)

    rows = {name: list(csv.DictReader(open(path))) for name, path in SETS.items()}
    first = rows["step 35"]
    assert sorted(r["x"] for r in first) == sorted(r["x"] for r in rows["step 40"])
    sets = {"reference": [(r["x"], r["y"], r["y"]) for r in first]}
    for name, rs in rows.items():
        by_x = {r["x"]: r for r in rs}
        sets[name] = [(r["x"], r["y"], by_x[r["x"]]["prediction"]) for r in first]

    form = json.load(open("data/experiments/jiyul/compare/judge_induced_keepone.json"))["spec"]
    judge = RubricJudgeMetric(llm, C.RUBRIC, form)
    out = {"form": form, "checker_prompt": _F, "sets": {}}
    for name, items in sets.items():
        failed_before = judge.parse_failures
        scores = judge.batch_score([p for _, _, p in items], [Example(x=x, y=y) for x, y, _ in items])
        gens = llm.batch_generate([_F.format(dialogue=x, summary=p) for x, _, p in items], desc=f"Faithfulness {name}")
        errors = [parse(g) for g in gens]
        ok = [e for e, (_, _, p) in zip(errors, items) if e is not None and p.strip()]  # skip empty summaries
        types = Counter(t for e in ok for t in e)
        summary = {
            "judge (keep-one form)": statistics.mean(scores),
            "checked": len(ok), "parse_failures": sum(e is None for e in errors),
            "summaries with any error": statistics.mean(bool(e) for e in ok),
            "errors per summary": statistics.mean(len(e) for e in ok),
            **{f"summaries with {t}": statistics.mean(t in e for e in ok) for t in TYPES},
            "other type labels": sum(n for t, n in types.items() if t not in TYPES),
        }
        print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in summary.items()}, flush=True)
        out["sets"][name] = {"summary": summary, "judge_scores": scores, "errors": errors, "generations": gens,
                             "judge_parse_failures": judge.parse_failures - failed_before}
    with open(f"{RUN}/faithfulness_check.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
