# Which rubric criterion makes the keep-one judge prefer narrated summaries? (2026-11-08 사용자 요청, 진단, 루프 없음)
# Re-scores the keep-one loop's step 35 (test ROUGE-1 0.423) and step 40 (0.375) test outputs with the keep-one judge,
# keeping the per-criterion comments this time (spec 10.32 saved only the overall score). Then one labeling call
# per judgment marks each criterion comment positive / mixed / negative, so the two prompts can be compared per
# criterion. Diagnostic only.
#   python -m experiments.jiyul.judge_comments_check
import asyncio
import csv
import json
from concurrent.futures import ThreadPoolExecutor

from experiments import cdroot
from crispo.llms.anthropic_llm import AnthropicLLM
from crispo.task.example import Example
from crispo.utilities.prompt_util import extract_xml_tag
from experiments.jiyul import config as C
from experiments.jiyul.faithfulness_check import RUN, SETS
from experiments.jiyul.judge_metric import RubricJudgeMetric

LABELS = ["positive", "mixed", "negative"]
_L = """
Below are an evaluator's comments on a summary, one per criterion. For each criterion, label the comment
"positive" (no problem raised), "mixed" (meets it but raises a problem) or "negative" (mainly a problem).

{comments}

Answer with one tag per criterion and nothing else:
{format}
""".strip()


def main():
    cdroot()
    csv.field_size_limit(10**9)
    asyncio.get_event_loop().set_default_executor(ThreadPoolExecutor(64))
    llm = AnthropicLLM(C.META_MODEL, temperature=0.0, concurrency=64)
    form = json.load(open("data/experiments/jiyul/compare/judge_induced_keepone.json"))["spec"]
    fmt = "\n".join(f"<{k}>positive, mixed or negative</{k}>" for k in C.RUBRIC)

    out = {"form": form, "label_prompt": _L, "sets": {}}
    for name, path in SETS.items():
        rows = list(csv.DictReader(open(path)))
        judge = RubricJudgeMetric(llm, C.RUBRIC, form)
        scores = judge.batch_score([r["prediction"] for r in rows], [Example(x=r["x"], y=r["y"]) for r in rows])
        judgments = [judge.judgments[(r["x"], r["prediction"])] for r in rows]
        prompts = [
            _L.format(comments="\n".join(f"- {k}: {j['comments'].get(k, '')}" for k in C.RUBRIC), format=fmt)
            for j in judgments
        ]
        gens = llm.batch_generate(prompts, desc=f"Labels {name}")
        labels = [{k: (extract_xml_tag(g, k) or "").strip().lower() for k in C.RUBRIC} for g in gens]
        bad = sum(v not in LABELS for l in labels for v in l.values())
        print(name, "judge", round(sum(scores) / len(scores), 4), "unparsed labels", bad, "judge parse failures", judge.parse_failures, flush=True)
        out["sets"][name] = [
            {"x": r["x"], "y": r["y"], "prediction": r["prediction"], "score": s, "comments": j["comments"], "labels": l}
            for r, s, j, l in zip(rows, scores, judgments, labels)
        ]
    with open(f"{RUN}/judge_comments_check.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
