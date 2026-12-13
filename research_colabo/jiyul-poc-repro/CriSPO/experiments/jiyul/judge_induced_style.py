# Keep-one form paragraph plus the way summaries are phrased (2026-11-08 사용자 요청, 루프 없는 거르기).
# The keep-one judge fixed the scope but in the loop it preferred summaries that narrate the dialogue ("A asks...,
# B responds...") over plain statements of what happened, at the same faithfulness (faithfulness_check). Two ways
# to add phrasing, both without a reference summary:
#   S1 induced:   the same 20 keep-one picks (reused, not redrawn); the form step also asks how the picks are
#                 phrased. One new draw.
#   S2 principle: the existing keep-one paragraph plus one hand-written, task-independent sentence on phrasing.
# Filter: the 6 saved sets as before (order must match BERTScore, 10 pairs) plus the keep-one loop's step 35
# (test ROUGE-1 0.423) and step 40 (0.375) outputs: step 35 should score above step 40.
#   python -m experiments.jiyul.judge_induced_style
import asyncio
import csv
import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

from experiments import cdroot
from crispo.llms.anthropic_llm import AnthropicLLM
from crispo.task.example import Example
from experiments.jiyul import config as C
from experiments.jiyul.judge_induced_keepone import _FORM
from experiments.jiyul.judge_induced_spec import InducedSpecJudge, ask
from experiments.jiyul.judge_spec_check import R, SETS

RUN = f"{R}/poc_keep_jr_concise_lines_zerarca_rw0_nostop_formkeep_norouge_50steps_seed42"
LOOP_SETS = {"keep-one step 35": f"{RUN}/step-035/test-of-dev-prompt-003.csv", "keep-one step 40": f"{RUN}/step-040/test-of-dev-prompt-004.csv"}
BERT_ORDER = ["w1.0 final", "w0.7 final", "w0.3 final", "initial", "w0.7 step18 (Speaker:)"]  # spec 10.28

_OLD = "what a summary contains, what it\nleaves out, how long it is and from which point of view it is written."
_NEW = ("what a summary contains, what it\nleaves out, how long it is, from which point of view it is written and how its "
        "sentences are phrased (look at the wording of your choices, not only at what they say).")
assert _OLD in _FORM
_FORM_STYLE = _FORM.replace(_OLD, _NEW, 1)

PHRASING = ("A summary states the content itself (what happened, what was decided, what is true), not a report of "
            "the input (who said or asked what, how the exchange went).")


def main():
    cdroot()
    csv.field_size_limit(10**9)
    asyncio.get_event_loop().set_default_executor(ThreadPoolExecutor(64))
    meta = AnthropicLLM(C.META_MODEL, C.REASONING_EFFORT, thinking=True, temperature=C.META_TEMPERATURE)
    judge_llm = AnthropicLLM(C.META_MODEL, temperature=0.0, concurrency=64)

    keepone = json.load(open(f"{R}/judge_induced_keepone.json"))
    shown = json.load(open(f"{R}/judge_induced_spec.json"))["inputs"]["A dialogues"]
    picks = keepone["picks"]
    block = "\n\n".join(
        f"[{i}]\n<input>\n{x}\n</input>\n<keep>{p['keep'].strip()}</keep>\n<drop>{p['drop'].strip()}</drop>"
        for i, (x, p) in enumerate(zip(shown, picks), 1) if p["keep"]
    )
    spec_s1, gen_s1 = ask(meta, _FORM_STYLE.format(n=sum(bool(p["keep"]) for p in picks), picks=block))
    print("S1:", spec_s1, flush=True)
    spec_s2 = f"{keepone['spec']} {PHRASING}"
    specs = {"judge + keep-one style (induced)": spec_s1, "judge + keep-one style (principle)": spec_s2}

    rows = {name: list(csv.DictReader(open(path))) for name, path in {**SETS, **LOOP_SETS}.items()}
    first = rows["initial"]
    sets = {"reference": [(r["x"], r["y"], r["y"]) for r in first]}
    for name, rs in rows.items():
        by_x = {r["x"]: r for r in rs}
        assert len(by_x) == len(rs) == len(first) and set(by_x) == {r["x"] for r in first}, f"{name}: different test set"
        sets[name] = [(r["x"], r["y"], by_x[r["x"]]["prediction"]) for r in first]

    # earlier judges on the 6 sets; the keep-one judge on the loop sets comes from faithfulness_check (same judge, temperature 0)
    scores = {name: dict(keepone["scores"].get(name, {})) for name in sets}
    faith = json.load(open(f"{RUN}/faithfulness_check.json"))["sets"]
    x_order = [r["x"] for r in csv.DictReader(open(LOOP_SETS["keep-one step 35"]))]
    pos = {x: i for i, x in enumerate(x_order)}
    for name, key in [("keep-one step 35", "step 35"), ("keep-one step 40", "step 40")]:
        scores[name]["judge + keep-one"] = [faith[key]["judge_scores"][pos[x]] for x, _, _ in sets[name]]

    parse_failures = {}
    for k, spec in specs.items():
        judge = InducedSpecJudge(judge_llm, C.RUBRIC, spec)
        for name, items in sets.items():
            scores[name][k] = judge.batch_score([p for _, _, p in items], [Example(x=x, y=y) for x, y, _ in items])
        parse_failures[k] = judge.parse_failures

    summary = {name: {j: statistics.mean(v) for j, v in scores[name].items()} for name in sets}
    checks = {}
    for k in ["judge + keep-one", *specs]:
        m = {n: summary[n][k] for n in sets}
        concordant = sum(m[a] > m[b] for a, b in combinations(BERT_ORDER, 2))
        checks[k] = {
            "concordant with BERTScore (of 10)": concordant,
            "step 35 - step 40": m["keep-one step 35"] - m["keep-one step 40"],
            "reference - step 40": m["reference"] - m["keep-one step 40"],
            "w1.0 final - initial": m["w1.0 final"] - m["initial"],
            "order": " > ".join(sorted(sets, key=lambda n: -m[n])),
            "means": m,
        }
        print(k, json.dumps({a: round(b, 3) if isinstance(b, float) else b for a, b in checks[k].items() if a != "means"}, ensure_ascii=False), flush=True)
        print("   ", {n: round(v, 3) for n, v in m.items()}, flush=True)

    with open(f"{R}/judge_induced_style.json", "w") as f:
        json.dump({"specs": specs, "generation S1": gen_s1, "phrasing sentence": PHRASING, "checks": checks,
                   "summary": summary, "parse_failures": parse_failures, "scores": scores}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
