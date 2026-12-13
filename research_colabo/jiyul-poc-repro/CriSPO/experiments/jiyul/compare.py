# Method comparison on SAMSum (spec 10.15): each method optimizes with its own signal, picks its final prompt on
# dev with that signal, and every final prompt is scored on test with the task's official metric (ROUGE).
#   python -m experiments.jiyul.compare --method poc --seed 42
#   python -m experiments.jiyul.compare --method opro --seed 42
#   python -m experiments.jiyul.compare --method crispo --seed 42
import argparse
import asyncio
import json
import statistics
from concurrent.futures import ThreadPoolExecutor

from rouge_score.rouge_scorer import RougeScorer

from experiments import cdroot
from crispo.llms.anthropic_llm import AnthropicLLM
from crispo.llms.openai_compat import OpenAICompatLLM
from crispo.trainer.trainer import Trainer
from experiments.jiyul import config as C
from experiments.jiyul.hyp_common import PRICE
from experiments.jiyul.judge_metric import JudgeRougeMetric, RubricJudgeMetric
from experiments.jiyul.judge_spec_nonumber import NO_NUMBER as FORM_NO_NUMBER


def judge_form(which):
    """The paragraph put before the judge's criteria (spec 10.30, 10.31)."""
    if which == "keepone":  # written once from 20 train dialogues, no reference read; saved by judge_induced_keepone
        return json.load(open("data/experiments/jiyul/compare/judge_induced_keepone.json"))["spec"]
    return FORM_NO_NUMBER if which == "stats" else ""
from experiments.jiyul.rca_prompt import RCAPrompt
from experiments.jiyul.run import JudgeWithRougeFloor, OproJudgeMetaPrompt, load_samsum_train_dev_test, tally
from experiments.jiyul.solgen_meta_prompt import SolGenMetaPrompt
from experiments.samsum.dataset import load_samsum_debug_train_dev_test
from experiments.summarization.constants import ARTICLE_PLACEHOLDER
from experiments.summarization.crispo import SummarizationCritiquePrompt, SummarizationCriSPOMetaPrompt
from experiments.summarization.metrics.rouge1 import Rouge1Fmeasure
from experiments.summarization.task_prompt import SummarizationTaskPromptWithPlaceholder

ROLE_HEADS = {  # first characters of each meta-level prompt, used to split meta_llm cost by role
    "rca": "# Role\nYou are a failure root cause analysis agent",
    "solution_generation": "# Role\nYou are an LLM optimizer",
    "opro_optimizer": "Your task is to generate the instruction",
    "crispo_critique": "In a summarization task, a writer is given",
    "crispo_optimizer": "Your task is to optimize the instruction",
}


class CriSPOMetaPrompt(SummarizationCriSPOMetaPrompt):
    """Upstream CriSPO meta-prompt; only rejects a candidate with two input placeholders, as the other methods do."""

    def parse(self, generation: str):
        new_prompt = super().parse(generation)
        if new_prompt and new_prompt.prompt.count(ARTICLE_PLACEHOLDER) > 1:  # would insert the dialogue twice
            return None
        return new_prompt


def score_on_test(trainer, prompt, test, task_llm, save_path):
    n_task = len(task_llm.records)
    _, _, predictions = trainer.evaluate(prompt, test, task_llm, Rouge1Fmeasure(), desc="test", save_path=save_path)
    rouge = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = [rouge.score(e.y, p) for p, e in zip(predictions, test)]
    task_records = task_llm.records[n_task:]
    return {
        "rouge": dict((k, statistics.mean(s[k].fmeasure for s in scores)) for k in ["rouge1", "rouge2", "rougeL"]),
        "words_mean": statistics.mean(len(p.split()) for p in predictions),
        "empty": sum(not p.strip() for p in predictions),
        "output_tokens_mean": {
            "content": statistics.mean(r["content_tokens"] for r in task_records),
            "completion_incl_reasoning": statistics.mean(r["completion_tokens"] for r in task_records),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["poc", "opro", "crispo"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug", action="store_true", help="2 examples per split")
    parser.add_argument("--steps", type=int, default=100)  # CriSPO's SAMSum setting
    parser.add_argument("--keep-current", action="store_true", help="poc: the current prompt competes with the candidates (spec 10.16)")
    parser.add_argument("--concise", action="store_true", help="poc: Solution Generation asks for a concise prompt, as OPRO/CriSPO do (spec 10.18)")
    parser.add_argument("--line-limit", action="store_true", help="poc: Solution Generation asks for a prompt under 5 lines, as ZERA does (spec 10.19)")
    parser.add_argument("--rca-top-bottom", action="store_true", help="poc: the RCA sees the means over all outputs plus the 3 best and 2 worst outputs, as ZERA does (spec 10.20)")
    parser.add_argument("--history", action="store_true", help="poc: Solution Generation also sees the top 20 prompts so far with their scores, as OPRO does (spec 10.24)")
    parser.add_argument("--crit-history", action="store_true", help="poc, with --history: each listed prompt also carries its RCA output, as CriSPO does; the RCA runs on every candidate (spec 10.26)")
    parser.add_argument("--concurrency", type=int, default=16, help="concurrent requests per LLM client (spec 10.26)")
    parser.add_argument("--judge-rouge", action="store_true", help="poc: select (train and dev) on judge + scaled ROUGE-1 instead of judge with a ROUGE floor (spec 10.17)")
    parser.add_argument("--rouge-weight", type=float, default=C.ROUGE_WEIGHT, help="poc, with --judge-rouge: ROUGE share of the selection score (spec 10.28)")
    parser.add_argument("--no-stop", action="store_true", help="poc: run every step instead of stopping at a train score of 0.95 (spec 10.28)")
    parser.add_argument("--test-every-dev", action="store_true", help="also score every dev-evaluated prompt on test, for logging only; never used to select (spec 10.28)")
    parser.add_argument("--judge-form", nargs="?", const="stats", choices=["stats", "keepone"], help="poc: the judge is told the wanted form: stats = reference-statistics paragraph without the word count (judge_spec_nonumber, spec 10.30); keepone = the paragraph written without references (judge_induced_keepone, spec 10.31)")
    parser.add_argument("--rca-no-rouge", action="store_true", help="poc, with --rca-top-bottom: no ROUGE in the RCA / Solution Generation eval results (no-signal setting, spec 10.30)")
    parser.add_argument("--meta-no-thinking", action="store_true", help="meta_llm without thinking (temperature 1.0, no effort); folder suffix _sonnet_nothink (H35)")
    parser.add_argument("--no-test", action="store_true", help="never score on test: test_final / test_initial = null (H35)")
    args = parser.parse_args()
    if args.crit_history and not args.history:
        parser.error("--crit-history needs --history")
    if args.rouge_weight != C.ROUGE_WEIGHT and not args.judge_rouge:
        parser.error("--rouge-weight needs --judge-rouge")
    if args.rca_no_rouge and not args.rca_top_bottom:
        parser.error("--rca-no-rouge needs --rca-top-bottom")

    cdroot()
    load = load_samsum_debug_train_dev_test if args.debug else load_samsum_train_dev_test
    train, dev, test = load(random_seed=args.seed)
    name = args.method + ("_keep" if args.keep_current else "") + ("_jr" if args.judge_rouge else "") + ("_concise" if args.concise else "") + ("_lines" if args.line_limit else "") + ("_zerarca" if args.rca_top_bottom else "") + ("_hist" if args.history else "") + ("_crit" if args.crit_history else "") + ("" if args.rouge_weight == C.ROUGE_WEIGHT else f"_rw{args.rouge_weight:g}") + ("_nostop" if args.no_stop else "") + {None: "", "stats": "_form", "keepone": "_formkeep"}[args.judge_form] + ("_norouge" if args.rca_no_rouge else "") + ("" if args.steps == 100 else f"_{args.steps}steps")
    # Claude Sonnet 4.6 + Llama 3.1 8B runs (2026-12-04) go to their own folder so they never overwrite the gpt-oss runs in compare/
    save_dir = f"data/experiments/jiyul/compare_sonnet46_llama8b/{name}_seed{args.seed}{'_debug' if args.debug else ''}{'_sonnet_nothink' if args.meta_no_thinking else ''}"

    # the clients' semaphores run calls on the loop's default executor, which has min(32, cpus + 4) threads
    asyncio.get_event_loop().set_default_executor(ThreadPoolExecutor(args.concurrency))
    task_llm = OpenAICompatLLM(C.TASK_MODEL, C.TASK_URL, C.TASK_TOKENIZER, C.TASK_REASONING_EFFORT, temperature=0.0, concurrency=args.concurrency)
    if args.meta_no_thinking:
        meta_llm = AnthropicLLM(C.META_MODEL, thinking=False, temperature=C.META_TEMPERATURE, concurrency=args.concurrency)
    else:
        meta_llm = AnthropicLLM(C.META_MODEL, C.REASONING_EFFORT, thinking=True, temperature=C.META_TEMPERATURE, concurrency=args.concurrency)
    initial_prompt = SummarizationTaskPromptWithPlaceholder(C.INITIAL_PROMPT)
    common = dict(  # shared by all methods (CriSPO's SAMSum runner settings unless noted)
        train=train,
        dev=dev,
        initial_task_prompts={initial_prompt},
        meta_llm=meta_llm,
        task_llm=task_llm,
        num_search_steps=args.steps,
        num_new_prompts_in_each_step=C.K,
        dev_evaluation_per_n_steps=5,
    )
    trainer = Trainer(save_dir)
    dev_test = []  # (spec 10.28) test scores of dev-evaluated prompts; a separate client keeps them out of loop_cost
    if args.test_every_dev:
        test_llm = OpenAICompatLLM(C.TASK_MODEL, C.TASK_URL, C.TASK_TOKENIZER, C.TASK_REASONING_EFFORT, temperature=0.0, concurrency=args.concurrency)

        def test_on_dev_eval(prompt, step, dev_score, step_save_dir, i):
            scores = score_on_test(trainer, prompt, test, test_llm, f"{step_save_dir}/test-of-dev-prompt-{i:03}.csv")
            dev_test.append({"step": step, "dev_score": dev_score, "test": scores, "prompt": str(prompt)})
            with open(f"{save_dir}/dev_test.json", "w") as f:
                json.dump(dev_test, f, indent=2, ensure_ascii=False)

        common["on_dev_eval"] = test_on_dev_eval
    selector, judge_llm = None, None
    if args.method == "poc":  # judge (qualitative) + ROUGE (quantitative), spec 10.12-10.14
        judge_llm = AnthropicLLM(C.META_MODEL, temperature=0.0, concurrency=args.concurrency)
        if args.judge_rouge:  # ROUGE is in the score itself, so no floor; selector "judge" fields hold the combined score
            judge = JudgeRougeMetric(judge_llm, C.RUBRIC, args.rouge_weight, C.ROUGE_SCALE, form=judge_form(args.judge_form))
            selector = JudgeWithRougeFloor(train, float("inf"), keep_current=args.keep_current, judge=judge)
        else:
            assert not args.judge_form, "--judge-form is wired for --judge-rouge only"
            judge = RubricJudgeMetric(judge_llm, C.RUBRIC)
            selector = JudgeWithRougeFloor(train, C.ROUGE_FLOOR, keep_current=args.keep_current)
        prompt_score_pairs, best_prompt_dev = trainer.fit(
            metric=judge,
            meta_prompt=SolGenMetaPrompt(guardrail=C.GUARDRAIL, concise=args.concise, line_limit=args.line_limit, history=args.history, crit_history=args.crit_history),
            critique_prompt=RCAPrompt(judge, meta_llm, C.RCA_BATCH_SIZE, top_bottom=(3, 2) if args.rca_top_bottom else None, show_rouge=not args.rca_no_rouge),
            num_examples_in_critique=C.NUM_EXAMPLES_IN_RCA,
            num_task_prompts_in_meta_prompt=C.OPRO_NUM_PROMPTS_IN_META_PROMPT if args.history else 1,
            num_few_shot_examples_in_meta_prompt=0,
            critique_selected_only=True,
            critique_candidates=args.crit_history,
            replace_current=True,
            select_next=selector,
            stop_score=None if args.no_stop else C.STOP_SCORE,
            **common,
        )
    else:  # the published methods, optimizing ROUGE-1 with 2 random reference examples in the meta-prompt
        crispo = args.method == "crispo"
        prompt_score_pairs, best_prompt_dev = trainer.fit(
            metric=Rouge1Fmeasure(),
            meta_prompt=CriSPOMetaPrompt() if crispo else OproJudgeMetaPrompt(),
            critique_prompt=SummarizationCritiquePrompt() if crispo else None,
            num_few_shot_examples_in_meta_prompt=2,
            few_shot_selection_criteria="random",
            **common,
        )
    final_prompt = best_prompt_dev or next(iter(prompt_score_pairs))

    loop_cost = {"task": tally(task_llm.records)}
    if judge_llm:
        loop_cost["judge"] = tally(judge_llm.records)
    for role, head in ROLE_HEADS.items():
        records = [r for r in meta_llm.records if r["head"].startswith(head)]
        if records:
            loop_cost[role] = tally(records)

    summary = {
        "method": args.method,
        "seed": args.seed,
        "args": vars(args),
        "optimization_signal": ("rubric judge + scaled ROUGE-1" if args.judge_rouge else "rubric judge + ROUGE-1 floor") if args.method == "poc" else "ROUGE-1",
        "final_prompt": str(final_prompt),
        "final_prompt_words": len(str(final_prompt).split()),
        "final_train_signal": prompt_score_pairs[final_prompt],
        "test_final": None if args.no_test else score_on_test(trainer, final_prompt, test, task_llm, f"{save_dir}/test-final.csv"),
        "test_initial": None if args.no_test else score_on_test(trainer, initial_prompt, test, task_llm, f"{save_dir}/test-initial.csv"),
        "loop_cost": loop_cost,
    }
    if args.meta_no_thinking:  # H35: Claude USD and meta calls beyond K per step (format / duplicate retries)
        pin, pout = PRICE[C.META_MODEL]
        summary["claude_usd"] = round(sum(r["prompt_tokens"] * pin + r["completion_tokens"] * pout for r in meta_llm.records) / 1e6, 3)
        opt = sum(loop_cost[r]["calls"] for r in ["opro_optimizer", "crispo_optimizer"] if r in loop_cost)
        summary["optimizer_extra_calls"] = opt - C.K * args.steps
    if selector:
        summary["selection"] = selector.history
    with open(f"{save_dir}/summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
