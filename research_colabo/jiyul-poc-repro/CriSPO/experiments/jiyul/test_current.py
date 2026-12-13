# Test ROUGE of the current prompt at every step (2026-11-06 사용자 요청: 스텝별 test 그래프), for logging only.
# The current prompt is replayed from prompts.json with the keep_current rule (max selection score, a candidate wins
# a tie) and checked against the selector's record. Prompts already scored on test (dev_test.json or a
# test_dev_top output) are reused; the rest are scored now.
#   python -m experiments.jiyul.test_current RUN_DIR [RUN_DIR ...] [--steps 50]
import argparse
import asyncio
import json
import os
from concurrent.futures import ThreadPoolExecutor

from experiments import cdroot
from crispo.llms.openai_compat import OpenAICompatLLM
from crispo.trainer.trainer import Trainer
from experiments.jiyul import config as C
from experiments.jiyul.compare import score_on_test
from experiments.jiyul.run import load_samsum_train_dev_test
from experiments.summarization.task_prompt import SummarizationTaskPromptWithPlaceholder


def current_prompts(run, steps):
    by_step = {}
    for e in json.load(open(f"{run}/prompts.json")):
        by_step.setdefault(e["step"], []).append(e)
    cur, seq = by_step[0][0], []
    seq.append(cur)
    for t in range(1, steps + 1):
        cur = max(by_step.get(t, []) + [cur], key=lambda e: e["score"])
        seq.append(cur)
    chosen = [s["chosen_judge"] for s in json.load(open(f"{run}/summary.json"))["selection"][: steps + 1]]
    assert all(abs(e["score"] - c) < 1e-9 for e, c in zip(seq, chosen)), "replay differs from the selector record"
    return [e["prompt"] for e in seq]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--concurrency", type=int, default=64)
    args = parser.parse_args()

    cdroot()
    _, _, test = load_samsum_train_dev_test(random_seed=42)
    asyncio.get_event_loop().set_default_executor(ThreadPoolExecutor(args.concurrency))
    task_llm = OpenAICompatLLM(C.TASK_MODEL, C.TASK_URL, C.TASK_TOKENIZER, C.TASK_REASONING_EFFORT, temperature=0.0, concurrency=args.concurrency)
    for run in args.runs:
        known = {}
        for name in ["dev_test.json", "test-dev-first50.json"]:
            if os.path.exists(f"{run}/{name}"):
                known.update((e["prompt"], e["test"]) for e in json.load(open(f"{run}/{name}")))
        trainer, out = Trainer(run), []
        for step, prompt in enumerate(current_prompts(run, args.steps)):
            if prompt not in known:
                known[prompt] = score_on_test(trainer, SummarizationTaskPromptWithPlaceholder(prompt), test, task_llm, f"{run}/test-current-step{step:03}.csv")
                print(run, step, round(known[prompt]["rouge"]["rouge1"], 4), flush=True)
            out.append({"step": step, "test": known[prompt], "prompt": prompt})
        with open(f"{run}/test-current.json", "w") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
