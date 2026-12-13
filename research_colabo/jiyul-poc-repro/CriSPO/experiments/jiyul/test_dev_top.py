# Score each run's dev top-k prompts on test (spec "dev 상위 5개 test 평가"): does the dev best also win on test?
# The dev best is re-scored too, so its gap to the run's own test-final shows re-run noise.
#   python -m experiments.jiyul.test_dev_top RUN_DIR [RUN_DIR ...] --k 5
import argparse
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor

from experiments import cdroot
from crispo.llms.openai_compat import OpenAICompatLLM
from crispo.trainer.trainer import Trainer
from experiments.jiyul import config as C
from experiments.jiyul.compare import score_on_test
from experiments.jiyul.run import load_samsum_train_dev_test
from experiments.summarization.task_prompt import SummarizationTaskPromptWithPlaceholder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--max-step", type=int, default=None, help="only prompts scored on dev up to this step, e.g. a 100-step run cut at 50 (spec 10.28)")
    parser.add_argument("--out", default="test-devtop", help="output file stem")
    args = parser.parse_args()

    cdroot()
    _, _, test = load_samsum_train_dev_test(random_seed=42)
    asyncio.get_event_loop().set_default_executor(ThreadPoolExecutor(args.concurrency))
    task_llm = OpenAICompatLLM(C.TASK_MODEL, C.TASK_URL, C.TASK_TOKENIZER, C.TASK_REASONING_EFFORT, temperature=0.0, concurrency=args.concurrency)
    for run in args.runs:
        best = {}  # a prompt can be scored on dev several times (kept prompts); rank by its best, as the final pick does
        for e in json.load(open(f"{run}/prompts_dev.json")):
            if args.max_step is not None and e["step"] > args.max_step:
                continue
            if e["prompt"] not in best or e["score"] > best[e["prompt"]]["score"]:
                best[e["prompt"]] = e
        top = sorted(best.values(), key=lambda e: -e["score"])[: args.k]
        trainer = Trainer(run)
        results = []
        for rank, e in enumerate(top, 1):
            prompt = SummarizationTaskPromptWithPlaceholder(e["prompt"])
            test_scores = score_on_test(trainer, prompt, test, task_llm, f"{run}/{args.out}{rank}.csv")
            results.append({"dev_rank": rank, "dev_step": e["step"], "dev_score": e["score"], "words": len(e["prompt"].split()), "test": test_scores, "prompt": e["prompt"]})
            print(run, rank, e["step"], round(e["score"], 4), round(test_scores["rouge"]["rouge1"], 4), flush=True)
        with open(f"{run}/{args.out}.json", "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
