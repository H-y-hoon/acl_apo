# Few-shot baseline (spec 10.51): the start prompt P0 plus k gold train examples shown to the task model, no
# optimization, scored on test 500 with ROUGE-1. Tests whether a few examples alone move the 8B toward the reference
# style (short, gist-first) that label-free loops could not find (spec 10.46-10.50). Examples are nested: the k=3 set
# contains the k=1 set. No Claude calls.
#   ../.venv/bin/python -m experiments.jiyul.fewshot_baseline
import json
import os
import random

from openai import OpenAI

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_pilot as M
from experiments.jiyul.metamorphic_loop import test_score
from experiments.jiyul.run import load_samsum_train_dev_test

KS = [0, 1, 3, 5]
MAX_EX_WORDS = 120  # keep example dialogues short so k=5 stays a reasonable input
OUT = "data/experiments/jiyul/fewshot_baseline"


def with_examples(prompt, examples):
    if not examples:
        return prompt
    shots = "\n\n".join(f"<example>\n{e.x}\n<summary>{e.y}</summary>\n</example>" for e in examples)
    return f"{prompt}\n\nExamples of dialogues and their summaries:\n\n{shots}\n\nNow summarize this dialogue:"


def main():
    cdroot()
    os.makedirs(OUT, exist_ok=True)
    train, _, test = load_samsum_train_dev_test(42)
    pool = [e for e in train[100:] if len(e.x.split()) <= MAX_EX_WORDS]  # outside the loops' train 100
    examples = random.Random(42).sample(pool, max(KS))
    p0 = json.load(open(f"{M.OUT}/prompts.json"))["P0"]
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
    res = {}
    for k in KS:
        res[k] = test_score(task, with_examples(p0, examples[:k]), test, f"{OUT}/test_scores.json")
        print(k, res[k], flush=True)
    gold_words = sum(len(e.y.split()) for e in test) / len(test)
    json.dump({"results": res, "test_gold_words": gold_words, "examples": [{"x": e.x, "y": e.y} for e in examples]},
              open(f"{OUT}/summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
