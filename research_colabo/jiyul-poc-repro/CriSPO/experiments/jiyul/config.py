# Settings for the Jiyul PoC reproduction. See ../../../구현 명세.md.
# Values marked [An] are assumptions listed in section 5 of the spec; everything else is stated in the
# PoC figure / call or fixed by the spec.
import os

from experiments.summarization.constants import ARTICLE_PLACEHOLDER

_HUB = os.environ.get("HF_HUB_CACHE") or os.path.join(
    os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub"
)

# Models (2026-12-04: gpt-oss-120b/20b replaced; earlier spec 10.x runs used gpt-oss and are not directly comparable)
META_MODEL = "claude-sonnet-4-6"  # Claude API: RCA + Solution Generation (meta_llm) and the judge
TASK_MODEL = "llama-3.1-8b-instruct"  # task_llm, served by ../../../serve/start_servers.sh
TASK_URL = os.environ.get("TASK_URL", "http://localhost:8002/v1")  # experiment session 2 uses its own server (:8003)
TASK_TOKENIZER = f"{_HUB}/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659/tokenizer.json"
REASONING_EFFORT = "medium"  # [A14] meta_llm (adaptive thinking); the judge runs without thinking so it can use temperature 0
TASK_REASONING_EFFORT = None  # Llama 3.1 is not a reasoning model
META_TEMPERATURE = 1.0  # [A8]

# Loop
STOP_SCORE = 0.95  # figure: score >= 95 (judge 0-100 mapped to 0-1)
K = 3  # [A5] candidates per step
MAX_STEPS = 10  # [A6]
TRAIN_SIZE, DEV_SIZE, TEST_SIZE = 200, 100, 500  # [A2] 50/50/100 left score noise (~0.01) above the effects (spec 10.10)
NUM_EXAMPLES_IN_RCA = TRAIN_SIZE  # [A2] RCA reads the eval results of every train example (spec 10.13)
RCA_BATCH_SIZE = 50  # 200 results do not fit in 32k: RCA runs per batch of 50, then one call merges the analyses
ROUGE_FLOOR = 0.01  # selection drops candidates whose train ROUGE-1 is more than this below the current prompt's (spec 10.14); run-to-run noise is ~0.004
ROUGE_WEIGHT, ROUGE_SCALE = 0.5, 2.5  # --judge-rouge selection signal (spec 10.17): scale = initial prompt train judge 0.863 / ROUGE-1 0.341
OPRO_NUM_PROMPTS_IN_META_PROMPT = 20  # [A9] OPRO paper default trajectory length

# Content (service-specific in the PoC, research settings here)
GUARDRAIL = ""  # [A11] empty in v0
RUBRIC = {  # [A4] first two are stated in the figure, last three are assumed
    "clarity": "The summary is easy to understand on a single read.",
    "conciseness": "The summary contains no unnecessary words, repetition or filler.",
    "faithfulness": "Every statement in the summary is supported by the dialogue.",
    "coverage": "The summary includes the key information of the dialogue.",
    "coherence": "The summary is well-structured and reads as a connected whole.",
}
INITIAL_PROMPT = f"Here is a document:\n\n{ARTICLE_PLACEHOLDER}\n\nWrite a summary within <summary> tags for it."  # CriSPO SAMSum runner
