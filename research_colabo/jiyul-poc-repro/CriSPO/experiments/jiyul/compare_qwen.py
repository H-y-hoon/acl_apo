# H30 stage-2 baselines (design card jiyul-poc-repro/design_cards/H30.md, "2단계 준비: 비교 기준선"):
# runs compare.py (OPRO / CriSPO) with the local Qwen3.8-27B (:8004) as meta_llm instead of the Claude API,
# without editing compare.py. Three swaps in the compare module's namespace before calling its main():
#   - AnthropicLLM -> QwenLLM (qwen_backend adapter; thinking on = model-card sampling, no max_tokens cap)
#   - output folder  compare_sonnet46_llama8b/<name>  ->  compare_sonnet46_llama8b/<name>_qwen_plain
#     (Trainer's save_dir and compare's own open() calls both go through redirect())
#   - score_on_test -> no-op: test is not touched here (summary.json gets test_final/test_initial = null)
# Usage (from CriSPO/):
#   ../.venv/bin/python -m experiments.jiyul.compare_qwen --method opro --steps 15 [--debug]
import builtins
import sys

from crispo.llms import LargeLanguageModel
from crispo.trainer.trainer import Trainer
from experiments.jiyul import compare
from experiments.jiyul.qwen_backend import _Messages

BASE, SUFFIX = "data/experiments/jiyul/compare_sonnet46_llama8b/", "_qwen_plain"


def redirect(path):
    head, sep, rest = str(path).partition(BASE)
    if not sep:
        return path
    folder, slash, tail = rest.partition("/")
    return f"{head}{BASE}{folder}{SUFFIX}{slash}{tail}"


class QwenLLM(LargeLanguageModel):
    """Drop-in for AnthropicLLM (same constructor); records the fields tally() reads.
    content_tokens = completion_tokens: the server does not split out thinking tokens."""

    def __init__(self, model, effort=None, thinking=False, temperature=1.0, max_new_tokens=16000, concurrency=16, max_retries=10):
        super().__init__(max_new_tokens=max_new_tokens, temperature=temperature, concurrency=concurrency)
        self.thinking, self.messages, self.records = thinking, _Messages(), []

    def generate(self, prompt):
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        r = self.messages.create(max_tokens=self.max_new_tokens, messages=messages,
                                 thinking={"type": "adaptive"} if self.thinking else None,
                                 extra_body={"temperature": self.temperature})
        self.records.append({"head": messages[-1]["content"][:80], "prompt_tokens": r.usage.input_tokens,
                             "completion_tokens": r.usage.output_tokens, "content_tokens": r.usage.output_tokens,
                             "finish_reason": r.stop_reason})  # list.append is atomic under the GIL
        return r.content[0].text


if __name__ == "__main__":
    compare.AnthropicLLM = QwenLLM
    compare.Trainer = lambda save_dir: Trainer(redirect(save_dir))
    compare.open = lambda path, *a, **k: builtins.open(redirect(path), *a, **k)
    compare.score_on_test = lambda *a, **k: None
    sys.argv[0] = "compare_qwen.py"  # tags the qwen_usage.jsonl rows of this run
    compare.main()
