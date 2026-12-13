# H29 stage 0 (design card jiyul-poc-repro/design_cards/H29.md): APO_BACKEND=qwen switches the judge / optimizer
# from the Claude API to local Qwen3.8-27B-FP8 (:8004) without editing existing code.
# Launcher: it replaces metamorphic_loop.anth before the target module is imported, so every
# `from experiments.jiyul.metamorphic_loop import anth` and Loop() in that run gets the adapter:
#   APO_BACKEND=qwen ../.venv/bin/python -m experiments.jiyul.qwen_backend experiments.jiyul.hyp_h27 --wide-gates [...]
# Without APO_BACKEND=qwen the launcher runs the target module unchanged (Claude as before).
# Adapter: messages.create(model, max_tokens, messages, thinking=?, extra_body={"temperature": t}) -> object with
# .content (type "text" blocks), .usage (input_tokens, output_tokens), .model. With `thinking`: thinking on and the
# model card sampling (temperature 1.0, top_p 0.95, top_k 20), no max_tokens cap (the server fills the remaining
# context; 16000 + a long prompt can exceed the 32,768 context). Without: thinking off, the given temperature (default 0).
# The `model` argument is ignored. Usage (tokens, seconds; cost 0) goes to hyp/qwen_usage.jsonl.
import datetime
import json
import os
import runpy
import sys
import threading
import time
from types import SimpleNamespace

from openai import OpenAI

from experiments.jiyul.hyp_common import HYP

URL, MODEL = os.environ.get("QWEN_URL", "http://localhost:8004/v1"), "qwen3.8-27b"
USAGE = f"{HYP}/qwen_usage.jsonl"
_lock = threading.Lock()


class _Messages:
    def __init__(self):
        self.client = OpenAI(base_url=URL, api_key="EMPTY", timeout=1800, max_retries=10)

    def create(self, model=None, max_tokens=None, messages=None, thinking=None, extra_body=None, **_):
        if thinking:
            kw = {"temperature": 1.0, "top_p": 0.95, "extra_body": {"top_k": 20}}
        else:
            kw = {"temperature": (extra_body or {}).get("temperature", 0), "max_tokens": max_tokens,
                  "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
        t0 = time.time()
        r = self.client.chat.completions.create(model=MODEL, messages=messages, **kw)
        sec = time.time() - t0
        text = r.choices[0].message.content or ""
        u = SimpleNamespace(input_tokens=r.usage.prompt_tokens, output_tokens=r.usage.completion_tokens)
        with _lock, open(USAGE, "a") as f:
            f.write(json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds"), "script": sys.argv[0],
                                "thinking": bool(thinking), "in": u.input_tokens, "out": u.output_tokens,
                                "sec": round(sec, 2), "finish": r.choices[0].finish_reason}) + "\n")
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], usage=u, model=MODEL,
                               stop_reason=r.choices[0].finish_reason)


def qwen_client():
    return SimpleNamespace(messages=_Messages())


def install():
    """Replace metamorphic_loop.anth when APO_BACKEND=qwen; returns True if replaced."""
    if os.environ.get("APO_BACKEND") != "qwen":
        return False
    from experiments.jiyul import metamorphic_loop
    metamorphic_loop.anth = qwen_client
    return True


if __name__ == "__main__":
    target = sys.argv[1]
    sys.argv = [target] + sys.argv[2:]
    from experiments.jiyul import qwen_backend  # the importable instance (this file runs as __main__)
    print(f"qwen_backend: APO_BACKEND={os.environ.get('APO_BACKEND')} installed={qwen_backend.install()} -> {target}", flush=True)
    runpy.run_module(target, run_name="__main__", alter_sys=True)
