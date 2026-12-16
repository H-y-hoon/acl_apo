"""Swap the Stage 2-B-2 C/D optimizer to local Qwen, preserving evaluation."""

from collections import Counter
from contextlib import closing
import fcntl
from http.client import HTTPConnection
import logging
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from stage2b2_edit import run as edit

echo, prior, fixed3 = edit.echo, edit.prior, edit.echo.fixed3
load, freeze, require = edit.load, edit.freeze, edit.require
OUT = edit.ROOT / "logs/stage2b2_qwen_cd"
OPTIMIZER = OUT / "optimizer"
SOURCES = {"C": edit.OUT, "D": edit.ROOT / "logs/stage2b2_d"}
ARMS = tuple(SOURCES)
QWEN_URL = "http://localhost:8004/v1"
QWEN_CHECKPOINT = "Qwen/Qwen3.8-27B-FP8"
QWEN_SETTINGS = {
    "model": "qwen3.8-27b",
    "temperature": 1.0,
    "max_tokens": 512,
    "seed": 35,
    "chat_template_kwargs": {"enable_thinking": False},
}
USAGE_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")


def prepare():
    source_requests = {arm: folder / "optimizer/requests.json" for arm, folder in SOURCES.items()}
    train_sample = SOURCES["C"] / "train/sample.json"
    train_summaries = SOURCES["C"] / "train/summaries.json"
    samples = load(train_sample)["samples"]
    summaries = load(train_summaries)
    require(len({row["id"] for row in samples}) == len(samples) == len(summaries) == 32
            and [row["number"] for row in samples] == list(range(1, 33)), "Invalid source practice sample")
    examples = prior.read_fixed_examples()
    expected = {
        "starting_task_instruction": fixed3.config.INITIAL_PROMPT,
        "demonstrations": examples,
        "output_format_instruction": echo.OUTPUT_CONSTRAINT,
        "practice_records": [{"dialogue": row["dialogue"], "generated_summary": summaries[f"{n:03d}"]}
                             for n, row in enumerate(samples, 1)],
    }
    requests, integrity = {}, {}
    for arm, path in source_requests.items():
        source = load(path)[arm]
        require(source.keys() == edit.OPTIMIZER_SETTINGS.keys() | {"system", "messages"}
                and all(source[key] == value for key, value in edit.OPTIMIZER_SETTINGS.items()),
                f"Unexpected original optimizer settings for {arm}")
        user, = source["messages"]
        require(user.keys() == {"role", "content"} and user["role"] == "user", f"Invalid {arm} user message")
        parsed = prior.load_json(user["content"])
        feedback = [row.pop("recommendation") for row in parsed["practice_records"] if "recommendation" in row]
        require(len(feedback) == {"C": 3, "D": 0}[arm]
                and all(row.keys() == {"action", "include", "remove"} and row["action"] == "replace"
                        and row["include"].strip() and row["remove"].strip() for row in feedback),
                f"Unexpected source recommendations for {arm}")
        require(prior.json_bytes(parsed) == prior.json_bytes(expected),
                f"Optimizer input differs from the fixed records and demonstrations for {arm}")
        messages = [{"role": "system", "content": source["system"]}, user]
        requests[arm] = {**QWEN_SETTINGS, "messages": messages}
        integrity[arm] = {
            "source_requests_sha256": prior.file_hash(path),
            "system_sha256": fixed3.sha256(source["system"].encode()),
            "user_sha256": fixed3.sha256(user["content"].encode()),
            "feedback_count": len(feedback),
            "request_body_sha256": fixed3.sha256(prior.json_bytes(requests[arm])),
        }
    freeze(OPTIMIZER / "requests.json", requests)
    saved = load(OPTIMIZER / "requests.json")
    for arm, path in source_requests.items():
        source = load(path)[arm]
        system, user = saved[arm]["messages"]
        require(system["content"].encode() == source["system"].encode()
                and user["content"].encode() == source["messages"][0]["content"].encode(),
                f"Stored optimizer text differs from source for {arm}")
    freeze(OUT / "input_audit.json", {
        "conditions": integrity, "train_records_verified": len(samples), "demonstrations_verified": len(examples),
        "common_input_sha256": fixed3.sha256(prior.json_bytes(expected)),
        "train_sample_sha256": prior.file_hash(train_sample),
        "train_summaries_sha256": prior.file_hash(train_summaries),
        "optimizer_requests_sha256": prior.file_hash(OPTIMIZER / "requests.json"),
    })
    return saved


def call_once(arm, request):
    directory = OPTIMIZER / arm
    if directory.exists():
        return
    directory.mkdir(mode=0o700)
    body = prior.json_bytes(request)
    freeze(directory / "started.json", {
        "started_at_utc": prior.utc_now(), "request_body_sha256": fixed3.sha256(body),
    })
    print(f"Qwen {arm} 최초 요청", flush=True)
    start = time.monotonic()
    try:
        with closing(HTTPConnection("localhost", 8004, timeout=600)) as client:
            client.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            response = client.getresponse()
            raw = response.read()
            status = {"http_status": response.status, "request_id": response.getheader("x-request-id"),
                      "response_sha256": fixed3.sha256(raw)}
            edit.audit.save_new(directory / "response.body", raw)
    except (OSError, TimeoutError) as error:
        status = {"error_type": type(error).__name__}
    freeze(directory / "status.json", {
        **status, "completed_at_utc": prior.utc_now(), "elapsed_seconds": round(time.monotonic() - start, 3),
    })
    print(f"Qwen {arm} 요청 종료 ({status.get('http_status', status.get('error_type'))})", flush=True)


def optimizer_result(arm, audit):
    directory = OPTIMIZER / arm
    status = load(directory / "status.json")
    require(load(directory / "started.json")["request_body_sha256"] == audit["request_body_sha256"],
            f"Qwen {arm} request hash differs")
    require(status.get("http_status") == 200
            and prior.file_hash(directory / "response.body") == status["response_sha256"],
            f"Qwen {arm} failed or its response hash differs")
    result = load(directory / "response.body")
    choice, = result["choices"]
    usage = {key: result["usage"][key] for key in USAGE_KEYS}
    require(all(type(value) is int and value >= 0 for value in usage.values())
            and usage["prompt_tokens"] > 0 and usage["completion_tokens"] <= QWEN_SETTINGS["max_tokens"]
            and usage["prompt_tokens"] + usage["completion_tokens"] == usage["total_tokens"],
            f"Invalid optimizer token usage for {arm}")
    return result, choice, {"attempts": 1, **status, "response_id": result["id"], "model": result["model"],
                            "finish_reason": choice["finish_reason"], "tokens": usage,
                            "external_api_estimated_usd": 0, "gpu_cost_usd": None}


def parse_instruction(arm, result, choice):
    require(result["model"] == QWEN_SETTINGS["model"] and choice["finish_reason"] == "stop",
            f"Unexpected optimizer model or termination for {arm}")
    message = choice["message"]
    require(isinstance(message["content"], str) and not message.get("reasoning") and not message.get("reasoning_content"),
            f"Unexpected optimizer message for {arm}")
    content, _, _ = edit.decompose.pilot.normalize_review_content(message["content"])
    try:
        document = prior.load_json(content)
    except ValueError as error:
        raise fixed3.StageError(f"Qwen {arm} did not return a JSON object.") from error
    require(isinstance(document, dict) and set(document) == {"analysis", "instruction"}
            and all(isinstance(value, str) and value.strip() for value in document.values()),
            f"Unexpected optimizer fields for {arm}")
    sentence = document["instruction"]
    require(sentence == sentence.strip() and len(sentence.splitlines()) == 1
            and sentence.endswith((".", "!", "?")) and "`" not in sentence,
            f"Qwen {arm} has no valid instruction sentence.")
    return sentence


def optimize():
    requests = prepare()
    for arm, request in requests.items():
        call_once(arm, request)
    audit = load(OUT / "input_audit.json")["conditions"]
    rows, results, tokens = {}, {}, Counter(dict.fromkeys(USAGE_KEYS, 0))
    for arm in ARMS:
        try:
            result, choice, rows[arm] = optimizer_result(arm, audit[arm])
        except (fixed3.StageError, FileNotFoundError) as error:
            print(f"Qwen {arm} 응답 검증 실패 ({type(error).__name__})", flush=True)
            rows[arm] = {"attempts": 1}
            status = OPTIMIZER / arm / "status.json"
            if status.exists():
                rows[arm].update(load(status))
            continue
        tokens.update(rows[arm]["tokens"])
        results[arm] = result, choice
    freeze(OPTIMIZER / "usage.json", {
        "calls": len(rows), "tokens": dict(tokens), "conditions": rows,
        "external_api_estimated_usd": 0, "gpu_cost_usd": None,
        "url": QWEN_URL, "checkpoint": QWEN_CHECKPOINT, "model_settings": QWEN_SETTINGS,
    })
    require(list(results) == list(ARMS), "Both optimizer responses are required for the paired run")
    edits = {arm: parse_instruction(arm, *results[arm]) for arm in ARMS}
    freeze(OUT / "instructions.json", edits)
    print(f"Qwen 지시문 C/D 고정 · SHA-256 {prior.file_hash(OUT / 'instructions.json')}", flush=True)


def main():
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    OUT.mkdir(mode=0o700, exist_ok=True)
    OPTIMIZER.mkdir(mode=0o700, exist_ok=True)
    edit.OUT = echo.OUT = fixed3.OUT = OUT
    edit.OPTIMIZER = OPTIMIZER
    edit.ARMS = ARMS
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        optimize()


if __name__ == "__main__":
    try:
        main()
    except (fixed3.StageError, prior.StageError) as error:
        sys.exit(str(error))
