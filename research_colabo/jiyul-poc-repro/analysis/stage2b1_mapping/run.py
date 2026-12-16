"""Map frozen validation facts to the extracted Stage 1 condition B summaries."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
from hashlib import sha256
import logging
import os
from pathlib import Path
import re
import sys
import time

from anthropic import APIConnectionError, APIStatusError, Anthropic

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from stage21_importance import run as rubric
from stage2a_full_labels import run as audit

ROOT = HERE.parents[1]
QWEN = ROOT / "logs/stage2a_full_qwen"
ECHO = ROOT / "logs/stage1_echo"
OUT = ROOT / "logs/stage2b1_mapping"
ORDINALS = tuple(f"{number:03d}" for number in range(1, 301))
MAX_ATTEMPTS = 5


def prepare_inputs():
    seal = audit.read_json(QWEN / "qwen_seal.json")
    source = {}
    for name in ("sample", "facts"):
        raw = (QWEN / f"{name}.json").read_bytes()
        rubric.require(sha256(raw).hexdigest() == seal[f"{name}_sha256"], f"{name} 봉인 불일치")
        source[name] = rubric.load_json(raw)

    samples, facts = source["sample"]["samples"], source["facts"]
    validation_ids = audit.read_json(ECHO / "validation_ids.json")
    rubric.require(
        len(validation_ids) == len(set(validation_ids)) == len(ORDINALS)
        and validation_ids == [sample["id"] for sample in samples]
        and [sample["number"] for sample in samples] == list(range(1, 301))
        and list(facts) == list(ORDINALS),
        "validation ID 또는 순번 불일치",
    )
    for n, group in facts.items():
        ids = [fact["id"] for fact in group]
        rubric.require(
            ids
            and len(ids) == len(set(ids))
            and all(re.fullmatch(r"F[1-9][0-9]*", id_) for id_ in ids)
            and all(
                set(fact) == {"id", "statement"}
                and isinstance(fact["statement"], str)
                and fact["statement"].strip()
                for fact in group
            ),
            f"{n} 사실 구조 불일치",
        )

    frozen_generation = audit.read_json(ECHO / "generation_frozen.json")
    generation = (ECHO / "generations.jsonl").read_bytes()
    rows = generation.splitlines()
    rubric.require(
        frozen_generation == {"n": 900, "sha256": sha256(generation).hexdigest()}
        and len(rows) == 900,
        "Llama 생성 봉인 불일치",
    )
    by_id = {}
    for row in map(rubric.load_json, rows):
        if row["condition"] == "B":
            id_, summary = row["id"], row["summary"]
            rubric.require(
                id_ not in by_id and isinstance(summary, str) and summary.strip(),
                "Llama B ID 중복 또는 추출 요약 누락",
            )
            by_id[id_] = summary
    rubric.require(list(by_id) == validation_ids, "Llama B validation ID 또는 순서 불일치")
    summaries = {
        n: by_id[id_] for n, id_ in zip(ORDINALS, validation_ids, strict=True)
    }
    audit.freeze_json(OUT / "summaries.json", summaries)
    return facts, summaries, {
        "condition": "B",
        "sample_sha256": seal["sample_sha256"],
        "facts_sha256": seal["facts_sha256"],
        "generations_sha256": frozen_generation["sha256"],
        "summaries_sha256": rubric.file_hash(OUT / "summaries.json"),
    }


def judge_request(facts, summary):
    prompt = (rubric.HERE / "claude_prompt.txt").read_text(encoding="utf-8")
    prompt = prompt.replace("human reference summary", "generated summary")
    prompt = prompt.replace("reference summary", "summary")
    content = rubric.json_bytes({"summary": summary, "facts": facts}).decode()
    return {
        **rubric.SONNET_SETTINGS,
        "system": prompt,
        "messages": [{"role": "user", "content": content}],
    }


def send_one(out, n, request, facts, summary, client, dispatch):
    attempts = out / "attempts" / n
    attempts.mkdir(parents=True, mode=0o700, exist_ok=True)
    last = max((int(path.name) for path in attempts.iterdir()), default=0)
    sdk_request = {key: value for key, value in request.items() if key != "temperature"}
    for offset in range(MAX_ATTEMPTS):
        if not dispatch.wait():
            return False
        current = attempts / f"{last + offset + 1:04d}"
        current.mkdir(mode=0o700)
        audit.freeze_json(current / "started.json", {"started_at_utc": rubric.utc_now()})
        try:
            raw = client.messages.with_raw_response.create(
                **sdk_request, extra_body={"temperature": request["temperature"]},
            )
        except APIStatusError as error:
            status = error.status_code
            delay = audit.retry_after(error.response.headers, 2 ** (offset + 2))
            retryable = status in {408, 409, 429} or status >= 500
            audit.freeze_json(current / "status.json", {
                "http_status": status,
                "error_type": type(error).__name__,
                "request_id": error.request_id,
                "retry_after_seconds": delay if retryable else None,
                "setting_mentions": [
                    field for field in ("workspace", "temperature", "thinking", "model", "cache")
                    if field in str(error).lower()
                ],
            })
            print(f"Claude 표본 {n} HTTP {status} 오류", flush=True)
            if not retryable:
                dispatch.stop()
                return False
            if status == 429:
                dispatch.pause(delay)
            else:
                time.sleep(min(delay, 60))
            continue
        except APIConnectionError as error:
            audit.freeze_json(current / "status.json", {"error_type": type(error).__name__})
            print(f"Claude 표본 {n} 연결 오류", flush=True)
            time.sleep(2 ** offset)
            continue

        body = current / "response.body"
        audit.save_new(body, raw.http_response.content)
        result = audit.inspect_response(body, facts, summary)
        audit.freeze_json(current / "status.json", {
            "http_status": raw.http_response.status_code,
            "request_id": raw.http_response.headers.get("request-id"),
            **{key: value for key, value in result.items() if key != "labels"},
        })
        if result.get("cache_found"):
            dispatch.stop()
            print(f"Claude 표본 {n} 캐시 사용 발견", flush=True)
            return False
        if "labels" in result:
            return True
        print(f"Claude 표본 {n} 응답 검증 오류", flush=True)
    return False


def scan(out, facts, summaries):
    labels, quote_audit, tokens = {}, {}, Counter()
    cache_samples = []
    attempts = responses = 0
    for n in facts:
        for attempt in sorted((out / "attempts" / n).glob("[0-9]*")):
            attempts += 1
            body = attempt / "response.body"
            if not body.exists():
                continue
            responses += 1
            result = audit.inspect_response(body, facts[n], summaries[n])
            tokens.update(result.get("usage", {}))
            if result.get("cache_found"):
                cache_samples.append(n)
            if "labels" in result:
                rubric.require(n not in labels, f"{n} 유효 응답 중복")
                labels[n] = result["labels"]
                quote_audit[n] = {
                    "quote_issues": result["quote_issues"],
                    "in_order": result["in_order"],
                }
    usage = {
        "attempts": attempts,
        "responses": responses,
        "validated": len(labels),
        "tokens": dict(tokens),
        "estimated_noncache_usd": audit.estimated_usd(tokens),
        "cache_samples": cache_samples,
    }
    return labels, quote_audit, usage


def run_mapping(out, facts, summaries, provenance):
    """Judge each aligned fact list against the corresponding candidate summary."""
    rubric.require(list(facts) == list(summaries), "사실과 요약의 순번 불일치")
    requests = {n: judge_request(facts[n], summaries[n]) for n in facts}
    audit.freeze_json(out / "requests.json", requests)
    audit.freeze_json(out / "inputs.json", {
        **provenance,
        "requests_sha256": rubric.file_hash(out / "requests.json"),
        "settings": rubric.SONNET_SETTINGS,
    })
    existing, _, usage = scan(out, facts, summaries)
    rubric.require(not usage["cache_samples"], "보존된 응답에서 캐시 사용 발견")
    pending = [n for n in facts if n not in existing]
    print(f"Claude 유효 응답 {len(existing)}건, 신규 판정 대상 {len(pending)}건", flush=True)
    if pending:
        rubric.require(
            os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("ANTHROPIC_WORKSPACE_ID"),
            "상속된 Anthropic API 키 또는 workspace ID가 비어 있습니다",
        )
        logging.disable(logging.CRITICAL)
        dispatch = audit.Dispatch()
        with Anthropic(
            max_retries=0,
            timeout=180,
            default_headers={"anthropic-workspace-id": os.environ["ANTHROPIC_WORKSPACE_ID"]},
        ) as client:
            def judge(n):
                return send_one(out, n, requests[n], facts[n], summaries[n], client, dispatch)

            first = pending[0]
            first_ok = bool(existing) or judge(first)
            if first_ok:
                rest = pending if existing else pending[1:]
                with ThreadPoolExecutor(max_workers=audit.WORKERS) as pool:
                    futures = [pool.submit(judge, n) for n in rest]
                    completed = len(existing) or 1
                    for future in as_completed(futures):
                        completed += future.result()
                        if completed % 20 == 0 and future.result():
                            print(f"Claude 유효 응답 {completed}/{len(facts)}건", flush=True)
    labels, quote_audit, usage = scan(out, facts, summaries)
    print(
        f"Claude 유효 응답 {len(labels)}/{len(facts)}건, "
        f"호출 {usage['attempts']}건, 추정 비용 ${usage['estimated_noncache_usd']:.6f}",
        flush=True,
    )
    rubric.require(
        list(labels) == list(facts) and not usage["cache_samples"],
        "전체 판정이 미완료입니다. 개별 API 기록이 보존되어 재개할 수 있습니다",
    )
    audit.freeze_json(out / "usage.json", usage)
    audit.freeze_json(out / "audit.json", quote_audit)
    audit.freeze_json(out / "aggregate.json", {
        "dialogues": len(labels),
        "facts": sum(map(len, facts.values())),
        "labels": dict(sorted(Counter(label for item in labels.values() for label in item.values()).items())),
        "quote_issues": sum(len(item["quote_issues"]) for item in quote_audit.values()),
        "out_of_order_responses": sum(not item["in_order"] for item in quote_audit.values()),
    })
    audit.freeze_json(out / "labels.json", labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run"))
    args = parser.parse_args()
    os.umask(0o077)
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        facts, summaries, provenance = prepare_inputs()
        print(f"Llama B 요약 {len(summaries)}건과 사실 {sum(map(len, facts.values()))}개를 확인했습니다.", flush=True)
        if args.stage == "run":
            run_mapping(OUT, facts, summaries, provenance)


if __name__ == "__main__":
    try:
        main()
    except rubric.StageError as error:
        sys.exit(str(error))
