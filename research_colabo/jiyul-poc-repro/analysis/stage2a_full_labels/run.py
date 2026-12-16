"""Label the sealed stage 2-A validation set with the stage 2-1 Claude protocol."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import fcntl
from hashlib import sha256
import logging
import math
import os
from pathlib import Path
import re
import sys
from threading import Condition
import time

from anthropic import APIConnectionError, APIStatusError, Anthropic


HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent))
from stage21_importance import run as prior


ROOT = HERE.parents[1]
QWEN = ROOT / "logs/stage2a_full_qwen"
OUT = ROOT / "logs/stage2a_full_labels"
ORDINALS = tuple(f"{n:03d}" for n in range(1, 301))
ARMS = ("A", "B", "C")
WORKERS = 4
MAX_ATTEMPTS = 5


def read_json(path):
    return prior.load_json(path.read_bytes())


def save_new(path, body):
    """Publish a complete file once the bytes are on disk."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("xb") as stream:
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temporary, path)
    temporary.unlink()


def freeze_json(path, payload):
    encoded = prior.json_bytes(payload)
    if path.exists():
        prior.require(path.read_bytes() == encoded, f"기존 {path.name}의 내용이 현재 실행과 다릅니다.")
    else:
        save_new(path, encoded)


def verify_qwen_seal(approved_seal_hash):
    raw_seal = (QWEN / "qwen_seal.json").read_bytes()
    prior.require(sha256(raw_seal).hexdigest() == approved_seal_hash, "승인한 Qwen 봉인 해시가 다릅니다.")
    seal = prior.load_json(raw_seal)
    prior.require(seal["request_count"] == seal["validated_response_count"] == len(ORDINALS) * len(ARMS),
                  "Qwen 봉인의 중요도 응답 900건이 완전하지 않습니다.")
    sealed_at = datetime.fromisoformat(seal["sealed_at_utc"])
    prior.require(sealed_at.utcoffset() is not None and sealed_at.utcoffset().total_seconds() == 0,
                  "Qwen 봉인 일시가 UTC 형식이 아닙니다.")
    data = {}
    for name in ("sample", "facts", "scores"):
        raw = (QWEN / f"{name}.json").read_bytes()
        prior.require(sha256(raw).hexdigest() == seal[f"{name}_sha256"], f"Qwen {name} 봉인 해시가 다릅니다.")
        data[name] = prior.load_json(raw)

    samples, facts, scores = data["sample"]["samples"], data["facts"], data["scores"]
    ids = read_json(ROOT / "logs/stage1_echo/validation_ids.json")
    prior.require(len(samples) == len(ids) == len(set(ids)) == len(ORDINALS)
                  and [sample["id"] for sample in samples] == ids
                  and [sample["number"] for sample in samples] == list(range(1, 301)),
                  "봉인된 표본의 ID 또는 순서가 Stage 1과 다릅니다.")
    prior.require(list(facts) == list(scores) == list(ORDINALS), "사실 또는 점수의 표본 순서가 다릅니다.")
    for n in ORDINALS:
        fact_ids = [fact["id"] for fact in facts[n]]
        prior.require(fact_ids and len(fact_ids) == len(set(fact_ids))
                      and all(isinstance(id_, str) and re.fullmatch(r"F[1-9][0-9]*", id_) for id_ in fact_ids)
                      and all(set(fact) == {"id", "statement"} and isinstance(fact["statement"], str)
                              and fact["statement"].strip() for fact in facts[n]),
                      f"표본 {n}의 사실 번호 또는 본문이 유효하지 않습니다.")
        prior.require(set(scores[n]) == set(ARMS), f"표본 {n}의 세 조건 점수가 완전하지 않습니다.")
        for arm in ARMS:
            arm_scores = scores[n][arm]
            prior.require(list(arm_scores) == fact_ids
                          and all(type(score) is int and 0 <= score <= 3 for score in arm_scores.values()),
                          f"표본 {n}의 조건 {arm}에서 사실 번호 또는 점수에 문제가 있습니다.")
    return samples, facts


def read_references(samples, revision):
    validation = prior.pilot.SNAPSHOTS / revision / "validation.csv"
    target_ids = {sample["id"] for sample in samples}
    references = {}
    with validation.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["id"] in target_ids:
                prior.require(row["id"] not in references and row["summary"].strip(),
                              "선정된 validation 참조요약이 비어 있거나 중복됩니다.")
                references[row["id"]] = row["summary"]
    prior.require(set(references) == target_ids, "validation 참조요약 300개가 완전하지 않습니다.")
    return {n: references[sample["id"]] for n, sample in zip(ORDINALS, samples, strict=True)}


def request_for(prompt, facts, reference):
    content = prior.json_bytes({"reference_summary": reference, "facts": facts}).decode()
    return {**prior.SONNET_SETTINGS, "system": prompt, "messages": [{"role": "user", "content": content}]}


def response_usage(response):
    usage = response["usage"]
    names = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    counts = {name: usage.get(name) for name in names}
    counts = {name: 0 if value is None and name.startswith("cache_") else value
              for name, value in counts.items()}
    prior.require(all(type(value) is int and value >= 0 for value in counts.values()),
                  "Claude 토큰 사용량 값이 유효하지 않습니다.")
    return counts


def estimated_usd(usage):
    return (prior.SONNET_INPUT_PRICE * usage["input_tokens"]
            + prior.SONNET_OUTPUT_PRICE * usage["output_tokens"]) / 1_000_000


def has_cache(usage):
    return bool(usage["cache_creation_input_tokens"] or usage["cache_read_input_tokens"])


def load_reused(prior_manifest, samples, requests, facts, references):
    by_id = {sample["id"]: n for n, sample in zip(ORDINALS, samples, strict=True)}
    old_requests = read_json(prior.PRIVATE / "claude_requests.json")
    old_labels = read_json(prior.PRIVATE / "labels.json")
    prior.require(list(old_requests) == list(old_labels) == list(prior.ORDINALS),
                  "2-1의 보존된 Claude 요청 또는 판정 20건이 완전하지 않습니다.")
    reused = {}
    for previous, sample in zip(prior.ORDINALS, prior_manifest["samples"], strict=True):
        n = by_id[sample["id"]]
        prior.require(prior.json_bytes(old_requests[previous]) == prior.json_bytes(requests[n]),
                      f"표본 {n}의 현재 Claude 요청이 2-1 보존 요청과 다릅니다.")
        source = prior.PRIVATE / "claude" / f"{previous}.response.json"
        raw = source.read_bytes()
        response = prior.load_json(raw)
        labels, quote_issues, in_order = prior.parse_sonnet(response, facts[n], references[n])
        prior.require(not has_cache(response_usage(response))
                      and list(old_labels[previous].items()) == list(labels.items()),
                      f"표본 {n}의 2-1 판정 또는 캐시 검증에 실패했습니다.")
        reused[n] = {"source_ordinal": previous, "response_sha256": sha256(raw).hexdigest(),
                     "request_sha256": sha256(prior.json_bytes(old_requests[previous])).hexdigest(),
                     "labels": labels, "quote_issues": quote_issues, "in_order": in_order}
    prior.require(len(reused) == 20, "2-1에서 정확히 20개 표본의 판정을 검증하지 못했습니다.")
    return reused


def inspect_response(path, facts, reference):
    result = {}
    try:
        response = read_json(path)
        usage = response_usage(response)
        result["usage"] = usage
        result["estimated_noncache_usd"] = estimated_usd(usage)
        result["cache_found"] = has_cache(usage)
        if not result["cache_found"]:
            labels, quote_issues, in_order = prior.parse_sonnet(response, facts, reference)
            result.update(labels=labels, quote_issues=quote_issues, in_order=in_order)
    except (prior.StageError, ValueError, TypeError, KeyError, AttributeError, IndexError) as error:
        result["validation_error_type"] = type(error).__name__
        if isinstance(error, prior.StageError):
            result["validation_error"] = str(error)
    return result


def retry_after(headers, fallback):
    for header, unit in (("retry-after-ms", 0.001), ("retry-after", 1)):
        value = headers.get(header)
        if not value:
            continue
        try:
            seconds = float(value) * unit
        except ValueError:
            if header != "retry-after":
                continue
            try:
                seconds = (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                continue
        if math.isfinite(seconds):
            return max(seconds, 0)
    return fallback


class Dispatch:
    def __init__(self):
        self.condition = Condition()
        self.until = 0.0
        self.stopped = False

    def wait(self):
        with self.condition:
            while not self.stopped:
                remaining = self.until - time.monotonic()
                if remaining <= 0:
                    return True
                self.condition.wait(min(remaining, 60))
            return False

    def pause(self, seconds):
        with self.condition:
            self.until = max(self.until, time.monotonic() + seconds)

    def stop(self):
        with self.condition:
            self.stopped = True
            self.condition.notify_all()


def label_one(n, request, facts, reference, client, dispatch):
    attempts = OUT / "attempts" / n
    attempts.mkdir(parents=True, mode=0o700, exist_ok=True)
    last = max((int(path.name) for path in attempts.iterdir() if path.is_dir()), default=0)
    sdk_request = {key: value for key, value in request.items() if key != "temperature"}
    for offset in range(MAX_ATTEMPTS):
        if not dispatch.wait():
            return
        current = attempts / f"{last + offset + 1:04d}"
        current.mkdir(mode=0o700)
        freeze_json(current / "started.json", {"started_at_utc": prior.utc_now()})
        try:
            raw = client.messages.with_raw_response.create(
                **sdk_request, extra_body={"temperature": request["temperature"]},
            )
        except APIStatusError as error:
            status = error.status_code
            delay = retry_after(error.response.headers, 2 ** (offset + 2))
            retryable = status in {408, 409, 429} or status >= 500
            if not retryable:
                dispatch.stop()
            elif status == 429:
                dispatch.pause(delay)
            error_body = error.response.content
            for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_WORKSPACE_ID"):
                error_body = error_body.replace(os.environ[name].encode(), b"[redacted]")
            save_new(current / "error.body", error_body)
            freeze_json(current / "result.json", {"error_type": type(error).__name__, "http_status": status,
                                                    "retry_after_seconds": delay if retryable else None})
            print(f"Claude 표본 {n} HTTP {status} 오류를 기록했습니다.", flush=True)
            if not retryable:
                return
            if status != 429:
                time.sleep(min(delay, 60))
            continue
        except APIConnectionError as error:
            freeze_json(current / "result.json", {"error_type": type(error).__name__})
            print(f"Claude 표본 {n} 연결 오류를 기록했습니다.", flush=True)
            time.sleep(2 ** offset)
            continue

        save_new(current / "response.body", raw.http_response.content)
        result = inspect_response(current / "response.body", facts, reference)
        freeze_json(current / "result.json", {key: value for key, value in result.items() if key != "labels"})
        if result.get("cache_found"):
            dispatch.stop()
            print(f"Claude 표본 {n}에서 캐시 사용을 기록하고 신규 호출을 중단합니다.", flush=True)
            return
        if "labels" in result:
            return
        print(f"Claude 표본 {n} 응답 형식 오류를 기록했습니다.", flush=True)


def saved_results(facts, references):
    labels, usage, cache_samples, audit = {}, Counter(), [], {}
    attempt_count = response_count = 0
    for n in ORDINALS:
        for attempt in sorted((OUT / "attempts" / n).glob("[0-9]*")):
            attempt_count += 1
            response = attempt / "response.body"
            if not response.exists():
                continue
            response_count += 1
            result = inspect_response(response, facts[n], references[n])
            usage.update(result.get("usage", {}))
            if result.get("cache_found"):
                cache_samples.append(n)
            if "labels" in result:
                prior.require(n not in labels, f"표본 {n}의 유효한 신규 Claude 응답이 중복됩니다.")
                labels[n] = result["labels"]
                audit[n] = {"quote_issues": result["quote_issues"], "in_order": result["in_order"]}
    return labels, usage, cache_samples, audit, attempt_count, response_count


def run(approved_seal_hash):
    samples, facts = verify_qwen_seal(approved_seal_hash)
    key = os.environ.get("ANTHROPIC_API_KEY")
    workspace = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    prior.require(key and workspace, "상속된 Claude API 키 또는 workspace ID가 비어 있습니다.")
    prior_manifest = prior.read_samples()
    revision = prior_manifest["validation_revision"]
    references = read_references(samples, revision)
    prompt = (prior.HERE / "claude_prompt.txt").read_text(encoding="utf-8")
    requests = {n: request_for(prompt, facts[n], references[n]) for n in ORDINALS}
    reused = load_reused(prior_manifest, samples, requests, facts, references)
    new = [n for n in ORDINALS if n not in reused]
    prior.require(len(new) == 280, "신규 Claude 판정 대상이 280건이 아닙니다.")
    freeze_json(OUT / "requests.json", requests)
    freeze_json(OUT / "reused.json", {n: reused[n] for n in ORDINALS if n in reused})
    freeze_json(OUT / "inputs.json", {
        "qwen_seal_sha256": approved_seal_hash,
        "validation_revision": revision,
        "requests_sha256": prior.file_hash(OUT / "requests.json"),
        "reused_sha256": prior.file_hash(OUT / "reused.json"),
        "prompt_sha256": sha256(prompt.encode()).hexdigest(),
    })
    existing, _, cached, _, _, _ = saved_results(facts, references)
    prior.require(not cached and set(existing).issubset(new),
                  "보존된 신규 응답에서 캐시 사용 또는 재사용 표본의 중복 호출을 발견했습니다.")
    pending = [n for n in new if n not in existing]
    print(f"Claude 기존 판정 {len(reused)}건과 보존된 신규 응답 {len(existing)}건을 검증했습니다. "
          f"남은 신규 요청은 {len(pending)}건입니다.", flush=True)
    if pending:
        logging.disable(logging.CRITICAL)
        dispatch = Dispatch()
        with Anthropic(api_key=key, max_retries=0, timeout=180,
                       default_headers={"anthropic-workspace-id": workspace}) as client:
            with ThreadPoolExecutor(max_workers=WORKERS) as workers:
                futures = [workers.submit(label_one, n, requests[n], facts[n], references[n], client, dispatch)
                           for n in pending]
                for count, future in enumerate(as_completed(futures), start=1):
                    future.result()
                    if count % 20 == 0 or count == len(pending):
                        print(f"Claude 신규 대상 {count}/{len(pending)}건의 처리를 마쳤습니다.", flush=True)

    labeled, usage, cached, audit, attempts, responses = saved_results(facts, references)
    print(f"Claude 신규 유효 응답 {len(labeled)}/280건. "
          f"기록된 신규 응답 비용 추정 ${estimated_usd(usage):.6f}.", flush=True)
    prior.require(not cached and set(labeled) == set(new), "신규 Claude 판정 280건을 완성하지 못했습니다.")
    by_source = {
        "reused": Counter(label for item in reused.values() for label in item["labels"].values()),
        "new": Counter(label for labels in labeled.values() for label in labels.values()),
    }
    quote_issues = {
        "reused": sum(len(item["quote_issues"]) for item in reused.values()),
        "new": sum(len(item["quote_issues"]) for item in audit.values()),
    }
    order_issues = {
        "reused": sum(not item["in_order"] for item in reused.values()),
        "new": sum(not item["in_order"] for item in audit.values()),
    }
    final = {n: reused[n]["labels"] if n in reused else labeled[n] for n in ORDINALS}
    freeze_json(OUT / "labels.json", final)
    freeze_json(OUT / "audit.json", audit)
    freeze_json(OUT / "usage.json", {"attempts": attempts, "responses": responses,
                                     "tokens": dict(usage), "estimated_noncache_usd": estimated_usd(usage)})
    freeze_json(HERE / "aggregate.json", {
        "dialogues": len(final),
        "reused_dialogues": len(reused),
        "new_dialogues": len(labeled),
        "labels": dict(sorted((by_source["reused"] + by_source["new"]).items())),
        "labels_by_source": {source: dict(sorted(counts.items())) for source, counts in by_source.items()},
        "quote_issues": quote_issues,
        "out_of_order_responses": order_issues,
    })
    print(f"Claude 판정 {len(final)}건을 저장했습니다. 인용 감사 {sum(quote_issues.values())}개, "
          f"응답 순서 감사 {sum(order_issues.values())}건입니다.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved-seal-sha256", required=True)
    args = parser.parse_args()
    if len(args.approved_seal_sha256) != 64 or any(c not in "0123456789abcdef" for c in args.approved_seal_sha256):
        parser.error("승인된 봉인의 소문자 SHA-256 해시가 필요합니다.")
    os.umask(0o077)
    try:
        OUT.mkdir(mode=0o700, exist_ok=True)
        with (OUT / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.approved_seal_sha256)
    except (prior.StageError, OSError, ValueError, KeyError, TypeError) as error:
        message = str(error) if isinstance(error, prior.StageError) else type(error).__name__
        print(f"Claude 판정 중단. {message}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
