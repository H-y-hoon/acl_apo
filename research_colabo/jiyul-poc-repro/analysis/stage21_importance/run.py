"""Run the sealed importance and reference-inclusion stages for experiment 2-1."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
import csv
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time


HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent))
from stage2a_pilot import decompose as pilot


ROOT = HERE.parents[1]
PRIVATE = ROOT / "logs/stage21_importance"
EVENT = ROOT / "logs/stage2a_event"
MAPPING = ROOT / "logs/stage21_design/mapping.json"
MANIFEST = EVENT / "sample.json"
SAMPLE_DIGEST = "e811be5cb14e315556b655fc4d9a6185427d2784e47b97fb18d6a1db799afc79"
ZSTD = ROOT.parents[4] / "miniconda3/bin/zstd"
ARCHIVE = ROOT.parents[1] / "experiment_data.tar.zst"
FIXED_MEMBER = (
    "APO/research_colabo/jiyul-poc-repro/CriSPO/data/experiments/jiyul/hyp/H35_fixed3/examples.json"
)
ORDINALS = tuple(f"{n:02d}" for n in range(1, 21))
ARMS = ("A", "B")
QWEN_SETTINGS = {
    "model": pilot.MODEL,
    "temperature": 0,
    "seed": 35,
    "max_tokens": 2048,
    "chat_template_kwargs": {"enable_thinking": False},
}
SONNET_SETTINGS = {
    "model": "claude-sonnet-4-6",
    "temperature": 1.0,
    "thinking": {"type": "disabled"},
    "max_tokens": 4096,
}
LABELS = {"Included", "Absent", "Partial", "Contradicted", "Uncertain"}
SONNET_INPUT_PRICE, SONNET_OUTPUT_PRICE = 3, 15  # USD per million, as in stage1_fixed3


class StageError(Exception):
    pass


def require(condition, message):
    if not condition:
        raise StageError(message)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def load_json(data):
    return json.loads(data, object_pairs_hook=pilot.object_without_duplicate_keys)


def write_json(path, value):
    with path.open("xb") as stream:
        stream.write(json_bytes(value))


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def read_samples():
    raw = MANIFEST.read_bytes()
    require(sha256(raw).hexdigest() == SAMPLE_DIGEST, "고정 표본 해시가 다릅니다.")
    manifest = load_json(raw)
    samples = manifest["samples"]
    require(manifest["seed"] == 35 and [sample["number"] for sample in samples] == list(range(1, 21)),
            "고정 표본의 시드 또는 순서가 다릅니다.")
    require(len({sample["id"] for sample in samples}) == 20, "고정 표본의 원본 ID가 중복됩니다.")
    return manifest


def read_facts():
    facts = {}
    for ordinal in ORDINALS:
        response = load_json((EVENT / "responses" / f"{ordinal}.body").read_bytes())
        choice, = response["choices"]
        content, _, _ = pilot.normalize_review_content(choice["message"]["content"])
        facts[ordinal] = [{"id": fact["id"], "statement": fact["statement"]}
                          for fact in load_json(content)["facts"]]
        ids = [fact["id"] for fact in facts[ordinal]]
        require(ids and len(ids) == len(set(ids)) and all(re.fullmatch(r"F[1-9][0-9]*", id_) for id_ in ids),
                "기존 F번호가 비어 있거나 유효하지 않습니다.")
        require(all(isinstance(fact["statement"], str) and fact["statement"].strip() for fact in facts[ordinal]),
                "기존 statement가 비어 있거나 유효하지 않습니다.")
    return facts


def read_fixed_examples():
    # Use the same archive member as stage1_fixed3.load_source_artifacts, restricted to H35 train examples.
    raw = None
    with subprocess.Popen([ZSTD, "-dc", ARCHIVE], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as source:
        with tarfile.open(fileobj=source.stdout, mode="r|") as bundle:
            for entry in bundle:
                if entry.name == FIXED_MEMBER:
                    require(entry.isfile() and raw is None, "고정 train 예시 아카이브 항목이 유효하지 않습니다.")
                    raw = bundle.extractfile(entry).read()
        source.stdout.read()
        require(source.wait() == 0 and raw is not None, "고정 train 예시 아카이브를 읽지 못했습니다.")
    fixed = load_json(raw)
    require(fixed["seed"] == 35 and fixed["pool_size"] == 10545 and len(fixed["examples"]) == 3,
            "고정 train 예시의 시드 또는 개수가 다릅니다.")
    require(len({example["id"] for example in fixed["examples"]}) == 3, "고정 train 예시 ID가 중복됩니다.")
    return [{"dialogue": example["x"], "human_summary": example["y"]} for example in fixed["examples"]]


def prepare_qwen(mapping_digest):
    manifest = read_samples()
    facts = read_facts()
    raw_mapping = MAPPING.read_bytes()
    require(sha256(raw_mapping).hexdigest() == mapping_digest, "승인된 통합표 해시가 다릅니다.")
    mapping = load_json(raw_mapping)
    require(set(mapping) == set(ORDINALS), "통합표가 고정 표본 번호와 다릅니다.")
    examples = read_fixed_examples()
    system = (HERE / "qwen_prompt.txt").read_text(encoding="utf-8")
    requests, expected = {}, {}
    for ordinal, sample in zip(ORDINALS, manifest["samples"], strict=True):
        all_facts = facts[ordinal]
        ids = {fact["id"] for fact in all_facts}
        drop = mapping[ordinal]
        require(isinstance(drop, dict) and set(drop) <= ids and set(drop.values()) <= ids - set(drop),
                "통합표에 원본 또는 존치 대표 목록을 벗어난 F번호가 있습니다.")
        arms = {"A": all_facts, "B": [fact for fact in all_facts if fact["id"] not in drop]}
        for arm, arm_facts in arms.items():
            key = f"{ordinal}_{arm}"
            target = {"examples": examples, "target_dialogue": sample["dialogue"], "facts": arm_facts}
            requests[key] = {
                **QWEN_SETTINGS,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": json_bytes(target).decode()}],
            }
            expected[key] = [fact["id"] for fact in arm_facts]
    require(len(requests) == 40 and all(expected.values()), "Qwen 요청 세트가 완전하지 않습니다.")
    require(sum(len(expected[f"{n}_A"]) for n in ORDINALS) == 251
            and sum(len(expected[f"{n}_B"]) for n in ORDINALS) == 220
            and sum(requests[f"{n}_A"] == requests[f"{n}_B"] for n in ORDINALS) == 7,
            "조건별 사실 또는 요청이 동일한 쌍의 수가 사전 대조와 다릅니다.")
    return requests, expected


def send_qwen(request):
    start = time.monotonic()
    try:
        with closing(HTTPConnection(pilot.HOST, pilot.PORT, timeout=600)) as connection:
            connection.request("POST", pilot.COMPLETIONS, body=json_bytes(request),
                               headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"})
            response = connection.getresponse()
            raw = response.read() if response.status == 200 else None
            status = {"http_status": response.status}
    except (HTTPException, OSError) as error:
        raw, status = None, {"error_type": type(error).__name__}
    return raw, {**status, "seconds": round(time.monotonic() - start, 3)}


def parse_qwen(raw, expected_ids):
    response = load_json(raw)
    choice, = response["choices"]
    message = choice["message"]
    require(response["model"] == pilot.MODEL and choice["finish_reason"] == "stop"
            and not (message.get("reasoning") or message.get("reasoning_content")),
            "Qwen 응답 모델, 종료 사유 또는 thinking 설정이 다릅니다.")
    content = message["content"].strip()
    lines = content.splitlines(keepends=True)
    if len(lines) >= 3 and lines[0].strip().casefold() in {"```", "```json"} and lines[-1].strip() == "```":
        content = "".join(lines[1:-1])
    scores = load_json(content)
    require(isinstance(scores, dict) and list(scores) == expected_ids,
            "Qwen 응답의 F번호가 누락되었거나 순서가 다릅니다.")
    require(all(type(score) is int and 0 <= score <= 3 for score in scores.values()),
            "Qwen에 0–3 이외의 점수가 있습니다.")
    return scores


def run_qwen(mapping_digest):
    requests, expected = prepare_qwen(mapping_digest)
    PRIVATE.mkdir(mode=0o700, exist_ok=True)
    out = PRIVATE / "qwen"
    out.mkdir(mode=0o700)
    request_path = PRIVATE / "qwen_requests.json"
    write_json(request_path, requests)
    started = utc_now()
    scores = {}
    print("Qwen 요청 40건의 오프라인 검증을 마치고 실행합니다.", flush=True)
    with ThreadPoolExecutor(max_workers=pilot.WORKERS) as executor:
        calls = {executor.submit(send_qwen, request): key for key, request in requests.items()}
        for count, call in enumerate(as_completed(calls), 1):
            key = calls[call]
            raw, status = call.result()
            if raw is not None:
                with (out / f"{key}.body").open("xb") as stream:
                    stream.write(raw)
                try:
                    scores[key] = parse_qwen(raw, expected[key])
                except StageError as error:
                    status["validation_error"] = str(error)
                except (ValueError, AttributeError, KeyError, TypeError) as error:
                    status["validation_error_type"] = type(error).__name__
            write_json(out / f"{key}.json", status)
            if key not in scores:
                print(f"Qwen 응답 {count}/40 처리 중 오류를 기록했습니다.", flush=True)
            elif count % 10 == 0:
                print(f"Qwen 응답 {count}/40 처리했습니다.", flush=True)
    require(len(scores) == 40, "Qwen 응답 40건이 완전하지 않아 봉인하지 않았습니다.")
    ordered = {n: {arm: scores[f"{n}_{arm}"] for arm in ARMS} for n in ORDINALS}
    scores_path = PRIVATE / "scores.json"
    write_json(scores_path, ordered)
    write_json(PRIVATE / "qwen_seal.json", {
        "started_at_utc": started,
        "sealed_at_utc": utc_now(),
        "request_count": len(requests),
        "validated_response_count": len(scores),
        "mapping_sha256": mapping_digest,
        "requests_sha256": file_hash(request_path),
        "scores_sha256": file_hash(scores_path),
        "responses_sha256": {key: file_hash(out / f"{key}.body") for key in requests},
    })
    print("Qwen 40건의 요청, 점수 및 응답 해시를 봉인했습니다.", flush=True)


def verify_qwen_seal(mapping_digest):
    seal = load_json((PRIVATE / "qwen_seal.json").read_bytes())
    require(seal["request_count"] == seal["validated_response_count"] == 40
            and seal["mapping_sha256"] == mapping_digest,
            "Qwen 봉인에 승인된 통합표와 40건의 완전한 응답이 없습니다.")
    request_path, scores_path = PRIVATE / "qwen_requests.json", PRIVATE / "scores.json"
    require(file_hash(request_path) == seal["requests_sha256"] and file_hash(scores_path) == seal["scores_sha256"],
            "Qwen 요청 또는 점수의 봉인 해시가 다릅니다.")
    requests = load_json(request_path.read_bytes())
    scores = load_json(scores_path.read_bytes())
    keys = [f"{n}_{arm}" for n in ORDINALS for arm in ARMS]
    require(list(requests) == list(seal["responses_sha256"]) == keys and list(scores) == list(ORDINALS),
            "Qwen 요청, 점수 또는 응답 봉인의 표본 순서가 다릅니다.")
    for key in keys:
        ordinal, arm = key.split("_")
        raw = (PRIVATE / "qwen" / f"{key}.body").read_bytes()
        require(sha256(raw).hexdigest() == seal["responses_sha256"][key], "Qwen 원본 응답 해시가 다릅니다.")
        facts = load_json(requests[key]["messages"][1]["content"])["facts"]
        require(parse_qwen(raw, [fact["id"] for fact in facts]) == scores[ordinal][arm],
                "Qwen 원본 응답과 봉인한 점수가 다릅니다.")
    controls = [n for n in ORDINALS if json_bytes(requests[f"{n}_A"]) == json_bytes(requests[f"{n}_B"])]
    require(len(controls) == 7 and {"11", "12"} <= set(controls), "동일 요청 대조군이 사전 대조와 다릅니다.")
    return controls, [n for n in controls if scores[n]["A"] != scores[n]["B"]]


def read_selected_references(manifest):
    target_ids = {sample["id"] for sample in manifest["samples"]}
    summaries = {}
    validation = pilot.SNAPSHOTS / manifest["validation_revision"] / "validation.csv"
    with validation.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["id"] in target_ids:
                require(row["id"] not in summaries and row["summary"].strip(), "표본 정답이 비어 있거나 중복됩니다.")
                summaries[row["id"]] = row["summary"]
    require(set(summaries) == target_ids, "validation 캐시의 정답 20개가 완전하지 않습니다.")
    return {n: summaries[sample["id"]] for n, sample in zip(ORDINALS, manifest["samples"], strict=True)}


def parse_sonnet(response, facts, reference):
    blocks = response["content"]
    require(response["model"] == SONNET_SETTINGS["model"] and response["stop_reason"] == "end_turn"
            and len(blocks) == 1 and blocks[0]["type"] == "text",
            "Claude 응답 모델, 종료 사유 또는 thinking 설정이 다릅니다.")
    content, _, _ = pilot.normalize_review_content(blocks[0]["text"])
    judgments = load_json(content)
    ids = [fact["id"] for fact in facts]
    require(isinstance(judgments, dict) and set(judgments) == set(ids), "Claude 응답의 F번호가 다릅니다.")
    labels, quote_issues = {}, []
    for id_ in ids:
        judgment = judgments[id_]
        require(isinstance(judgment, dict) and set(judgment) == {"label", "quote"}
                and judgment["label"] in LABELS, "Claude 판정의 객체 구조 또는 라벨이 유효하지 않습니다.")
        label, quote = judgment["label"], judgment["quote"]
        labels[id_] = label
        if label == "Absent":
            if quote is not None:
                quote_issues.append({"id": id_, "issue": "non_null_absent_quote"})
        elif not isinstance(quote, str) or not quote.strip() or quote not in reference:
            quote_issues.append({"id": id_, "issue": "missing_or_inexact_quote"})
    return labels, quote_issues, list(judgments) == ids


def run_claude(mapping_digest):
    controls, score_differences = verify_qwen_seal(mapping_digest)
    print("Qwen 봉인과 대조군 요청 본문을 재검증했습니다.", flush=True)
    key = os.environ.get("ANTHROPIC_API_KEY")
    workspace = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    require(key and workspace, "상속된 Claude API 키 또는 workspace ID가 비어 있습니다.")
    logging.disable(logging.CRITICAL)
    from anthropic import Anthropic

    out = PRIVATE / "claude"
    require(not out.exists(), "기존 Claude 실행 기록이 있어 추가 호출을 중단합니다.")
    facts = read_facts()
    prompt = (HERE / "claude_prompt.txt").read_text(encoding="utf-8")
    refs = read_selected_references(read_samples())
    out.mkdir(mode=0o700)
    requests = {
        n: {**SONNET_SETTINGS, "system": prompt,
            "messages": [{"role": "user", "content": json_bytes({"reference_summary": refs[n],
                                                                  "facts": facts[n]}).decode()}]}
        for n in ORDINALS
    }
    write_json(PRIVATE / "claude_requests.json", requests)
    started = utc_now()
    labels, quote_audit, out_of_order, usage_by_ordinal = {}, {}, [], {}
    attempted, cache_found = 0, False
    print("Claude 요청 20건을 시작합니다.", flush=True)
    with Anthropic(api_key=key, max_retries=0, timeout=180,
                   default_headers={"anthropic-workspace-id": workspace}) as client:
        for n, request in requests.items():
            sdk_request = {k: value for k, value in request.items() if k != "temperature"}
            attempt_path = out / f"{n}.attempt.json"
            write_json(attempt_path, {"started_at_utc": utc_now()})
            attempted += 1
            try:
                result = client.messages.create(**sdk_request, extra_body={"temperature": request["temperature"]})
            except Exception as error:
                status = getattr(error, "status_code", None)
                message = str(error).lower()
                write_json(out / f"{n}.status.json", {
                    "error_type": type(error).__name__,
                    "http_status": status,
                    "mentioned_settings": [field for field in ("workspace", "temperature", "thinking", "model", "cache")
                                           if field in message],
                })
                print(f"Claude {attempted}/20번째 호출에서 API 오류를 기록했습니다.", flush=True)
                if status in {400, 401, 403, 404}:
                    break
                continue
            response = result.model_dump(mode="json")
            write_json(out / f"{n}.response.json", response)
            usage = response["usage"]
            usage_by_ordinal[n] = usage
            cached = bool(usage.get("cache_creation_input_tokens") or usage.get("cache_read_input_tokens"))
            try:
                labels[n], quote_issues, in_order = parse_sonnet(response, facts[n], refs[n])
                if quote_issues:
                    quote_audit[n] = quote_issues
                if not in_order:
                    out_of_order.append(n)
            except StageError as error:
                write_json(out / f"{n}.status.json", {"validation_error": str(error)})
                print(f"Claude 응답 {attempted}/20에서 판정 검증 오류를 기록했습니다.", flush=True)
            except (ValueError, AttributeError, KeyError, TypeError) as error:
                write_json(out / f"{n}.status.json", {"validation_error_type": type(error).__name__})
                print(f"Claude 응답 {attempted}/20에서 형식 오류를 기록했습니다.", flush=True)
            if cached:
                cache_found = True
                print("Claude 응답에서 캐시 사용을 발견하여 다음 호출을 중단했습니다.", flush=True)
                break
            if attempted % 5 == 0:
                print(f"Claude 응답 {attempted}/20 처리했습니다.", flush=True)

    input_tokens = sum(usage["input_tokens"] for usage in usage_by_ordinal.values())
    output_tokens = sum(usage["output_tokens"] for usage in usage_by_ordinal.values())
    if labels:
        label_path = PRIVATE / ("labels.json" if len(labels) == 20 and not cache_found else "labels_partial.json")
        write_json(label_path, labels)
    write_json(PRIVATE / "claude_run.json", {
        "started_at_utc": started,
        "ended_at_utc": utc_now(),
        "attempted_requests": attempted,
        "recorded_responses": len(usage_by_ordinal),
        "validated_label_sets": len(labels),
        "out_of_order_responses": out_of_order,
        "quote_audit": quote_audit,
        "cache_found": cache_found,
        "usage_by_ordinal": usage_by_ordinal,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "recorded_noncache_estimated_usd": (SONNET_INPUT_PRICE * input_tokens + SONNET_OUTPUT_PRICE * output_tokens) / 1e6,
        "identical_qwen_requests": controls,
        "identical_qwen_requests_with_different_scores": score_differences,
    })
    require(len(labels) == 20 and not cache_found, "Claude 응답 20건의 전체 판정본을 만들지 못했습니다.")
    print(f"Claude 판정 20건을 저장했습니다. 인용 검증 오류 {sum(map(len, quote_audit.values()))}건.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare-qwen", "qwen", "claude"))
    parser.add_argument("--mapping-sha256", required=True)
    args = parser.parse_args()
    try:
        if args.stage == "prepare-qwen":
            prepare_qwen(args.mapping_sha256)
            print("Qwen 40건 입력의 오프라인 검증을 완료했습니다.", flush=True)
        elif args.stage == "qwen":
            run_qwen(args.mapping_sha256)
        else:
            run_claude(args.mapping_sha256)
    except StageError as error:
        print(f"중단: {error}", file=sys.stderr)
        return 1
    except (Exception, KeyboardInterrupt) as error:
        print(f"중단: {type(error).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
