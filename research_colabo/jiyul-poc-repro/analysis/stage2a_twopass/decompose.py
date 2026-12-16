import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
import sys
import time


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from stage2a_event import decompose as event
from stage2a_pilot import decompose as pilot


PRIVATE = pilot.ROOT / "logs" / "stage2a_twopass"
MANIFEST = PRIVATE / "sample.json"
RUN_SUMMARY = HERE / "run_summary.json"
PROMPT_HASHES = {
    "plan_prompt.txt": "2a2b27359b543c7cc46398964443f0c2b88e485d8ffdad162d0d8e399ebb8278",
    "decompose_prompt.txt": "1c76d50ecfc9e44dd4ecf37eb75d7fdac410e81f8014d55cadfa136754cd55f2",
}


def load_manifest(*, prepare=False):
    source = pilot.MANIFEST.read_bytes()
    if sha256(source).hexdigest() != event.SAMPLE_SHA256:
        raise ValueError("기존 파일럿 표본의 SHA-256이 고정값과 다릅니다.")
    manifest = json.loads(source)
    samples = manifest["samples"]
    if (manifest["seed"] != pilot.SEED
            or [sample["number"] for sample in samples] != list(range(1, pilot.SAMPLE_SIZE + 1))
            or len({sample["id"] for sample in samples}) != pilot.SAMPLE_SIZE):
        raise ValueError("고정 표본 번호, ID 또는 시드가 올바르지 않습니다.")
    if prepare:
        PRIVATE.mkdir(mode=0o700, exist_ok=True)
        if not MANIFEST.exists():
            with MANIFEST.open("xb") as file:
                file.write(source)
    if MANIFEST.read_bytes() != source:
        raise ValueError("두 단계 실험 표본이 기존 파일럿과 다릅니다.")
    return manifest


def load_prompts():
    prompts = []
    for name, expected in PROMPT_HASHES.items():
        prompt = (HERE / name).read_bytes()
        if sha256(prompt).hexdigest() != expected:
            raise ValueError(f"{name}이 승인한 프롬프트와 다릅니다.")
        prompts.append(prompt.decode("utf-8"))
    return prompts


def request_facts(prompt, sample, draft):
    payload = pilot.payload_for(prompt, sample["dialogue"])
    payload["messages"][1]["content"] = (
        "NUMBERED DIALOGUE\n" + payload["messages"][1]["content"]
        + "\n\nDRAFT EVENT MAP\n" + draft
    )
    body = json.dumps(payload).encode("utf-8")
    started = time.monotonic()
    response, error, raw = None, None, b""
    try:
        with closing(HTTPConnection(pilot.HOST, pilot.PORT, timeout=600)) as connection:
            connection.request("POST", pilot.COMPLETIONS, body=body,
                               headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"})
            result = connection.getresponse()
            raw = result.read()
            if result.status == 200:
                response = json.loads(raw)
            else:
                error = f"HTTP {result.status}"
    except (HTTPException, OSError, ValueError) as exc:
        error = type(exc).__name__
    return raw, response, error, time.monotonic() - started


def plan_content(response):
    try:
        choice, = response["choices"]
        message = choice["message"]
        content, usage = message["content"] or "", response["usage"]
        finish = choice["finish_reason"]
        if not isinstance(content, str) or not isinstance(usage, dict):
            raise TypeError
    except (KeyError, TypeError, ValueError):
        return "", {}, None, ["로컬 서버 응답 형식이 올바르지 않습니다."]
    issues = []
    if not content:
        issues.append("모델 응답 내용이 비어 있습니다.")
    if message.get("reasoning") or message.get("reasoning_content"):
        issues.append("응답에 별도의 추론 내용이 들어 있습니다.")
    if finish != "stop":
        issues.append("모델이 일반 정지 상태로 응답을 마치지 않았습니다.")
    if response.get("model") != pilot.MODEL:
        issues.append("응답 모델 이름이 요청 모델과 다릅니다.")
    return content, usage, finish, issues


def validate_plan(content, source_turns):
    try:
        document = json.loads(content, object_pairs_hook=pilot.object_without_duplicate_keys)
    except ValueError:
        return {}, ["응답이 중복 키 없는 JSON 형식이 아닙니다."]
    if not isinstance(document, dict) or set(document) != {"events"}:
        return {}, ["최상위에 events 단일 키가 없습니다."]
    events = document["events"]
    if not isinstance(events, list) or not events:
        return {}, ["사건 배열이 없거나 비어 있습니다."]
    issues, cited_turns = [], set()
    step_count = turn_references = ambiguities = 0
    for index, item in enumerate(events, start=1):
        event_id = f"E{index}"
        if (not isinstance(item, dict) or set(item) != {"event_id", "description", "steps"}
                or item["event_id"] != event_id or not valid_text(item["description"])
                or not isinstance(item["steps"], list) or not item["steps"]):
            issues.append(f"{event_id} 위치의 사건 ID, 설명 또는 단계 필드 형식이 올바르지 않습니다.")
            continue
        for number, step in enumerate(item["steps"], start=1):
            step_count += 1
            if (not isinstance(step, dict) or set(step) != {"description", "turns", "ambiguity"}
                    or not valid_text(step["description"])
                    or (step["ambiguity"] is not None and not valid_text(step["ambiguity"]))):
                issues.append(f"{event_id}의 {number}번 단계 필드 형식이 올바르지 않습니다.")
                continue
            turns = step["turns"]
            if (not isinstance(turns, list) or not turns
                    or any(type(turn) is not int or not 1 <= turn <= source_turns for turn in turns)
                    or len(set(turns)) != len(turns)):
                issues.append(f"{event_id}의 {number}번 단계 근거 줄 번호가 올바르지 않습니다.")
                continue
            cited_turns.update(turns)
            turn_references += len(turns)
            ambiguities += int(step["ambiguity"] is not None)
    counts = {"events": len(events), "steps": step_count, "turn_references": turn_references,
              "referenced_turns": len(cited_turns), "ambiguity_fields": ambiguities}
    return counts, issues


def valid_text(value):
    return isinstance(value, str) and bool(value.strip())


def record_stage(stage, samples, request):
    raw_dir = PRIVATE / stage
    raw_dir.mkdir()
    started = time.monotonic()
    totals, finishes, contents = Counter(), Counter(), {}
    print(f"{stage} 모델 요청 {len(samples)}건 시작", flush=True)
    with ThreadPoolExecutor(max_workers=pilot.WORKERS) as executor:
        pending = {executor.submit(request, sample): sample for sample in samples}
        for future in as_completed(pending):
            sample = pending[future]
            label = f"{sample['number']:02d}"
            raw, response, error, elapsed = future.result()
            (raw_dir / f"{label}.body").write_bytes(raw)
            source_turns = len(pilot.source_lines(sample["dialogue"]))
            if stage == "plans":
                content, usage, finish, issues = plan_content(response)
                if error is not None:
                    issues = ["요청 오류로 모델 결과를 받지 못했습니다."]
                counts, violations = validate_plan(content, source_turns) if content else ({}, [])
                issues.extend(violations)
            else:
                _, _, counts, issues, usage, finish = event.review_response(sample, response, error is not None)
                content = ""
            contents[sample["number"]] = content
            pilot.write_json(raw_dir / f"{label}.json", {
                "error": error, "elapsed_seconds": round(elapsed, 3), "usage": usage,
                "finish_reason": finish, "issues": issues,
            })
            totals.update(counts)
            if stage == "plans":
                totals.update(source_turns=source_turns, dialogues_with_issues=int(bool(issues)), issues=len(issues))
            totals.update(requests=1, request_failures=int(error is not None),
                          prompt_tokens=usage.get("prompt_tokens", 0) or 0,
                          completion_tokens=usage.get("completion_tokens", 0) or 0, request_seconds=elapsed)
            finishes[str(finish)] += 1
            status = f"요청 오류 {error}" if error else f"점검 오류 {len(issues)}개"
            print(f"{stage}/{label} · {status} · {elapsed:.1f}초", flush=True)
    totals["request_seconds"] = round(totals["request_seconds"], 3)
    summary = {"wall_seconds": round(time.monotonic() - started, 3), "totals": dict(totals),
               "finish_reasons": dict(finishes)}
    return contents, summary


def generate():
    manifest = load_manifest()
    plans_prompt, facts_prompt = load_prompts()
    if any(path.exists() for path in (RUN_SUMMARY, PRIVATE / "plans", PRIVATE / "responses")):
        raise FileExistsError("기존 실행 기록을 확인했습니다. 새 모델 호출을 중단합니다.")
    started_at = datetime.now(timezone.utc)
    samples = manifest["samples"]
    drafts, plans_summary = record_stage("plans", samples, lambda sample: pilot.decompose_once(plans_prompt, sample))
    _, facts_summary = record_stage("responses", samples,
                                    lambda sample: request_facts(facts_prompt, sample, drafts[sample["number"]]))
    ended_at = datetime.now(timezone.utc)
    pilot.write_json(RUN_SUMMARY, {
        "started_at_utc": started_at.isoformat(), "ended_at_utc": ended_at.isoformat(),
        "wall_seconds": round((ended_at - started_at).total_seconds(), 3),
        "model": pilot.MODEL, "temperature": 0, "thinking": False, "seed": pilot.SEED,
        "max_tokens": pilot.MAX_TOKENS, "request_concurrency": pilot.WORKERS,
        "pool_size": manifest["pool_size"], "sample_size": len(samples),
        "validation_revision": manifest["validation_revision"], "sample_sha256": event.SAMPLE_SHA256,
        "prompt_sha256": PROMPT_HASHES, "plans": plans_summary, "responses": facts_summary,
        "external_api_cost_usd": 0, "gpu_cost_usd": None,
    })


def stored_response(stage, label):
    stem = PRIVATE / stage / label
    attempt = json.loads(stem.with_suffix(".json").read_bytes())
    raw = stem.with_suffix(".body").read_bytes()
    failed = attempt["error"] is not None
    return (None if failed else json.loads(raw)), failed, attempt


def count_quotes(facts, lines):
    counts = Counter(evidence_entries=0, exact_quote_entries=0)
    for fact in facts:
        if not isinstance(fact, dict) or not isinstance(fact.get("evidence"), list):
            continue
        for entry in fact["evidence"]:
            counts["evidence_entries"] += 1
            if not isinstance(entry, dict) or set(entry) != {"turn", "quote"}:
                continue
            turn, quote = entry["turn"], entry["quote"]
            if type(turn) is int and 1 <= turn <= len(lines) and valid_text(quote) and quote in lines[turn - 1]:
                counts["exact_quote_entries"] += 1
    return counts


def offline_review():
    samples = load_manifest()["samples"]
    run = json.loads(RUN_SUMMARY.read_bytes())
    strict, normalized, strict_quotes, normalized_quotes = Counter(), Counter(), Counter(), Counter()
    review_dir = PRIVATE / "review_offline"
    review_dir.mkdir(exist_ok=True)
    index = ["# 두 단계 사건 분해 검토", "", "최종 응답의 외부 코드펜스와 최상위 배열 형식만 정리해 재검사했다.", ""]
    for sample in samples:
        label = f"{sample['number']:02d}"
        lines = pilot.source_lines(sample["dialogue"])
        plan_response, _, plan_attempt = stored_response("plans", label)
        draft, _, _, _ = plan_content(plan_response)
        response, failed, attempt = stored_response("responses", label)
        facts, orig_issues, _, _, _, _, _ = event.evaluate(sample, response, failed)
        if orig_issues != attempt["issues"]:
            raise ValueError(f"대화 {label}의 엄격 검사가 저장된 기록과 다릅니다.")
        strict_quotes.update(count_quotes(facts, lines))
        _, _, counts, _, _, _ = event.review_response(sample, response, failed)
        strict.update(counts)

        wrapped, fenced = False, False
        if (isinstance(response, dict) and isinstance(response.get("choices"), list)
                and len(response["choices"]) == 1 and isinstance(response["choices"][0], dict)):
            message = response["choices"][0].get("message")
            if isinstance(message, dict):
                message["content"], wrapped, fenced = pilot.normalize_review_content(message.get("content"))
        repairs = []
        if wrapped:
            repairs.append("최상위 배열에 facts 키를 붙였습니다.")
        if fenced:
            repairs.append("응답을 감싼 코드펜스를 제거했습니다.")
        if repairs:
            repairs.extend(orig_issues)
        entry, report, counts, _, _, _ = event.review_response(sample, response, failed, repairs=repairs)
        normalized.update(counts, top_level_arrays_wrapped=int(wrapped), code_fences_removed=int(fenced))
        facts, _, _, _, _, _, _ = event.evaluate(sample, response, failed)
        normalized_quotes.update(count_quotes(facts, lines))

        report += "\n## 1단계 사건 초안 원문\n\n"
        report += f"기계 점검 오류 {len(plan_attempt['issues'])}개\n\n"
        if plan_attempt["issues"]:
            report += "\n".join(f"- {issue}" for issue in plan_attempt["issues"]) + "\n\n"
        if draft:
            report += "\n".join(f"    {line}" for line in draft.split("\n")) + "\n"
        (review_dir / f"{label}.md").write_text(report, encoding="utf-8")
        index.append(entry + (" · 최상위 배열" if wrapped else "") + (" · 코드펜스" if fenced else ""))

    if any(strict[key] != run["responses"]["totals"][key] for key in event.REVIEW_COUNTS):
        raise ValueError("최종 사실 분해 원본의 집계가 저장된 실행 기록과 다릅니다.")
    (review_dir / "README.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    pilot.write_json(HERE / "offline_review_summary.json", {
        "sample_size": len(samples), "new_generation_requests": 0,
        "top_level_arrays_wrapped": normalized["top_level_arrays_wrapped"],
        "code_fences_removed": normalized["code_fences_removed"],
        "original": {**{key: strict[key] for key in event.REVIEW_COUNTS}, **strict_quotes},
        "offline_review": {**{key: normalized[key] for key in event.REVIEW_COUNTS}, **normalized_quotes},
    }, exclusive=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="로컬 Qwen으로 기존 SAMSum 20개 대화의 사건 계획과 사실 분해")
    parser.add_argument("action", choices=("prepare", "generate", "review"))
    action = parser.parse_args().action
    if action == "prepare":
        load_manifest(prepare=True)
        load_prompts()
        print(f"고정 표본 {pilot.SAMPLE_SIZE}개와 순서, SHA-256 및 승인된 프롬프트를 확인했습니다.")
    elif action == "generate":
        generate()
    else:
        offline_review()
