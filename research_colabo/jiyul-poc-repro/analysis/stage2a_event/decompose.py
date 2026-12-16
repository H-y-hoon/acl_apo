import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from stage2a_pilot import decompose as pilot


PRIVATE = pilot.ROOT / "logs" / "stage2a_event"
MANIFEST = PRIVATE / "sample.json"
PROMPT = HERE / "decompose_prompt.txt"
SAMPLE_SHA256 = "e811be5cb14e315556b655fc4d9a6185427d2784e47b97fb18d6a1db799afc79"
APPROVED_PROMPT_SHA256 = "d21f2b3a203a07b959003a8c40b35d7331cd4847943fe1f371ad34dcdbccd980"
REVIEW_COUNTS = (
    "facts", "events", "dialogues_with_issues", "issues",
    "source_turns", "exactly_cited_turns", "ambiguity_fields",
)


def load_manifest(*, prepare=False):
    source = pilot.MANIFEST.read_bytes()
    if sha256(source).hexdigest() != SAMPLE_SHA256:
        raise ValueError("기존 파일럿 표본 파일의 SHA-256이 고정값과 다릅니다.")
    manifest = json.loads(source)
    numbers = [sample["number"] for sample in manifest["samples"]]
    ids = [sample["id"] for sample in manifest["samples"]]
    if (manifest["seed"] != pilot.SEED
            or numbers != list(range(1, pilot.SAMPLE_SIZE + 1))
            or len(set(ids)) != pilot.SAMPLE_SIZE):
        raise ValueError("기존 표본 번호, ID 또는 시드가 올바르지 않습니다.")
    if prepare:
        PRIVATE.mkdir(mode=0o700, exist_ok=True)
        if not MANIFEST.exists():
            with MANIFEST.open("xb") as file:
                file.write(source)
    if MANIFEST.read_bytes() != source:
        raise ValueError("실험 표본 파일이 기존 파일럿과 다릅니다.")
    return manifest


def validate(content, dialogue):
    try:
        document = json.loads(content, object_pairs_hook=pilot.object_without_duplicate_keys)
    except ValueError:
        return [], ["응답이 중복 키 없는 JSON 형식이 아닙니다."], set(), 0

    if not isinstance(document, dict) or not isinstance(document.get("facts"), list):
        return [], ["최상위 facts 배열이 없습니다."], set(), 0

    facts, event_issues, projected = document["facts"], [], []
    event_ids, previous = set(), None
    for index, fact in enumerate(facts, start=1):
        if not isinstance(fact, dict):
            projected.append(fact)
            continue
        projected.append({key: value for key, value in fact.items() if key != "event_id"})
        event_id = fact.get("event_id")
        if not isinstance(event_id, str) or not re.fullmatch(r"E[1-9][0-9]*", event_id):
            event_issues.append(f"F{index} 위치의 사건 ID가 지정한 형식과 다릅니다.")
            previous = None
            continue
        if event_id != previous and event_id != f"E{len(event_ids) + 1}":
            event_issues.append(f"F{index} 위치의 사건 ID가 연속된 사건 묶음 순서와 다릅니다.")
        event_ids.add(event_id)
        previous = event_id

    # Check the unchanged fields with the 2-A validator and keep the response facts intact.
    _, issues, cited_turns = pilot.validate(json.dumps({**document, "facts": projected}), dialogue)
    return facts, issues + event_issues, cited_turns, len(event_ids)


def evaluate(sample, response, request_failed):
    issues, content, usage, finish = [], "", {}, None
    if request_failed:
        issues.append("요청 오류로 모델 결과를 받지 못했습니다.")
    else:
        try:
            choice, = response["choices"]
            message = choice["message"]
            content = message["content"] or ""
            finish, usage = choice["finish_reason"], response["usage"]
            if not isinstance(content, str) or not isinstance(usage, dict):
                raise TypeError
            if message.get("reasoning") or message.get("reasoning_content"):
                issues.append("응답에 별도의 추론 내용이 들어 있습니다.")
            if finish != "stop":
                issues.append("모델이 일반 정지 상태로 응답을 마치지 않았습니다.")
            if response.get("model") != pilot.MODEL:
                issues.append("응답 모델 이름이 요청 모델과 다릅니다.")
        except (KeyError, TypeError, ValueError):
            issues.append("로컬 서버 응답 형식이 올바르지 않습니다.")
            content, usage = "", {}
    facts, violations, cited_turns, event_count = (
        validate(content, sample["dialogue"]) if content else ([], [], set(), 0)
    )
    if not content and not request_failed:
        issues.append("모델 응답 내용이 비어 있습니다.")
    issues.extend(violations)
    return facts, issues, cited_turns, content, usage, finish, event_count


def render_review(sample, facts, issues, cited_turns, content):
    lines = pilot.source_lines(sample["dialogue"])
    display = pilot.display
    report = [f"# 대화 {sample['number']:02d}", "", f"SAMSum ID `{sample['id']}`", "", "## 번호가 붙은 원문", ""]
    report.extend(f"    {n}: {line}" for n, line in enumerate(lines, start=1))
    report += ["", "## 추출 결과", "",
               "| 사건 ID | 사실 ID | 문장 | 의존 관계 | 근거 줄과 인용 | 모호성 |",
               "| --- | --- | --- | --- | --- | --- |"]
    for fact in facts:
        if not isinstance(fact, dict):
            report.append(f"|  |  | {display(fact)} |  |  |  |")
            continue
        citations = fact.get("evidence")
        if isinstance(citations, list):
            evidence = "<br>".join(
                f"{display(item.get('turn'))}번 “{display(item.get('quote'))}”"
                if isinstance(item, dict) else display(item) for item in citations
            )
        else:
            evidence = display(citations)
        report.append("| " + " | ".join([
            display(fact.get("event_id")), display(fact.get("id")), display(fact.get("statement")),
            display(fact.get("depends_on")), evidence,
            display(fact["ambiguity"]) if fact.get("ambiguity") is not None else "",
        ]) + " |")
    missing = sorted(set(range(1, len(lines) + 1)) - cited_turns)
    report += ["", "## 기계 점검", "", f"정확히 인용된 원문 줄 {len(cited_turns)}/{len(lines)}개"]
    if missing:
        report.extend(["", f"정확한 인용이 없는 원문 줄 {', '.join(map(str, missing))}번"])
    report.append("")
    report.extend(f"- {issue}" for issue in issues)
    if not issues:
        report.append("형식, 사건·사실 ID, 의존 관계, 근거 인용 검사 통과.")
    if not facts and content:
        report += ["", "## 모델 응답 원문", ""]
        report.extend(f"    {line}" for line in content.split("\n"))
    return "\n".join(report) + "\n"


def review_response(sample, response, request_failed, *, repairs=()):
    facts, issues, turns, content, usage, finish, event_count = evaluate(sample, response, request_failed)
    report = render_review(sample, facts, issues, turns, content)
    label = f"{sample['number']:02d}"
    entry = (f"- [대화 {label}]({label}.md) · 사건 {event_count}개 · 사실 {len(facts)}개"
             f" · 점검 오류 {len(issues)}개")
    if repairs:
        report += "\n## 원본 응답의 형식 검사\n\n" + "\n".join(f"- {item}" for item in repairs) + "\n"
    counts = {"facts": len(facts), "events": event_count, "dialogues_with_issues": int(bool(issues)),
              "issues": len(issues), "source_turns": len(pilot.source_lines(sample["dialogue"])),
              "exactly_cited_turns": len(turns),
              "ambiguity_fields": sum(isinstance(fact, dict) and bool(fact.get("ambiguity")) for fact in facts)}
    return entry, report, counts, issues, usage, finish


def generate():
    manifest = load_manifest()
    prompt_bytes = PROMPT.read_bytes()
    prompt_hash = sha256(prompt_bytes).hexdigest()
    if prompt_hash != APPROVED_PROMPT_SHA256:
        raise ValueError("프롬프트 파일의 SHA-256이 승인한 버전과 다릅니다.")
    prompt = prompt_bytes.decode("utf-8")
    raw_dir, review_dir = PRIVATE / "responses", PRIVATE / "review"
    run_summary = HERE / "run_summary.json"
    if run_summary.exists() or raw_dir.exists() or review_dir.exists():
        raise FileExistsError("기존 실행 기록을 확인했습니다. 새 모델 호출을 중단합니다.")
    raw_dir.mkdir()
    review_dir.mkdir()
    started_at = datetime.now(timezone.utc)
    print(f"{started_at.isoformat()} · 모델 요청 {pilot.SAMPLE_SIZE}건 시작", flush=True)
    totals, finish_reasons = Counter(), Counter()
    entries = {}
    with ThreadPoolExecutor(max_workers=pilot.WORKERS) as executor:
        calls = {executor.submit(pilot.decompose_once, prompt, sample): sample for sample in manifest["samples"]}
        for call in as_completed(calls):
            sample = calls[call]
            label = f"{sample['number']:02d}"
            raw, response, error, elapsed = call.result()
            (raw_dir / f"{label}.body").write_bytes(raw)
            entries[label], report, counts, issues, usage, finish = review_response(sample, response, error is not None)
            pilot.write_json(raw_dir / f"{label}.json", {
                "error": error, "elapsed_seconds": round(elapsed, 3), "usage": usage,
                "finish_reason": finish, "issues": issues,
            })
            (review_dir / f"{label}.md").write_text(report, encoding="utf-8")
            totals.update(counts)
            totals.update(requests=1, request_failures=int(error is not None),
                          prompt_tokens=usage.get("prompt_tokens", 0) or 0,
                          completion_tokens=usage.get("completion_tokens", 0) or 0, request_seconds=elapsed)
            finish_reasons[str(finish)] += 1
            status = f"요청 오류 {error}" if error else f"사건 {counts['events']}개, 사실 {counts['facts']}개, 점검 오류 {len(issues)}개"
            print(f"대화 {label}/{pilot.SAMPLE_SIZE} · {status} · {elapsed:.1f}초", flush=True)
    index = ["# 대화별 검토", "", *(entries[label] for label in sorted(entries))]
    (review_dir / "README.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    ended_at = datetime.now(timezone.utc)
    totals["request_seconds"] = round(totals["request_seconds"], 3)
    pilot.write_json(run_summary, {
        "started_at_utc": started_at.isoformat(), "ended_at_utc": ended_at.isoformat(),
        "wall_seconds": round((ended_at - started_at).total_seconds(), 3),
        "model": pilot.MODEL, "temperature": 0, "thinking": False, "seed": pilot.SEED,
        "max_tokens": pilot.MAX_TOKENS, "request_concurrency": pilot.WORKERS,
        "pool_size": manifest["pool_size"], "sample_size": pilot.SAMPLE_SIZE,
        "validation_revision": manifest["validation_revision"], "sample_sha256": SAMPLE_SHA256,
        "prompt_sha256": prompt_hash, "totals": dict(totals), "finish_reasons": dict(finish_reasons),
        "external_api_cost_usd": 0, "gpu_cost_usd": None,
    })


def offline_review():
    samples = load_manifest()["samples"]
    strict = json.loads((HERE / "run_summary.json").read_bytes())["totals"]
    raw_dir, review_dir = PRIVATE / "responses", PRIVATE / "review_offline"
    review_dir.mkdir()
    totals = Counter()
    index = ["# 대화별 오프라인 검토", "", "최상위 JSON 배열 또는 코드펜스 형식의 응답을 같은 기준으로 재점검했습니다.", ""]
    for sample in samples:
        label = f"{sample['number']:02d}"
        attempt = json.loads((raw_dir / f"{label}.json").read_bytes())
        request_failed = attempt["error"] is not None
        response = None if request_failed else json.loads((raw_dir / f"{label}.body").read_bytes())
        wrapped, fenced = False, False
        if isinstance(response, dict) and isinstance(response.get("choices"), list) and len(response["choices"]) == 1:
            message = response["choices"][0].get("message", {})
            message["content"], wrapped, fenced = pilot.normalize_review_content(message.get("content"))
        repairs = []
        if wrapped:
            repairs.append("최상위 배열에 facts 키를 붙였습니다.")
        if fenced:
            repairs.append("응답을 감싼 코드펜스를 제거했습니다.")
        if repairs:
            repairs.extend(attempt["issues"])
        entry, report, counts, _, _, _ = review_response(sample, response, request_failed, repairs=repairs)
        (review_dir / f"{label}.md").write_text(report, encoding="utf-8")
        state = (" · 최상위 배열" if wrapped else "") + (" · 코드펜스" if fenced else "")
        index.append(entry + state)
        totals.update(counts, top_level_arrays_wrapped=int(wrapped), code_fences_removed=int(fenced))

    (review_dir / "README.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    pilot.write_json(HERE / "offline_review_summary.json", {
        "sample_size": len(samples), "new_generation_requests": 0,
        "top_level_arrays_wrapped": totals["top_level_arrays_wrapped"],
        "code_fences_removed": totals["code_fences_removed"],
        "original": {key: strict[key] for key in REVIEW_COUNTS},
        "offline_review": {key: totals[key] for key in REVIEW_COUNTS},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="로컬 SAMSum 대화 20개 사건 단위 사실 분해")
    parser.add_argument("action", choices=("prepare", "generate", "review"),
                        help="기존 표본 복제 및 검증, 로컬 Qwen 호출, 또는 오프라인 재점검")
    action = parser.parse_args().action
    if action == "prepare":
        load_manifest(prepare=True)
        print(f"고정 표본 {pilot.SAMPLE_SIZE}개와 순서, SHA-256 일치를 확인했습니다.")
    elif action == "generate":
        generate()
    else:
        offline_review()
