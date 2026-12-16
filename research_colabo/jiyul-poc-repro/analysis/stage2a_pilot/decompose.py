import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
from html import escape
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import random
import time

import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIVATE = ROOT / "logs" / "stage2a_pilot"
ID_SOURCE = ROOT / "logs" / "stage1_echo" / "validation_ids.json"
CACHE = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
SNAPSHOTS = CACHE / "datasets--knkarthick--samsum" / "snapshots"
MANIFEST = PRIVATE / "sample.json"
PROMPT = HERE / "decompose_prompt.txt"
HOST, PORT = "127.0.0.1", 8004
COMPLETIONS = "/v1/chat/completions"
MODEL = "qwen3.8-27b"
SEED = 35
SAMPLE_SIZE = 20
MAX_TOKENS = 8192
WORKERS = 4
FACT_KEYS = {"id", "statement", "depends_on", "evidence", "ambiguity"}


def write_json(path, value, *, exclusive=True):
    with path.open("x" if exclusive else "w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")


def source_lines(dialogue):
    return dialogue.split("\n")


def prepare():
    ids = json.loads(ID_SOURCE.read_text(encoding="utf-8"))
    assert len(ids) == len(set(ids)) == 300 and all(isinstance(id_, str) for id_ in ids)
    (validation_csv,) = SNAPSHOTS.glob("*/validation.csv")
    data = pd.read_csv(validation_csv, usecols=["id", "dialogue"], dtype=str, keep_default_na=False)
    dialogues = data.set_index("id")["dialogue"]
    assert dialogues.index.is_unique
    assert set(ids).issubset(dialogues.index)
    sample_ids = random.Random(SEED).sample(ids, SAMPLE_SIZE)
    samples = [{"number": n, "id": id_, "dialogue": dialogues.loc[id_]}
               for n, id_ in enumerate(sample_ids, start=1)]
    assert len({sample["id"] for sample in samples}) == SAMPLE_SIZE
    assert all(sample["dialogue"].strip() for sample in samples)
    manifest = {"seed": SEED, "pool_size": len(ids), "source": str(ID_SOURCE.relative_to(ROOT)),
                "validation_revision": validation_csv.parent.name, "samples": samples}
    if MANIFEST.exists():
        assert json.loads(MANIFEST.read_text(encoding="utf-8")) == manifest
    else:
        write_json(MANIFEST, manifest)
    print(f"validation {len(ids)}개에서 고정한 비복원 표본 {len(samples)}개를 확인했습니다.")


def payload_for(prompt, dialogue):
    numbered = "\n".join(f"{n}: {line}" for n, line in enumerate(source_lines(dialogue), start=1))
    return {
        "model": MODEL,
        "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": numbered}],
        "temperature": 0,
        "seed": SEED,
        "max_tokens": MAX_TOKENS,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def object_without_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("JSON 객체에 중복 키가 있습니다.")
        result[key] = value
    return result


def validate(content, dialogue):
    try:
        document = json.loads(content, object_pairs_hook=object_without_duplicate_keys)
    except ValueError:
        return [], ["응답이 중복 키 없는 JSON 형식이 아닙니다."], set()
    if not isinstance(document, dict) or not isinstance(document.get("facts"), list):
        return [], ["최상위 facts 배열이 없습니다."], set()
    facts, issues, cited_turns = document["facts"], [], set()
    if set(document) != {"facts"}:
        issues.append("최상위에 지정한 키 외의 키가 있습니다.")
    if not facts:
        issues.append("사실 배열이 비어 있습니다.")

    lines = source_lines(dialogue)
    seen_ids, seen_statements = set(), set()
    for index, fact in enumerate(facts, start=1):
        expected_id = f"F{index}"
        if not isinstance(fact, dict):
            issues.append(f"{expected_id} 위치의 값이 객체가 아닙니다.")
            continue
        if set(fact) != FACT_KEYS:
            issues.append(f"{expected_id} 위치의 필드가 지정한 형식과 다릅니다.")
        fact_id, statement = fact.get("id"), fact.get("statement")
        if fact_id != expected_id:
            issues.append(f"{expected_id} 위치의 ID가 지정한 순서와 다릅니다.")
        if not isinstance(statement, str) or not statement.strip():
            issues.append(f"{expected_id} 위치의 사실 문장이 비어 있거나 문자열이 아닙니다.")
        else:
            normalized = " ".join(statement.casefold().split())
            if normalized in seen_statements:
                issues.append(f"{expected_id} 위치의 사실 문장이 앞선 문장과 중복됩니다.")
            seen_statements.add(normalized)
        dependencies = fact.get("depends_on")
        if (not isinstance(dependencies, list)
                or any(not isinstance(dep, str) or dep not in seen_ids for dep in dependencies)
                or len(set(dependencies)) != len(dependencies)):
            issues.append(f"{expected_id} 위치의 의존 관계가 앞선 사실 ID를 중복 없이 참조하지 않습니다.")
        if isinstance(fact_id, str):
            seen_ids.add(fact_id)
        ambiguity = fact.get("ambiguity")
        if ambiguity is not None and (not isinstance(ambiguity, str) or not ambiguity.strip()):
            issues.append(f"{expected_id} 위치의 모호성 표시 형식이 올바르지 않습니다.")
        evidence = fact.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            issues.append(f"{expected_id} 위치의 근거가 비어 있거나 배열이 아닙니다.")
            continue
        for entry in evidence:
            if not isinstance(entry, dict) or set(entry) != {"turn", "quote"}:
                issues.append(f"{expected_id} 위치에 근거 필드 형식 오류가 있습니다.")
                continue
            turn, quote = entry["turn"], entry["quote"]
            if type(turn) is not int or not 1 <= turn <= len(lines):
                issues.append(f"{expected_id} 위치에 범위를 벗어난 근거 줄 번호가 있습니다.")
            elif not isinstance(quote, str) or not quote.strip() or quote not in lines[turn - 1]:
                issues.append(f"{expected_id} 위치의 근거가 {turn}번 줄에 정확히 일치하지 않습니다.")
            else:
                cited_turns.add(turn)
    return facts, issues, cited_turns


def display(value):
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False)
    return escape(value).replace("|", "&#124;").replace("\n", "<br>")


def render_review(sample, facts, issues, cited_turns, content):
    lines = source_lines(sample["dialogue"])
    report = [f"# 대화 {sample['number']:02d}", "", f"SAMSum ID `{sample['id']}`", "", "## 번호가 붙은 원문", ""]
    report.extend(f"    {n}: {line}" for n, line in enumerate(lines, start=1))
    report += ["", "## 추출 결과", "",
               "| 사실 ID | 문장 | 의존 관계 | 근거 줄과 인용 | 모호성 |",
               "| --- | --- | --- | --- | --- |"]
    for fact in facts:
        if not isinstance(fact, dict):
            report.append(f"|  | {display(fact)} |  |  |  |")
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
            display(fact.get("id")), display(fact.get("statement")), display(fact.get("depends_on")),
            evidence, display(fact.get("ambiguity")) if fact.get("ambiguity") is not None else "",
        ]) + " |")
    missing = sorted(set(range(1, len(lines) + 1)) - cited_turns)
    report += ["", "## 기계 점검", "", f"정확히 인용된 원문 줄 {len(cited_turns)}/{len(lines)}개"]
    if missing:
        report.extend(["", f"정확한 인용이 없는 원문 줄 {', '.join(map(str, missing))}번"])
    report.append("")
    report.extend(f"- {issue}" for issue in issues)
    if not issues:
        report.append("형식, 사실 ID, 의존 관계, 근거 인용 검사 통과.")
    if not facts and content:
        report += ["", "## 모델 응답 원문", ""]
        report.extend(f"    {line}" for line in content.split("\n"))
    return "\n".join(report) + "\n"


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
            if response.get("model") != MODEL:
                issues.append("응답 모델 이름이 요청 모델과 다릅니다.")
        except (KeyError, TypeError, ValueError):
            issues.append("로컬 서버 응답 형식이 올바르지 않습니다.")
            content, usage = "", {}
    facts, violations, cited_turns = validate(content, sample["dialogue"]) if content else ([], [], set())
    if not content and not request_failed:
        issues.append("모델 응답 내용이 비어 있습니다.")
    issues.extend(violations)
    return facts, issues, cited_turns, content, usage, finish


def decompose_once(prompt, sample):
    body = json.dumps(payload_for(prompt, sample["dialogue"])).encode("utf-8")
    started = time.monotonic()
    response, error, raw = None, None, b""
    try:
        with closing(HTTPConnection(HOST, PORT, timeout=600)) as connection:
            connection.request("POST", COMPLETIONS, body=body,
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


def record_result(label, sample, result, raw_dir, review_dir):
    raw, response, error, elapsed = result
    (raw_dir / f"{label}.body").write_bytes(raw)
    facts, issues, cited_turns, content, usage, finish = evaluate(sample, response, error is not None)
    write_json(raw_dir / f"{label}.json", {"error": error, "elapsed_seconds": round(elapsed, 3),
                                         "usage": usage, "finish_reason": finish, "issues": issues})
    (review_dir / f"{label}.md").write_text(render_review(sample, facts, issues, cited_turns, content), encoding="utf-8")
    entry = f"- [대화 {label}]({label}.md) · 사실 {len(facts)}개 · 점검 오류 {len(issues)}개"
    counts = {"requests": 1, "request_failures": int(error is not None), "facts": len(facts),
              "dialogues_with_issues": int(bool(issues)), "issues": len(issues),
              "source_turns": len(source_lines(sample["dialogue"])), "exactly_cited_turns": len(cited_turns),
              "ambiguity_fields": sum(isinstance(fact, dict) and bool(fact.get("ambiguity")) for fact in facts),
              "prompt_tokens": usage.get("prompt_tokens", 0) or 0,
              "completion_tokens": usage.get("completion_tokens", 0) or 0, "request_seconds": elapsed}
    status = f"요청 오류 {error}" if error else f"사실 {len(facts)}개, 점검 오류 {len(issues)}개"
    print(f"대화 {label}/{SAMPLE_SIZE} · {status} · {elapsed:.1f}초", flush=True)
    return entry, counts, finish


def generate():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    samples = manifest["samples"]
    assert manifest["seed"] == SEED and len(samples) == len({sample["id"] for sample in samples}) == SAMPLE_SIZE
    assert [sample["number"] for sample in samples] == list(range(1, SAMPLE_SIZE + 1))
    prompt_bytes = PROMPT.read_bytes()
    prompt = prompt_bytes.decode("utf-8")
    raw_dir, review_dir = PRIVATE / "responses", PRIVATE / "review"
    raw_dir.mkdir()
    review_dir.mkdir()
    started_at = datetime.now(timezone.utc).isoformat()
    totals, finish_reasons = Counter(), Counter()
    entries = {}
    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        calls = {executor.submit(decompose_once, prompt, sample): sample for sample in samples}
        for call in as_completed(calls):
            sample = calls[call]
            label = f"{sample['number']:02d}"
            entries[label], counts, finish = record_result(label, sample, call.result(), raw_dir, review_dir)
            totals.update(counts)
            finish_reasons[str(finish)] += 1

    index = ["# 대화별 검토", "", *(entries[label] for label in sorted(entries))]
    (review_dir / "README.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    totals["request_seconds"] = round(totals["request_seconds"], 3)
    write_json(HERE / "run_summary.json", {
        "started_at_utc": started_at, "ended_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL, "temperature": 0, "thinking": False, "seed": SEED, "max_tokens": MAX_TOKENS,
        "request_concurrency": WORKERS,
        "pool_size": manifest["pool_size"], "sample_size": SAMPLE_SIZE,
        "validation_revision": manifest["validation_revision"], "prompt_sha256": sha256(prompt_bytes).hexdigest(),
        "totals": dict(totals), "finish_reasons": dict(finish_reasons), "external_api_cost_usd": 0,
        "gpu_cost_usd": None,
    })


def normalize_review_content(content):
    if not isinstance(content, str):
        return content, False, False
    lines = content.strip().splitlines(keepends=True)
    fenced = len(lines) >= 3 and lines[0].strip().casefold() in {"```", "```json"} and lines[-1].strip() == "```"
    candidate = "".join(lines[1:-1]) if fenced else content
    try:
        document = json.loads(candidate, object_pairs_hook=object_without_duplicate_keys)
    except ValueError:
        return content, False, False
    wrapped = isinstance(document, list)
    if wrapped:
        candidate = '{"facts":' + candidate + '}'
    return candidate, wrapped, fenced


def offline_review():
    samples = json.loads(MANIFEST.read_text(encoding="utf-8"))["samples"]
    strict = json.loads((HERE / "run_summary.json").read_text(encoding="utf-8"))["totals"]
    raw_dir, review_dir = PRIVATE / "responses", PRIVATE / "review_offline"
    review_dir.mkdir()
    totals = Counter()
    index = ["# 대화별 오프라인 검토", "", "최상위 JSON 배열 또는 코드펜스 형식의 응답을 같은 기준으로 재점검했습니다.", ""]
    for sample in samples:
        label = f"{sample['number']:02d}"
        attempt = json.loads((raw_dir / f"{label}.json").read_text(encoding="utf-8"))
        request_failed = attempt["error"] is not None
        response = None if request_failed else json.loads((raw_dir / f"{label}.body").read_bytes())
        wrapped, fenced = False, False
        if isinstance(response, dict) and isinstance(response.get("choices"), list) and len(response["choices"]) == 1:
            message = response["choices"][0].get("message", {})
            message["content"], wrapped, fenced = normalize_review_content(message.get("content"))

        facts, issues, cited_turns, content, _, _ = evaluate(sample, response, request_failed)
        report = render_review(sample, facts, issues, cited_turns, content)
        if wrapped or fenced:
            report += "\n## 원본 응답의 형식 검사\n\n"
            if wrapped:
                report += "- 최상위 배열에 facts 키를 붙였습니다.\n"
            if fenced:
                report += "- 응답을 감싼 코드펜스를 제거했습니다.\n"
            report += "\n"
            report += "\n".join(f"- {issue}" for issue in attempt["issues"]) + "\n"
        (review_dir / f"{label}.md").write_text(report, encoding="utf-8")
        state = (" · 최상위 배열" if wrapped else "") + (" · 코드펜스" if fenced else "")
        index.append(f"- [대화 {label}]({label}.md) · 사실 {len(facts)}개 · 점검 오류 {len(issues)}개{state}")
        totals.update({"top_level_arrays_wrapped": int(wrapped), "code_fences_removed": int(fenced), "facts": len(facts),
                       "dialogues_with_issues": int(bool(issues)), "issues": len(issues),
                       "source_turns": len(source_lines(sample["dialogue"])), "exactly_cited_turns": len(cited_turns),
                       "ambiguity_fields": sum(isinstance(fact, dict) and bool(fact.get("ambiguity")) for fact in facts)})

    keys = ("facts", "dialogues_with_issues", "issues", "source_turns", "exactly_cited_turns", "ambiguity_fields")
    (review_dir / "README.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    write_json(HERE / "offline_review_summary.json", {
        "sample_size": len(samples), "new_generation_requests": 0,
        "top_level_arrays_wrapped": totals["top_level_arrays_wrapped"],
        "code_fences_removed": totals["code_fences_removed"],
        "original": {key: strict[key] for key in keys},
        "offline_review": {key: totals[key] for key in keys},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="로컬 SAMSum 대화 20개 사실 분해")
    parser.add_argument("action", choices=("prepare", "generate", "review"), help="표본 고정, 로컬 Qwen 호출, 또는 오프라인 재점검")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "generate":
        generate()
    else:
        offline_review()
