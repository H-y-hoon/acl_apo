"""Score all locked facts with the approved three Qwen inputs and seal the results."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
import time

from decompose import (ORDINALS, PRIVATE, WORKERS, digest, event, load_json, parse_response, pilot,
                       prepare_samples, put_json, require, utc_now)
from stage21_importance import run as previous

ARMS = ("A", "B", "C")
KEYS = tuple(f"{n}_{arm}" for n in ORDINALS for arm in ARMS)
EXAMPLE_SENTENCE = "The three dialogue and human summary pairs illustrate the task."
GUIDELINE_SENTENCE = "The supplied inclusion guideline describes what to include in the summary."


def prepare_requests():
    samples_path = PRIVATE / "sample.json"
    facts_path = PRIVATE / "facts.json"
    samples, reused_numbers = prepare_sample_inputs(samples_path)
    facts = load_json(facts_path.read_bytes())
    decomposition = load_json((PRIVATE / "decomposition_summary.json").read_bytes())
    require(digest(samples_path) == decomposition["sample_sha256"]
            and digest(facts_path) == decomposition["facts_sha256"], "Decomposition hashes differ")
    require(tuple(facts) == ORDINALS, "Facts order differs")
    response_file = PRIVATE / "decomposition_audit.json"
    audit = load_json(response_file.read_bytes())
    require(tuple(audit) == ORDINALS, "Audit order differs")

    base = (previous.HERE / "qwen_prompt.txt").read_text(encoding="utf-8")
    require(base.count(EXAMPLE_SENTENCE) == 1, "Existing importance prompt differs")
    systems = {"A": base.replace(EXAMPLE_SENTENCE + " ", ""), "B": base,
               "C": base.replace(EXAMPLE_SENTENCE, GUIDELINE_SENTENCE)}
    require(systems["A"] == systems["C"].replace(GUIDELINE_SENTENCE + " ", ""), "Common importance prompt differs")
    guideline_path = pilot.ROOT / "logs/stage1_fixed3/guidelines.json"
    guideline = load_json(guideline_path.read_bytes())["C"]
    require(isinstance(guideline, str) and guideline.strip(), "Missing C inclusion guideline")
    examples = previous.read_fixed_examples()
    prior_requests = load_json((previous.PRIVATE / "qwen_requests.json").read_bytes())
    expected, requests = {}, {}
    replayed = 0
    for ordinal, sample in zip(ORDINALS, samples, strict=True):
        fact_list = facts[ordinal]
        check_fact_source(ordinal, sample, fact_list, audit[ordinal], reused_numbers)
        shared = {"target_dialogue": sample["dialogue"], "facts": fact_list}
        targets = {"A": shared, "B": {"examples": examples, **shared}, "C": {"inclusion_guideline": guideline, **shared}}
        for arm in ARMS:
            key = f"{ordinal}_{arm}"
            requests[key] = {
                **previous.QWEN_SETTINGS,
                "messages": [{"role": "system", "content": systems[arm]},
                             {"role": "user", "content": previous.json_bytes(targets[arm]).decode()}],
            }
            payload = load_json(requests[key]["messages"][1]["content"])
            exclusive = {"A": (), "B": ("examples",), "C": ("inclusion_guideline",)}[arm]
            require(tuple(payload) == (*exclusive, *shared) and all(payload[k] == v for k, v in shared.items()),
                    f"Importance condition input mismatch: {key}")
            require(arm != "B" or payload["examples"] == examples, "Fixed train examples differ")
            require(arm != "C" or payload["inclusion_guideline"] == guideline, "C guideline changed")
            expected[key] = [fact["id"] for fact in fact_list]
        if sample["id"] in reused_numbers:
            n = reused_numbers[sample["id"]]
            old = prior_requests[f"{n:02d}_A"]
            require(previous.json_bytes(old) == previous.json_bytes(requests[f"{ordinal}_B"]),
                    f"2-1 A request body differs: {ordinal}")
            replayed += 1

    require(tuple(requests) == tuple(expected) == KEYS and replayed == 20, "Importance request set is incomplete")
    input_audit = {
        "shared_target_and_facts_verified": len(ORDINALS),
        "stage21_A_request_body_exactly_replayed_as_B": replayed,
        "facts_verified_against_raw_decomposition": len(ORDINALS),
        "sample_sha256": digest(samples_path), "facts_sha256": digest(facts_path),
        "guideline_c_text_sha256": sha256(guideline.encode()).hexdigest(),
        "fixed_train_examples_sha256": sha256(previous.json_bytes(examples)).hexdigest(),
        "system_prompt_sha256": {k: sha256(v.encode()).hexdigest() for k, v in systems.items()},
    }
    return requests, expected, input_audit


def prepare_sample_inputs(samples_path):
    checked, reused_numbers = prepare_samples()
    manifest = load_json(samples_path.read_bytes())
    require(tuple(manifest) == ("samples",) and manifest["samples"] == list(checked.values()), "Locked samples differ")
    return manifest["samples"], reused_numbers


def check_fact_source(ordinal, sample, fact_list, audit, reused_numbers):
    n = reused_numbers.get(sample["id"])
    require(audit["reused_number"] == n, f"Source mapping differs: {ordinal}")
    raw_path = event.PRIVATE / "responses" / f"{n:02d}.body" if n is not None else (
        PRIVATE / "decomposition" / f"{ordinal}_1.body")
    require(digest(raw_path) == audit["raw_sha256"], f"Source hash differs: {ordinal}")
    verified, _ = parse_response(load_json(raw_path.read_bytes()), sample)
    require(fact_list == verified and all(tuple(fact) == ("id", "statement") for fact in fact_list),
            f"Fact order, ID or statement differs: {ordinal}")


def send(request):
    started = time.monotonic()
    raw, status = b"", {}
    try:
        with closing(HTTPConnection(pilot.HOST, pilot.PORT, timeout=600)) as connection:
            connection.request("POST", pilot.COMPLETIONS, body=previous.json_bytes(request),
                               headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"})
            response = connection.getresponse()
            status["http_status"] = response.status
            raw = response.read()
    except (HTTPException, OSError) as exc:
        status["request_error_type"] = type(exc).__name__
    return raw, {**status, "elapsed_seconds": round(time.monotonic() - started, 3)}


def parse_result(raw, status, ids):
    require(status.get("http_status") == 200 and "request_error_type" not in status, "Importance request did not complete")
    response = load_json(raw)
    usage = response["usage"]
    require(isinstance(usage, dict) and all(type(usage.get(k)) is int
            for k in ("prompt_tokens", "completion_tokens", "total_tokens")), "Unexpected token counters")
    status["usage"] = usage
    content = response["choices"][0]["message"]["content"].strip()
    lines = content.splitlines()
    status["removed_code_fence"] = (
        len(lines) >= 3 and lines[0].strip().casefold() in {"```", "```json"} and lines[-1].strip() == "```"
    )
    return previous.parse_qwen(raw, ids)


def run():
    requests, expected, checks = prepare_requests()
    request_path = PRIVATE / "qwen_requests.json"
    put_json(request_path, requests)
    put_json(PRIVATE / "importance_input_audit.json", checks)
    out = PRIVATE / "importance"
    out.mkdir(mode=0o700)
    started = utc_now()
    results, statuses = {}, {}
    print(f"{started} | 중요도 900개 요청 시작 · 동시 {WORKERS} · 기존 2-1 A 본문 20건 일치", flush=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        calls = {executor.submit(send, request): key for key, request in requests.items()}
        for count, call in enumerate(as_completed(calls), 1):
            key = calls[call]
            raw, status = call.result()
            raw_path = out / f"{key}_1.body"
            with raw_path.open("xb") as stream:
                stream.write(raw)
            status["raw_sha256"] = sha256(raw).hexdigest()
            try:
                results[key] = parse_result(raw, status, expected[key])
            except (previous.StageError, KeyError, ValueError, TypeError, IndexError, AttributeError) as exc:
                status["validation_error"] = f"{type(exc).__name__}: {exc}"
            statuses[key] = status
            pilot.write_json(raw_path.with_suffix(".json"), status)
            if count % 50 == 0 or key not in results:
                print(f"중요도 응답 {count}/900 · 누적 사용 가능 {len(results)}/900", flush=True)

    costs = {arm: Counter() for arm in ARMS}
    for key, status in statuses.items():
        costs[key[-1]].update({k: status["usage"][k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                               if k in status.get("usage", {})})
        costs[key[-1]].update(requests=1, request_seconds=status["elapsed_seconds"],
                              valid_responses=int(key in results),
                              removed_code_fences=int(status.get("removed_code_fence", False)))
    for cost in costs.values():
        cost["request_seconds"] = round(cost["request_seconds"], 3)
    put_json(PRIVATE / "importance_usage.json", {
        "started_at_utc": started, "completed_at_utc": utc_now(), "concurrency": WORKERS,
        "model_settings": previous.QWEN_SETTINGS, "by_condition": {k: dict(v) for k, v in costs.items()},
        "external_api_cost_usd": 0, "gpu_cost_usd": None,
    })

    missing = [key for key in KEYS if key not in results]
    if missing:
        put_json(PRIVATE / "importance_failures.json", {key: statuses[key] for key in missing})
        raise ValueError(f"Importance requires review for {len(missing)} response(s)")
    ordered = {n: {arm: results[f"{n}_{arm}"] for arm in ARMS} for n in ORDINALS}
    scores_path = PRIVATE / "scores.json"
    put_json(scores_path, ordered)
    reopened = load_json(scores_path.read_bytes())
    require(tuple(reopened) == ORDINALS and all(tuple(reopened[n]) == ARMS for n in ORDINALS), "Sealed score order differs")
    for key in KEYS:
        n, arm = key.split("_")
        raw_path = out / f"{key}_1.body"
        require(digest(raw_path) == statuses[key]["raw_sha256"]
                and previous.parse_qwen(raw_path.read_bytes(), expected[key]) == reopened[n][arm],
                f"Validated score or raw response differs: {key}")
    require(checks["sample_sha256"] == digest(PRIVATE / "sample.json")
            and checks["facts_sha256"] == digest(PRIVATE / "facts.json"), "Importance inputs changed after scoring")
    seal_path = PRIVATE / "qwen_seal.json"
    pending_seal = seal_path.with_suffix(".json.tmp")
    require(not seal_path.exists(), "Qwen seal already exists")
    pilot.write_json(pending_seal, {
        **checks, "sealed_at_utc": utc_now(), "request_count": len(KEYS), "validated_response_count": len(results),
        "requests_sha256": digest(request_path), "scores_sha256": digest(scores_path),
        "responses_sha256": {key: statuses[key]["raw_sha256"] for key in KEYS},
    })
    pending_seal.rename(seal_path)
    print("중요도 900건 · 전체 Qwen 입력, 출력, 원본 응답 해시 봉인 완료", flush=True)


if __name__ == "__main__":
    run()
