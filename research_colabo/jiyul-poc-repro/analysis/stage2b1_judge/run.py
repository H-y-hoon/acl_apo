"""Run 2-B Qwen judges using only generated summaries and their fact mappings."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
from pathlib import Path
import random
import re
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent))
from stage21_importance import run as prior


SOURCE = ROOT / "logs/stage2a_full_qwen"
MAPPING = ROOT / "logs/stage2b1_mapping"
OUTPUT = ROOT / "logs/stage2b1_judge"
WORKERS = 32
ARMS = ("A", "B", "forward", "reverse")
PAIR_VALUES = {"left", "right", "both", "neither", "uncertain"}
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")
StageError = prior.StageError
require, load_json, json_bytes = prior.require, prior.load_json, prior.json_bytes


def seal_file(path, raw):
    if path.exists():
        require(path.read_bytes() == raw, f"Sealed artifact differs: {path.name}")
    else:
        temporary = path.with_suffix(path.suffix + ".pending")
        temporary.write_bytes(raw)
        temporary.replace(path)
    return sha256(raw).hexdigest()


def read_inputs(paths, expected_count):
    raw = {name: Path(path).read_bytes() for name, path in paths.items()}
    sources = {name: load_json(data) for name, data in raw.items()}
    samples = sources["samples"]["samples"]
    require([sample["number"] for sample in samples] == list(range(1, expected_count + 1)),
            "Unexpected sample count or order")
    require(len({sample["id"] for sample in samples}) == expected_count, "Duplicate sample ID")
    ordinals = [f"{sample['number']:03d}" for sample in samples]
    facts, summaries, labels = (sources[name] for name in ("facts", "summaries", "labels"))
    require(all(set(data) == set(ordinals) for data in (facts, summaries, labels)),
            "The sample, fact, summary and label ordinals differ")
    dialogues = {}
    for ordinal, sample in zip(ordinals, samples, strict=True):
        require(isinstance(sample["dialogue"], str) and sample["dialogue"].strip(), "Empty dialogue")
        require(isinstance(summaries[ordinal], str) and summaries[ordinal].strip(), "Empty generated summary")
        ids = [fact["id"] for fact in facts[ordinal]]
        require(ids and len(set(ids)) == len(ids) and all(re.fullmatch(r"F[1-9][0-9]*", fact_id) for fact_id in ids),
                f"Invalid fact ID at {ordinal}")
        require(all(set(fact) == {"id", "statement"} and isinstance(fact["statement"], str)
                    and fact["statement"].strip() for fact in facts[ordinal]), f"Invalid fact at {ordinal}")
        require(set(labels[ordinal]) == set(ids)
                and all(label in prior.LABELS for label in labels[ordinal].values()), f"Invalid labels at {ordinal}")
        dialogues[ordinal] = sample["dialogue"]
    return dialogues, facts, summaries, labels, {name: sha256(data).hexdigest() for name, data in raw.items()}


def match_facts(facts, labels):
    included = [fact["id"] for fact in facts if labels[fact["id"]] == "Included"]
    if not included:
        return []
    word_counts = {fact["id"]: len(fact["statement"].split()) for fact in facts}
    pairs = []
    for fact in facts:
        absent = fact["id"]
        if labels[absent] != "Absent":
            continue
        # min keeps the first included fact in original list order when lengths tie.
        nearest = min(included, key=lambda present: abs(word_counts[present] - word_counts[absent]))
        pairs.append({"in": nearest, "out": absent})
    return pairs


def balance_pair_order(pairs_by_ordinal):
    # Keep the imbalance at most one pair within each dialogue and across the run.
    rng = random.Random(prior.QWEN_SETTINGS["seed"])
    odd_dialogues = sum(len(pairs) % 2 for pairs in pairs_by_ordinal.values())
    extras = [False, True] * (odd_dialogues // 2)
    if odd_dialogues % 2:
        extras.append(rng.choice([False, True]))
    rng.shuffle(extras)
    order = {}
    for ordinal, pairs in pairs_by_ordinal.items():
        sides = [False, True] * (len(pairs) // 2)
        if len(pairs) % 2:
            sides.append(extras.pop())
        rng.shuffle(sides)
        order[ordinal] = sides
    return order


def prepare_requests(dialogues, facts, summaries, labels, examples):
    importance_prompt = (HERE / "importance_prompt.txt").read_text(encoding="utf-8")
    pair_prompt = (HERE / "pair_prompt.txt").read_text(encoding="utf-8")
    pairs_by_ordinal = {n: match_facts(facts[n], labels[n]) for n in dialogues}
    order = balance_pair_order(pairs_by_ordinal)
    requests, expected, forward_in_left = {}, {}, {}
    for ordinal, dialogue in dialogues.items():
        all_ids = [fact["id"] for fact in facts[ordinal]]
        absent = [fact_id for fact_id in all_ids if labels[ordinal][fact_id] == "Absent"]
        if not absent:
            continue
        shared = {"examples": examples, "target_dialogue": dialogue,
                  "generated_summary": summaries[ordinal], "facts": facts[ordinal]}
        targets = {"A": {"target_fact_ids": absent}, "B": {"target_fact_ids": all_ids}}
        for direction in ("forward", "reverse"):
            pairs = []
            for index, (pair, in_left) in enumerate(zip(pairs_by_ordinal[ordinal], order[ordinal], strict=True), 1):
                left, right = (pair["in"], pair["out"]) if in_left else (pair["out"], pair["in"])
                if direction == "reverse":
                    left, right = right, left
                pairs.append({"pair_id": f"P{index}", "left": left, "right": right})
            if pairs:
                targets[direction] = {"pairs": pairs}
        forward_in_left[ordinal] = order[ordinal]
        for arm, target in targets.items():
            key = f"{ordinal}_{arm}"
            system = importance_prompt if arm in {"A", "B"} else pair_prompt
            requests[key] = {
                **prior.QWEN_SETTINGS,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": json_bytes({**shared, **target}).decode()}],
            }
            expected[key] = target["target_fact_ids"] if arm in {"A", "B"} else [
                pair["pair_id"] for pair in target["pairs"]]
    return requests, expected, pairs_by_ordinal, forward_in_left


def parse_response(raw, status, arm, expected_ids):
    require(status.get("http_status") == 200, "Qwen request failed")
    response = load_json(raw)
    usage = response["usage"]
    require(all(type(usage.get(key)) is int and usage[key] >= 0 for key in TOKEN_FIELDS)
            and usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"],
            "Invalid token counts")
    status["usage"] = usage
    choice, = response["choices"]
    message = choice["message"]
    require(response["model"] == prior.QWEN_SETTINGS["model"] and choice["finish_reason"] == "stop"
            and not (message.get("reasoning") or message.get("reasoning_content")),
            "Unexpected Qwen model, termination, or thinking output")
    content = message["content"].strip()
    lines = content.splitlines()
    if len(lines) >= 3 and lines[0].strip().casefold() in {"```", "```json"} and lines[-1].strip() == "```":
        content = "\n".join(lines[1:-1])
        status["removed_code_fence"] = True
    values = load_json(content)
    require(isinstance(values, dict) and set(values) == set(expected_ids), "Response IDs differ from the request")
    if arm in {"A", "B"}:
        require(all(type(value) is int and 0 <= value <= 3 for value in values.values()), "Invalid importance score")
    else:
        require(all(isinstance(value, str) and value in PAIR_VALUES for value in values.values()),
                "Invalid pair preference")
    if list(values) != expected_ids:
        status["normalized_key_order"] = True
    return {key: values[key] for key in expected_ids}


def send_request(request):
    started = time.monotonic()
    raw, status = b"", {}
    try:
        with closing(HTTPConnection(prior.pilot.HOST, prior.pilot.PORT, timeout=600)) as connection:
            connection.request("POST", prior.pilot.COMPLETIONS, body=json_bytes(request),
                               headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"})
            response = connection.getresponse()
            status["http_status"] = response.status
            raw = response.read()
    except (HTTPException, OSError) as error:
        status["request_error_type"] = type(error).__name__
    status["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return raw, status


def judge_one(directory, key, request, expected_ids):
    arm = key.split("_", 1)[1]
    attempts = []
    for number in range(1, 4):
        path = directory / f"{key}_{number}.json"
        if path.exists():
            stored = load_json(path.read_bytes())
            raw = path.with_suffix(".body").read_bytes()
            require(stored["raw_sha256"] == sha256(raw).hexdigest(), f"Stored response changed: {key}")
            status = {name: stored[name] for name in ("http_status", "request_error_type", "elapsed_seconds")
                      if name in stored}
        else:
            raw, status = send_request(request)
        status["raw_sha256"] = seal_file(path.with_suffix(".body"), raw)
        try:
            result = parse_response(raw, status, arm, expected_ids)
        except (StageError, ValueError, KeyError, TypeError, AttributeError) as error:
            result = None
            status["validation_error"] = f"{type(error).__name__}: {error}"
        seal_file(path, json_bytes(status))
        attempts.append(status)
        if result is not None:
            return result, attempts
    return None, attempts


def canonical_choice(value, in_left):
    if value in {"left", "right"}:
        return "keep" if (value == "left") == in_left else "swap"
    return value


def make_predictions(results, pairs_by_ordinal, order):
    predictions = {}
    for ordinal, matched in pairs_by_ordinal.items():
        pairs = []
        for index, (pair, in_left) in enumerate(zip(matched, order.get(ordinal, []), strict=True), 1):
            pair_id = f"P{index}"
            pairs.append({**pair,
                          "forward": canonical_choice(results[f"{ordinal}_forward"][pair_id], in_left),
                          "reverse": canonical_choice(results[f"{ordinal}_reverse"][pair_id], not in_left)})
        predictions[ordinal] = {"A": results.get(f"{ordinal}_A", {}), "B": results.get(f"{ordinal}_B", {}),
                                "pairs": pairs}
    return predictions


def summarize_usage(attempts, results):
    totals = {condition: Counter() for condition in ("A", "B", "C")}
    for key, entries in attempts.items():
        arm = key.split("_", 1)[1]
        total = totals[arm if arm in {"A", "B"} else "C"]
        total.update(requests=1, attempts=len(entries), validated=int(key in results))
        for entry in entries:
            total.update({name: entry.get("usage", {}).get(name, 0) for name in TOKEN_FIELDS})
            total.update(usage_responses=int("usage" in entry), request_seconds=entry["elapsed_seconds"],
                         removed_code_fences=int(entry.get("removed_code_fence", False)),
                         normalized_key_order=int(entry.get("normalized_key_order", False)))
    for total in totals.values():
        total["request_seconds"] = round(total["request_seconds"], 3)
    return {condition: dict(total) for condition, total in totals.items()}


def run_judges(samples_path, facts_path, summaries_path, labels_path, output_dir, *, expected_count):
    paths = {"samples": samples_path, "facts": facts_path, "summaries": summaries_path, "labels": labels_path}
    dialogues, facts, summaries, labels, input_hashes = read_inputs(paths, expected_count)
    requests, expected, pairs, order = prepare_requests(dialogues, facts, summaries, labels, prior.read_fixed_examples())
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    sealed_path = output / "seal.json"
    predictions_path = output / "predictions.json"
    responses = output / "responses"
    responses.mkdir(exist_ok=True, mode=0o700)
    request_hash = seal_file(output / "qwen_requests.json", json_bytes(requests))
    plan = {"input_sha256": input_hashes, "requests_sha256": request_hash, "sample_count": expected_count,
            "request_count_by_arm": {arm: sum(key.endswith(f"_{arm}") for key in requests) for arm in ARMS},
            "matched_pair_count": sum(map(len, pairs.values())),
            "forward_included_left_count": sum(sum(sides) for sides in order.values())}
    seal_file(output / "plan.json", json_bytes(plan))
    if sealed_path.exists():
        seal = load_json(sealed_path.read_bytes())
        raw_predictions = predictions_path.read_bytes()
        require(all(seal[key] == value for key, value in plan.items())
                and seal["predictions_sha256"] == sha256(raw_predictions).hexdigest()
                and seal["usage_sha256"] == prior.file_hash(output / "usage.json"), "Existing seal does not match")
        return load_json(raw_predictions)
    start = time.monotonic()
    started_at = prior.utc_now()
    print(f"{started_at} | Qwen 판정 요청 {len(requests)}건 · C 매칭 {plan['matched_pair_count']}쌍 · 동시 {WORKERS}",
          flush=True)
    results, attempts = {}, {}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        jobs = {pool.submit(judge_one, responses, key, request, expected[key]): key for key, request in requests.items()}
        for count, job in enumerate(as_completed(jobs), 1):
            key = jobs[job]
            result, attempts[key] = job.result()
            if result is not None:
                results[key] = result
            if count % 50 == 0 or count == len(requests) or result is None:
                print(f"Qwen 응답 {count}/{len(requests)} 처리 · 검증 {len(results)}건", flush=True)
    usage = {"started_at_utc": started_at, "completed_at_utc": prior.utc_now(),
             "wall_seconds": round(time.monotonic() - start, 3), "concurrency": WORKERS,
             "model_settings": prior.QWEN_SETTINGS, "by_condition": summarize_usage(attempts, results),
             "external_api_cost_usd": 0, "gpu_cost_usd": None}
    if len(results) != len(requests):
        seal_file(output / "failed_usage.json", json_bytes(usage))
    require(len(results) == len(requests), f"Qwen 검증 실패 {len(requests) - len(results)}건. 응답 기록을 확인하세요.")
    require(all(prior.file_hash(Path(path)) == input_hashes[name] for name, path in paths.items()),
            "Inputs changed during judging")
    predictions = make_predictions(results, pairs, order)
    predictions_hash = seal_file(predictions_path, json_bytes(predictions))
    require(prior.file_hash(predictions_path) == predictions_hash, "Written predictions do not match")
    usage_hash = seal_file(output / "usage.json", json_bytes(usage))
    seal_file(sealed_path, json_bytes({**plan, "sealed_at_utc": usage["completed_at_utc"],
              "validated_response_count": len(results), "predictions_sha256": predictions_hash,
              "usage_sha256": usage_hash,
              "responses_sha256": {key: [entry["raw_sha256"] for entry in attempts[key]] for key in requests}}))
    print(f"Qwen {len(results)}건 검증 완료 · 예측 SHA-256 {predictions_hash}", flush=True)
    return predictions


def main():
    # These fingerprints identify the frozen one-pass validation dialogues and facts.
    source_hashes = {"sample.json": "f522c144462fd3490d5b42d7a0d206c90368b71fc8cf8a89a6079b14e2e256f8",
                     "facts.json": "00b6ce26909b45402a62fc3b3258d0a21cd5427e8f8979219bf54d807dcf942c"}
    require(all(prior.file_hash(SOURCE / name) == digest for name, digest in source_hashes.items()),
            "Frozen validation input changed")
    run_judges(SOURCE / "sample.json", SOURCE / "facts.json", MAPPING / "summaries.json", MAPPING / "labels.json",
               OUTPUT, expected_count=300)


if __name__ == "__main__":
    main()
