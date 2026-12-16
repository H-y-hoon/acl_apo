"""Decompose the locked 300 dialogues and preserve every returned fact."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import re
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent))
from stage2a_pilot import decompose as pilot
from stage2a_event import decompose as event

PRIVATE = pilot.ROOT / "logs/stage2a_full_qwen"
ORDINALS = tuple(f"{n:03d}" for n in range(1, 301))
WORKERS = 32


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def load_json(data):
    return json.loads(data, object_pairs_hook=pilot.object_without_duplicate_keys)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def put_json(path, value):
    if path.exists():
        require(load_json(path.read_bytes()) == value, f"Existing output differs: {path.name}")
    else:
        pilot.write_json(path, value)


def prepare_samples():
    ids = load_json(pilot.ID_SOURCE.read_bytes())
    fixed_ids = load_json((pilot.ROOT / "logs/stage1_fixed3/validation_ids.json").read_bytes())
    require(ids == fixed_ids and len(ids) == len(set(ids)) == len(ORDINALS)
            and all(isinstance(id_, str) for id_ in ids), "Invalid validation ID pool or order")
    reuse_samples = load_json(event.MANIFEST.read_bytes())
    require(digest(event.MANIFEST) == event.SAMPLE_SHA256, "Existing event manifest hash differs")
    (validation_csv,) = pilot.SNAPSHOTS.glob("*/validation.csv")
    require(validation_csv.parent.name == reuse_samples["validation_revision"], "Validation cache revision differs")
    data = pilot.pd.read_csv(validation_csv, usecols=["id", "dialogue"], dtype=str, keep_default_na=False)
    dialogues = data.set_index("id")["dialogue"]
    require(dialogues.index.is_unique and set(ids) <= set(dialogues.index), "Missing or duplicate data IDs")
    samples = [{"number": index, "id": id_, "dialogue": dialogues.loc[id_]}
               for index, id_ in enumerate(ids, 1)]
    require(all(sample["dialogue"].strip() for sample in samples), "Empty validation dialogue")
    existing = reuse_samples["samples"]
    require([sample["number"] for sample in existing] == list(range(1, 21))
            and len({sample["id"] for sample in existing}) == 20
            and all(sample["id"] in ids and sample["dialogue"] == dialogues.loc[sample["id"]]
                    for sample in existing), "Existing event dialogues differ from validation originals")
    reuse_numbers = {sample["id"]: sample["number"] for sample in existing}
    return dict(zip(ORDINALS, samples, strict=True)), reuse_numbers


def parse_response(response, sample):
    choice, = response["choices"]
    message = choice["message"]
    require(response["model"] == pilot.MODEL and choice["finish_reason"] == "stop"
            and not (message.get("reasoning") or message.get("reasoning_content")),
            "Unexpected response model, finish reason, or thinking")
    require(isinstance(message["content"], str) and message["content"].strip(), "Empty content")
    message["content"], wrapped, fenced = pilot.normalize_review_content(message["content"])
    facts, issues, turns, _, usage, finish, event_count = event.evaluate(sample, response, False)
    require(isinstance(usage, dict) and finish == "stop", "Unexpected response envelope")
    ids = [fact["id"] for fact in facts]
    require(ids and len(ids) == len(set(ids)) and all(re.fullmatch(r"F[1-9][0-9]*", id_) for id_ in ids),
            "Missing or ambiguous fact IDs")
    require(all(isinstance(fact["statement"], str) and fact["statement"].strip() for fact in facts),
            "Missing fact statement")
    return [{"id": fact["id"], "statement": fact["statement"]} for fact in facts], {
        "usage": usage, "fact_count": len(facts), "event_count": event_count,
        "source_turns": len(pilot.source_lines(sample["dialogue"])), "exactly_cited_turns": len(turns),
        "wrapped_top_level_array": wrapped, "removed_code_fence": fenced, "issues": issues,
    }


def run():
    PRIVATE.mkdir(mode=0o700, exist_ok=True)
    out = PRIVATE / "decomposition"
    out.mkdir(mode=0o700, exist_ok=True)
    require(not (PRIVATE / "facts.json").exists(), "Decomposition is already complete")
    samples, reuse_numbers = prepare_samples()
    put_json(PRIVATE / "sample.json", {"samples": list(samples.values())})
    prompt = event.PROMPT.read_bytes()
    require(sha256(prompt).hexdigest() == event.APPROVED_PROMPT_SHA256, "Existing prompt hash differs")
    prompt = prompt.decode()
    rows, results = {}, {}

    def accept(ordinal, raw_path, *, error=None, elapsed=None, reused_number=None, retry_reason=None):
        raw = raw_path.read_bytes()
        notes = {"raw_sha256": sha256(raw).hexdigest(), "reused_number": reused_number,
                 "request_error": error, "elapsed_seconds": elapsed, "retry_reason": retry_reason}
        try:
            require(error is None, "Request did not complete")
            rows[ordinal], details = parse_response(load_json(raw), samples[ordinal])
            notes.update(details)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            notes["validation_error"] = f"{type(exc).__name__}: {exc}"
            try:
                notes["usage"] = load_json(raw).get("usage")
            except (ValueError, AttributeError):
                pass
        return notes

    pending = {}
    for ordinal, sample in samples.items():
        reused_number = reuse_numbers.get(sample["id"])
        if reused_number is not None:
            previous = event.PRIVATE / "responses" / f"{reused_number:02d}.body"
            results[ordinal] = accept(ordinal, previous, reused_number=reused_number)
            require(ordinal in rows, f"Existing event response requires review for {ordinal}")
        else:
            stem = out / f"{ordinal}_1"
            if stem.with_suffix(".json").exists():
                previous = load_json(stem.with_suffix(".json").read_bytes())
                require(previous["raw_sha256"] == digest(stem.with_suffix(".body")), f"Response hash differs for {ordinal}")
                results[ordinal] = accept(ordinal, stem.with_suffix(".body"), error=previous["request_error"],
                                          elapsed=previous["elapsed_seconds"])
            else:
                require(not stem.with_suffix(".body").exists(), f"Incomplete existing attempt for {ordinal}")
                pending[ordinal] = sample

    require(len(reuse_numbers) + len(pending) + sum(notes["reused_number"] is None
            for notes in results.values()) == 300, "Invalid request count")
    started = utc_now()
    print(f"{started} | 20개 기존 분해 확인 · 새 분해 요청 {len(pending)}건 · 동시 {WORKERS}", flush=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        calls = {executor.submit(pilot.decompose_once, prompt, sample): ordinal for ordinal, sample in pending.items()}
        for count, call in enumerate(as_completed(calls), 1):
            ordinal = calls[call]
            raw, _, error, elapsed = call.result()
            raw_path = out / f"{ordinal}_1.body"
            with raw_path.open("xb") as stream:
                stream.write(raw)
            results[ordinal] = accept(ordinal, raw_path, error=error, elapsed=round(elapsed, 3))
            pilot.write_json(raw_path.with_suffix(".json"), results[ordinal])
            if count % 10 == 0 or ordinal not in rows:
                print(f"분해 응답 {count}/{len(pending)} · 누적 사용 가능 {len(rows)}/300", flush=True)
    missing = [ordinal for ordinal in ORDINALS if ordinal not in rows]
    if missing:
        put_json(PRIVATE / "decomposition_failures.json", {n: results[n] for n in missing})
        raise ValueError(f"Decomposition requires review for {len(missing)} response(s)")

    facts_path = PRIVATE / "facts.json"
    put_json(facts_path, {n: rows[n] for n in ORDINALS})
    put_json(PRIVATE / "decomposition_audit.json", {n: results[n] for n in ORDINALS})
    totals = Counter()
    for row in results.values():
        totals.update(facts=row["fact_count"], events=row["event_count"], source_turns=row["source_turns"],
                      exactly_cited_turns=row["exactly_cited_turns"], flagged_dialogues=int(bool(row["issues"])),
                      validation_issues=len(row["issues"]), wrapped_arrays=int(row["wrapped_top_level_array"]),
                      removed_code_fences=int(row["removed_code_fence"]))
        if row["reused_number"] is None:
            totals.update({key: row["usage"][key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")})
    put_json(PRIVATE / "decomposition_summary.json", {
        "started_at_utc": started, "completed_at_utc": utc_now(),
        "validation_id_source": str(pilot.ID_SOURCE.relative_to(pilot.ROOT)),
        "validation_ids_sha256": digest(pilot.ID_SOURCE),
        "decompose_prompt_sha256": event.APPROVED_PROMPT_SHA256, "sample_sha256": digest(PRIVATE / "sample.json"),
        "facts_sha256": digest(facts_path), "concurrency": WORKERS, "model": pilot.MODEL, "temperature": 0,
        "seed": pilot.SEED, "thinking": False, "max_tokens": pilot.MAX_TOKENS,
        "reuse_count": len(reuse_numbers), "new_dialogue_count": len(ORDINALS) - len(reuse_numbers),
        "external_api_cost_usd": 0, "gpu_cost_usd": None, "totals": dict(totals),
    })
    print(f"분해 300개 봉인 완료 · 사실 {totals['facts']}개 · 점검 표시 대화 {totals['flagged_dialogues']}개", flush=True)


if __name__ == "__main__":
    run()
