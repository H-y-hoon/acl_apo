"""Classify facts using the dialogue and fact list alone."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .inputs import HERE, OUT, ORDINALS, digest, freeze, mapping, plan_seal, read, require, validated_facts

URL = "http://localhost:8004/v1/chat/completions"
SETTINGS = {**mapping.rubric.QWEN_SETTINGS, "max_tokens": 4096}
CODES = "TNASDRMBG"


def parsed_response(raw):
    response = mapping.rubric.load_json(raw)
    choice, = response["choices"]
    require(response["model"] == SETTINGS["model"] and choice["finish_reason"] == "stop"
            and not choice["message"].get("reasoning_content") and not choice["message"].get("reasoning"),
            "Qwen model, stop reason or thinking differs")
    content, _, _ = mapping.rubric.pilot.normalize_review_content(choice["message"]["content"])
    return mapping.rubric.load_json(content)


def parse_fact(fact, row, repair=False):
    name, statement = fact["id"], fact["statement"]
    require(isinstance(row, list) and len(row) == 3, f"{name} must have three entries")
    codes, times, names = row
    require(isinstance(codes, str) and set(codes) <= set(CODES) and len(set(codes)) == len(codes),
            f"{name} codes are invalid")
    validated = []
    for code, anchors in [("T", times), ("N", names)]:
        # Codes decide category membership. Some otherwise valid replies put context in unused slots.
        if repair and code not in codes:
            anchors = []
        require(isinstance(anchors, list) and bool(anchors) == (code in codes),
                f"{name} {code} anchors don't match codes")
        require(all(isinstance(a, str) and a.strip() and a in statement for a in anchors),
                f"{name} {code} anchors must be exact substrings of the fact")
        validated.append(anchors)
    return {"codes": "".join(c for c in CODES if c in codes), "times": validated[0], "names": validated[1]}


def parse(raw, facts):
    parsed = parsed_response(raw)
    require(isinstance(parsed, dict) and set(parsed) == {fact["id"] for fact in facts}, "Qwen fact IDs differ")
    return {fact["id"]: parse_fact(fact, parsed[fact["id"]]) for fact in facts}


def usable_facts(raw, facts):
    output = {}
    try:
        parsed = parsed_response(raw)
    except (ValueError, KeyError, TypeError, AttributeError, mapping.rubric.StageError):
        return output
    if not isinstance(parsed, dict):
        return output
    for fact in facts:
        name = fact["id"]
        try:
            output[name] = parse_fact(fact, parsed[name], repair=True)
        except (ValueError, KeyError, TypeError, AttributeError, mapping.rubric.StageError):
            continue
    return output


def scan(path, facts):
    valid = None
    for body in sorted(path.glob("*.body")):
        try:
            labels = parse(body.read_bytes(), facts)
        except (ValueError, KeyError, TypeError, AttributeError, mapping.rubric.StageError):
            continue
        require(valid is None, "Qwen produced duplicate validated responses")
        valid = labels
    return valid


def judge(work, n, payload, facts):
    directory = work / "responses" / n
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    selection = directory / "selection.json"
    if selection.exists():
        saved = read(selection)
        if saved["method"] == "factwise_recovery":
            return {
                f["id"]: usable_facts((directory / saved["source"][f["id"]]).read_bytes(), [f])[f["id"]]
                for f in facts
            }
    existing = scan(directory, facts)
    if existing is not None:
        freeze(selection, {"method": "whole_response"})
        return existing
    accepted = {}
    sources = {}

    def incorporate(raw, file):
        for key, labels in usable_facts(raw, facts).items():
            if key not in accepted:
                accepted[key] = labels
                sources[key] = file.name

    for file in sorted(directory.glob("*.body")):
        incorporate(file.read_bytes(), file)
    pending_before = len(facts) - len(accepted)
    user = mapping.rubric.load_json(payload["messages"][1]["content"])
    last = max((int(p.name.split(".")[0]) for p in directory.glob("[0-9]*")), default=0)
    for offset in range(10):
        pending = [fact for fact in facts if fact["id"] not in accepted]
        if not pending:
            break
        k = last + offset + 1
        requested = pending[:4] if offset < 3 else pending[:1]
        payload_user = {"facts": requested}
        if offset < 3 and last < 10:
            payload_user["dialogue"] = user["dialogue"]
        request = {**payload, "messages": [payload["messages"][0], {
            "role": "user",
            "content": mapping.rubric.json_bytes(payload_user).decode()
            + '\nReturn three entries per ID, for example ["A", [], []] or ["T", ["on Monday"], []].'
            + ' Put [] in slot 2 without T and in slot 3 without N. Use exactly three entries.'
            + ' Every anchor must appear exactly in that fact statement, including any punctuation.'
            + ' Copy the original phrase even when another phrasing sounds more natural.',
        }]}
        if k == 1:
            request = payload
        freeze(directory / f"{k:03d}.request.json", request)
        try:
            with urlopen(Request(URL, data=mapping.rubric.json_bytes(request),
                                 headers={"Content-Type": "application/json"}), timeout=180) as response:
                raw = response.read()
        except (HTTPError, URLError, TimeoutError) as error:
            freeze(directory / f"{k:03d}.status.json", {"error_type": type(error).__name__,
                                                         "http_status": getattr(error, "code", None)})
            time.sleep(2 ** offset)
            continue
        file = directory / f"{k:03d}.body"
        mapping.audit.save_new(file, raw)
        usage = mapping.rubric.load_json(raw).get("usage")
        incorporate(raw, file)
        freeze(directory / f"{k:03d}.status.json", {
            "method": "repair", "accepted_so_far": len(accepted), "usage": usage,
        })
    if len(accepted) != len(facts):
        return None
    freeze(selection, {
        "method": "factwise_recovery", "pending_after_existing_responses": pending_before, "source": sources,
    })
    return {fact["id"]: accepted[fact["id"]] for fact in facts}


def main():
    os.umask(0o077)
    work = OUT / "qwen_types"
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (work / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(work)


def execute(work):
    _, samples, facts, seal = validated_facts()
    prompt = (HERE / "types_prompt.txt").read_text(encoding="utf-8")
    requests = {
        n: {**SETTINGS, "messages": [{"role": "system", "content": prompt}, {
            "role": "user", "content": mapping.rubric.json_bytes(
                {"dialogue": sample["dialogue"], "facts": facts[n]}).decode(),
        }]} for n, sample in zip(ORDINALS, samples, strict=True)
    }
    freeze(work / "requests.json", requests)
    freeze(work / "inputs.json", {
        "plan": plan_seal(), "facts_sha256": seal["facts_sha256"], "sample_sha256": seal["sample_sha256"],
        "requests_sha256": digest(work / "requests.json"),
    })
    collected = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = {pool.submit(judge, work, n, requests[n], facts[n]): n for n in ORDINALS}
        for result in as_completed(futures):
            collected[futures[result]] = result.result()
            if len(collected) % 25 == 0:
                print(f"Qwen 검증 완료 {sum(v is not None for v in collected.values())}/{len(collected)}", flush=True)
    pending = [n for n in ORDINALS if collected[n] is None]
    require(not pending, f"Qwen incomplete: {pending}")
    freeze(work / "labels.json", {n: collected[n] for n in ORDINALS})
    records = [read(p) for p in sorted((work / "responses").glob("*/*.status.json"))]
    usage = [r["usage"] for r in records if r.get("usage")]
    freeze(work / "usage.json", {
        "attempts": len(records), "validated": len(collected),
        "dialogs_with_factwise_recovery": sum(
            read(p)["method"] == "factwise_recovery" for p in (work / "responses").glob("*/selection.json")
        ),
        **{token: sum(row.get(token, 0) for row in usage) for token in ("prompt_tokens", "completion_tokens")},
    })
    freeze(OUT / "type_seal.json", {**read(work / "inputs.json"), "labels_sha256": digest(work / "labels.json"),
                                    "usage_sha256": digest(work / "usage.json")})


if __name__ == "__main__":
    main()
