"""Recheck proposed time/name anchors with the fixed content-only definitions."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import os
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .inputs import HERE, OUT, ORDINALS, digest, freeze, mapping, read, require, validated_facts
from .type_facts import CODES, SETTINGS, URL, parsed_response


def parse(raw, records):
    by_id = {r["id"]: set(r["candidates"]) for r in records}
    result = parsed_response(raw)
    require(isinstance(result, dict) and set(result) <= set(by_id), "Unexpected fact IDs")
    for name, kept in result.items():
        require(isinstance(kept, list) and all(isinstance(key, str) for key in kept)
                and set(kept) <= by_id[name] and len(set(kept)) == len(kept), "Unexpected retained candidates")
    return result


def judge(directory, request, records):
    directory.mkdir(mode=0o700, exist_ok=True)
    if (directory / "kept.json").exists():
        chosen = read(directory / "kept.json")
        require(chosen["kept"] == parse((directory / chosen["body"]).read_bytes(), records),
                "Anchor review response differs")
        return chosen["kept"]
    retry_note = ""
    last = max((int(p.name.split(".")[0]) for p in directory.glob("[0-9]*")), default=0)
    for k in range(last + 1, last + 6):
        source = request if not retry_note else {
            **request, "messages": [request["messages"][0], {
                "role": "user", "content": request["messages"][1]["content"] + retry_note,
            }],
        }
        freeze(directory / f"{k:03d}.request.json", source)
        try:
            with urlopen(Request(URL, data=mapping.rubric.json_bytes(source),
                                 headers={"Content-Type": "application/json"}), timeout=180) as response:
                raw = response.read()
        except (HTTPError, URLError, TimeoutError) as error:
            freeze(directory / f"{k:03d}.status.json", {"error": type(error).__name__,
                                                        "http_status": getattr(error, "code", None)})
            time.sleep(2 ** (k - last - 1))
            continue
        file = directory / f"{k:03d}.body"
        mapping.audit.save_new(file, raw)
        usage = mapping.rubric.load_json(raw).get("usage")
        try:
            kept = parse(raw, records)
        except (ValueError, KeyError, TypeError, AttributeError, mapping.rubric.StageError) as error:
            issue = str(error) if isinstance(error, mapping.rubric.StageError) else type(error).__name__
            freeze(directory / f"{k:03d}.status.json", {"validated": False, "error": issue, "usage": usage})
            retry_note += f"\nRetry {k}: Validation failed ({issue}). Return only JSON using the given IDs and keys."
            continue
        freeze(directory / f"{k:03d}.status.json", {"validated": True, "usage": usage})
        freeze(directory / "kept.json", {"kept": kept, "body": file.name})
        return kept
    return None


def execute(work):
    _, samples, facts, source = validated_facts()
    base = OUT / "qwen_types/labels.json"
    require(digest(base) == read(OUT / "type_seal.json")["labels_sha256"], "Initial type seal differs")
    labels = read(base)
    prompt_file = HERE / "anchor_review_prompt.txt"
    prompt = prompt_file.read_text(encoding="utf-8")
    requests, records = {}, {}
    for n, sample in zip(ORDINALS, samples, strict=True):
        proposed = []
        for fact in facts[n]:
            row = labels[n][fact["id"]]
            candidates = {f"{code}{i}": item for code, field in [("T", "times"), ("N", "names")]
                          for i, item in enumerate(dict.fromkeys(row[field]), start=1)}
            if candidates:
                proposed.append({**fact, "candidates": candidates})
        if proposed:
            records[n] = proposed
            speakers = sorted(set(re.findall(r"^([^:\r\n]{1,40}):", sample["dialogue"], re.M)))
            requests[n] = {**SETTINGS, "messages": [{"role": "system", "content": prompt}, {
                "role": "user", "content": mapping.rubric.json_bytes(
                    {"dialogue_speaker_names": speakers, "facts": proposed}).decode(),
            }]}
    freeze(work / "requests.json", requests)
    provenance = {
        "facts_sha256": source["facts_sha256"], "sample_sha256": source["sample_sha256"],
        "initial_labels_sha256": digest(base), "review_prompt_sha256": digest(prompt_file),
        "requests_sha256": digest(work / "requests.json"),
    }
    freeze(work / "inputs.json", provenance)
    kept = {}
    response_dir = work / "responses"
    response_dir.mkdir(mode=0o700, exist_ok=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = {pool.submit(judge, response_dir / n, requests[n], records[n]): n for n in records}
        for result in as_completed(futures):
            n = futures[result]
            kept[n] = result.result()
            if len(kept) % 25 == 0:
                print(f"표현 검토 {sum(v is not None for v in kept.values())}/{len(kept)}", flush=True)
    pending = [n for n in records if kept[n] is None]
    require(not pending, f"Anchor review incomplete: {pending}")
    before = {field: sum(bool(v[field]) for g in labels.values() for v in g.values()) for field in ("times", "names")}
    for n, proposed in records.items():
        for fact in proposed:
            name = fact["id"]
            row = labels[n][name]
            selected = kept[n].get(name, [])
            for code, field in [("T", "times"), ("N", "names")]:
                row[field] = [value for key, value in fact["candidates"].items()
                              if key.startswith(code) and key in selected]
            retained = (set(row["codes"]) - {"T", "N"}) | {key[0] for key in selected}
            row["codes"] = "".join(code for code in CODES if code in retained)
    freeze(work / "labels.json", labels)
    status = [read(p) for p in sorted(response_dir.glob("*/*.status.json"))]
    usage = [r["usage"] for r in status if r.get("usage")]
    freeze(work / "usage.json", {
        "attempts": len(status), "validated": len(kept), "initial_facts_by_type": before,
        "reviewed_facts_by_type": {field: sum(bool(v[field]) for g in labels.values() for v in g.values())
                                  for field in before},
        **{token: sum(row.get(token, 0) for row in usage) for token in ("prompt_tokens", "completion_tokens")},
    })
    freeze(OUT / "anchor_review_seal.json", {**provenance, "labels_sha256": digest(work / "labels.json"),
                                            "usage_sha256": digest(work / "usage.json")})


def main():
    os.umask(0o077)
    work = OUT / "qwen_anchor_review"
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (work / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(work)


if __name__ == "__main__":
    main()
