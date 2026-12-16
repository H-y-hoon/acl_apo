"""Run the three single-edit conditions for 2-B-2."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import logging
import os
from pathlib import Path
import random
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from stage1_echo import run as echo
from stage21_importance import run as prior
from stage2a_full_labels import run as audit
from stage2a_full_qwen import decompose
from stage2b1_judge import run as judge
from stage2b1_mapping import run as mapping

ROOT = echo.fixed3.ROOT
OUT = ROOT / "logs/stage2b2_edit"
TRAIN = OUT / "train"
OPTIMIZER = OUT / "optimizer"
QWEN = ROOT / "logs/stage2a_full_qwen"
SEED = 35
SIZE = 32
ARMS = echo.CONDITIONS
OPTIMIZER_SETTINGS = {**prior.SONNET_SETTINGS, "max_tokens": 512}

load = audit.read_json
freeze = audit.freeze_json
require = echo.fixed3.require


def sample_train(examples):
    rng = random.Random(SEED)
    normalize = echo.fixed3.normalize_whitespace
    validation = echo.fixed3.samsum_rows("validation.csv", ["id", "dialogue"])
    exclusions = {normalize(row["dialogue"]) for row in validation}
    exclusions.update(normalize(example["dialogue"]) for example in examples)
    train = echo.fixed3.samsum_rows("train.csv", ["id", "dialogue"])
    require(len(train) == len({row["id"] for row in train}), "Duplicate train IDs")
    texts = [normalize(row["dialogue"]) for row in train]
    counts = Counter(texts)
    pool = [row for row, text in zip(train, texts, strict=True)
            if text and text not in exclusions and counts[text] == 1]
    samples = [{"number": number, **row} for number, row in enumerate(rng.sample(pool, SIZE), 1)]
    order = [f"{sample['number']:03d}" for sample in samples]
    rng.shuffle(order)
    freeze(TRAIN / "sample.json", {"samples": samples})
    freeze(TRAIN / "sampling.json", {"seed": SEED, "eligible_count": len(pool), "common_order": order})
    return samples, order


def llama_messages(dialogue, examples, instruction=""):
    shots = [{"x": example["dialogue"], "y": example["human_summary"]} for example in examples]
    messages = echo.messages_for(dialogue, shots)["B"]
    if instruction:
        task, constraint = messages[0]["content"].rsplit("\n\n", 1)
        require(constraint == echo.OUTPUT_CONSTRAINT, "Unexpected baseline prompt ending")
        messages[0]["content"] = f"{task}\n\n{instruction}\n\n{constraint}"
    return messages


def llama_generate(directory, prompts):
    from openai import OpenAI

    directory.mkdir(mode=0o700, exist_ok=True)
    completed, pending = {}, {}
    for number, (key, messages) in enumerate(prompts.items(), 1):
        path = directory / f"{number:04d}.json"
        if path.exists():
            row = load(path)
            require((row["condition"], row["id"]) == key, "Unexpected stored generation key")
            echo.fixed3.validate_generation(row, echo.request_digest(messages))
            completed[key] = row
        else:
            pending[key] = path
    if pending:
        print(f"Llama {directory.name} 신규 생성 {len(pending)}건", flush=True)
        with OpenAI(base_url=echo.LLAMA_URL, api_key="EMPTY", max_retries=0, timeout=600) as client:
            with ThreadPoolExecutor(max_workers=32) as pool:
                futures = {pool.submit(echo.generate_record, client, key, prompts[key]): key for key in pending}
                errors = 0
                for future in as_completed(futures):
                    key = futures[future]
                    try:
                        row = future.result()
                    except Exception as error:
                        error_path = pending[key].with_suffix(".errors.jsonl")
                        with error_path.open("a", encoding="utf-8") as stream:
                            stream.write(echo.fixed3.json_text({
                                "error_type": type(error).__name__,
                                "status_code": getattr(error, "status_code", None),
                            }) + "\n")
                        errors += 1
                        continue
                    freeze(pending[key], row)
                    completed[key] = row
                    if len(completed) % 100 == 0:
                        print(f"Llama {directory.name} {len(completed)}/{len(prompts)}건", flush=True)
                require(errors == 0, f"Llama failed on {errors} jobs. Successful results can be resumed.")
    return {key: completed[key] for key in prompts}


def decompose_train(samples):
    directory = TRAIN / "decomposition"
    directory.mkdir(mode=0o700, exist_ok=True)
    prompt_path = decompose.event.PROMPT
    require(prior.file_hash(prompt_path) == decompose.event.APPROVED_PROMPT_SHA256,
            "Unexpected decomposition prompt")
    prompt = prompt_path.read_text(encoding="utf-8")

    def one(sample):
        number = f"{sample['number']:03d}"
        body = directory / f"{number}.body"
        status = directory / f"{number}.json"
        if not body.exists():
            raw, _, error, elapsed = decompose.pilot.decompose_once(prompt, sample)
            audit.save_new(body, raw)
            freeze(status, {"error": error, "elapsed_seconds": round(elapsed, 3),
                            "raw_sha256": prior.file_hash(body)})
        notes = load(status)
        require(prior.file_hash(body) == notes["raw_sha256"] and notes["error"] is None,
                f"Qwen decomposition request failed or changed for {number}")
        return decompose.parse_response(prior.load_json(body.read_bytes()), sample)

    with ThreadPoolExecutor(max_workers=decompose.WORKERS) as pool:
        results = list(pool.map(one, samples))
    keys = [f"{sample['number']:03d}" for sample in samples]
    facts = dict(zip(keys, (row[0] for row in results), strict=True))
    freeze(TRAIN / "facts.json", facts)
    freeze(TRAIN / "decomposition_audit.json", dict(zip(keys, (row[1] for row in results), strict=True)))
    return facts


def first_recommendations(predictions, facts):
    recommendations = {arm: {} for arm in ARMS}
    for ordinal, prediction in predictions.items():
        statements = {fact["id"]: fact["statement"] for fact in facts[ordinal]}
        for pair in prediction["pairs"]:
            included, absent = pair["in"], pair["out"]
            if prediction["A"][absent] >= 2:
                recommendations["A"].setdefault(ordinal, {"action": "add", "include": statements[absent]})
            swap = {"action": "replace", "include": statements[absent], "remove": statements[included]}
            if prediction["B"][absent] > prediction["B"][included]:
                recommendations["B"].setdefault(ordinal, swap)
            if pair["forward"] == pair["reverse"] == "swap":
                recommendations["C"].setdefault(ordinal, swap)
    return recommendations


def optimizer_requests(examples, samples, summaries, facts, predictions, order):
    recommendations = first_recommendations(predictions, facts)
    available = {arm: len(rows) for arm, rows in recommendations.items()}
    target = min((count for count in available.values() if count), default=0)
    selected = {arm: [n for n in order if n in recommendations[arm]][:target] for arm in ARMS}
    freeze(TRAIN / "recommendation_selection.json", {
        "available": available, "matched_nonempty_count": target, "selected": selected,
        "first_recommendations": recommendations,
    })
    print(f"권고 대화 수 {available}, 비어 있지 않은 조건별 채택 수 {target}", flush=True)
    system = (HERE / "optimizer_prompt.txt").read_text(encoding="utf-8")
    requests = {}
    for arm in ARMS:
        if not selected[arm]:
            continue
        records = []
        for sample in samples:
            n = f"{sample['number']:03d}"
            row = {"dialogue": sample["dialogue"], "generated_summary": summaries[n]}
            if n in selected[arm]:
                row["recommendation"] = recommendations[arm][n]
            records.append(row)
        content = {
            "starting_task_instruction": echo.fixed3.config.INITIAL_PROMPT,
            "demonstrations": examples,
            "output_format_instruction": echo.OUTPUT_CONSTRAINT,
            "practice_records": records,
        }
        requests[arm] = {
            **OPTIMIZER_SETTINGS, "system": system,
            "messages": [{"role": "user", "content": prior.json_bytes(content).decode()}],
        }
    freeze(OPTIMIZER / "requests.json", requests)


def prepare():
    TRAIN.mkdir(mode=0o700, exist_ok=True)
    OPTIMIZER.mkdir(mode=0o700, exist_ok=True)
    examples = prior.read_fixed_examples()
    samples, order = sample_train(examples)
    prompts = {("B", row["id"]): llama_messages(row["dialogue"], examples) for row in samples}
    records = llama_generate(TRAIN / "llama", prompts)
    rows = list(records.values())
    summaries = {f"{sample['number']:03d}": row["summary"]
                 for sample, row in zip(samples, rows, strict=True)}
    require(all(text.strip() for text in summaries.values()), "Missing train summary")
    freeze(TRAIN / "summaries.json", summaries)
    facts = decompose_train(samples)
    mapping_out = TRAIN / "mapping"
    mapping_out.mkdir(mode=0o700, exist_ok=True)
    mapping.run_mapping(mapping_out, facts, summaries, {
        "condition": "B",
        "sample_sha256": prior.file_hash(TRAIN / "sample.json"),
        "facts_sha256": prior.file_hash(TRAIN / "facts.json"),
        "summaries_sha256": prior.file_hash(TRAIN / "summaries.json"),
    })
    predictions = judge.run_judges(
        TRAIN / "sample.json", TRAIN / "facts.json", TRAIN / "summaries.json",
        mapping_out / "labels.json", TRAIN / "judge", expected_count=SIZE,
    )
    optimizer_requests(examples, samples, summaries, facts, predictions, order)


def optimizer_response(body):
    response = prior.load_json(body.read_bytes())
    usage = audit.response_usage(response)
    require(not audit.has_cache(usage), "Optimizer returned cached token usage")
    require(response["model"] == OPTIMIZER_SETTINGS["model"] and response["stop_reason"] == "end_turn",
            "Unexpected optimizer model or termination")
    content, = response["content"]
    require(content["type"] == "text", "Optimizer returned non-text content")
    content, _, _ = decompose.pilot.normalize_review_content(content["text"])
    result = prior.load_json(content)
    require(set(result) == {"analysis", "instruction"} and all(isinstance(text, str) and text.strip()
                                                               for text in result.values()),
            "Optimizer did not return the requested analysis and instruction")
    instruction = result["instruction"]
    require(instruction == instruction.strip() and len(instruction.splitlines()) == 1
            and instruction.endswith((".", "!", "?")) and "`" not in instruction,
            "Optimizer instruction format is invalid")
    return instruction


def optimize():
    from anthropic import APIStatusError, Anthropic

    requests = load(OPTIMIZER / "requests.json")
    require(set(requests) <= set(ARMS), "Unexpected optimizer conditions")
    paths = {arm: OPTIMIZER / arm for arm in requests}
    pending = [arm for arm, directory in paths.items() if not directory.exists()]

    def usage_report():
        rows, tokens = {}, Counter()
        for arm, directory in paths.items():
            if not directory.exists():
                continue
            status_path = directory / "status.json"
            row = {"attempts": 1, **(load(status_path) if status_path.exists() else {})}
            body = directory / "response.body"
            if body.exists():
                row["tokens"] = audit.response_usage(prior.load_json(body.read_bytes()))
                row["estimated_noncache_usd"] = audit.estimated_usd(row["tokens"])
                tokens.update(row["tokens"])
            rows[arm] = row
        echo.fixed3.save_json("optimizer/usage.json", {
            "calls": len(rows), "tokens": dict(tokens), "conditions": rows,
            "estimated_noncache_usd": audit.estimated_usd(tokens) if tokens else 0,
        })

    if pending:
        key = os.environ.get("ANTHROPIC_API_KEY")
        workspace = os.environ.get("ANTHROPIC_WORKSPACE_ID")
        require(key and workspace, "Missing inherited Anthropic API key or workspace ID")
        with Anthropic(api_key=key, max_retries=0, timeout=180,
                       default_headers={"anthropic-workspace-id": workspace}) as client:
            for arm in pending:
                directory = paths[arm]
                directory.mkdir(mode=0o700)
                request = requests[arm].copy()
                temperature = request.pop("temperature")
                freeze(directory / "started.json", {"started_at_utc": prior.utc_now()})
                try:
                    raw = client.messages.with_raw_response.create(
                        **request, extra_body={"temperature": temperature},
                    )
                except APIStatusError as error:
                    status = {"http_status": error.status_code, "request_id": error.request_id,
                              "error_type": type(error).__name__}
                except Exception as error:
                    status = {"error_type": type(error).__name__}
                else:
                    audit.save_new(directory / "response.body", raw.http_response.content)
                    status = {"http_status": raw.http_response.status_code,
                              "request_id": raw.http_response.headers.get("request-id")}
                freeze(directory / "status.json", status)
                usage_report()
    usage_report()
    instructions = {}
    for arm in ARMS:
        if arm not in paths:
            instructions[arm] = ""
            continue
        body = paths[arm] / "response.body"
        require(body.exists(), f"Optimizer request for {arm} failed. Its single attempt is recorded.")
        instructions[arm] = optimizer_response(body)
    freeze(OUT / "instructions.json", instructions)


def generate():
    examples = prior.read_fixed_examples()
    edits = load(OUT / "instructions.json")
    require(list(edits) == list(ARMS), "Missing finalized instruction conditions")
    sample = QWEN / "sample.json"
    sample_hash = prior.file_hash(sample)
    require(sample_hash == load(QWEN / "qwen_seal.json")["sample_sha256"], "Validation dialogue sample seal differs")
    samples = load(sample)["samples"]
    ids = [row["id"] for row in samples]
    require(len(ids) == len(set(ids)) == 300
            and [row["number"] for row in samples] == list(range(1, 301))
            and all(row["dialogue"].strip() for row in samples), "Unexpected validation dialogue sample")
    echo.fixed3.save_json("validation_ids.json", ids, keep_existing=True)
    echo.fixed3.save_json("llama_settings.json", {
        "url": echo.LLAMA_URL, **echo.LLAMA_SETTINGS, "conditions": list(ARMS),
    }, keep_existing=True)
    freeze(OUT / "evaluation_inputs.json", {
        "validation_sample_sha256": sample_hash,
        "instructions_sha256": prior.file_hash(OUT / "instructions.json"),
        "llama_settings_sha256": prior.file_hash(OUT / "llama_settings.json"),
    })
    prompts = {(arm, row["id"]): llama_messages(row["dialogue"], examples, edits[arm])
               for arm in ARMS for row in samples}
    records = llama_generate(OUT / "llama", prompts)
    rows = list(records.values())
    data = echo.fixed3.save_jsonl("generations.jsonl", rows, keep_existing=True)
    status = {}
    for arm in ARMS:
        group = [row for row in rows if row["condition"] == arm]
        status[arm] = {
            "n": len(group),
            "empty_output": sum(not row["summary"] for row in group),
            "missing_summary_tag": sum(echo.fixed3.SUMMARY_TAG.search(row["raw_output"] or "") is None for row in group),
            "max_tokens_finish": sum(row["finish_reason"] == "length" for row in group),
            "input_tokens": sum(row["input_tokens"] for row in group),
            "output_tokens": sum(row["output_tokens"] for row in group),
        }
    freeze(OUT / "generation_validity.json", status)
    freeze(OUT / "generation_frozen.json", {"n": len(rows), "sha256": echo.fixed3.sha256(data)})


def usage():
    def totals(rows, fields):
        return {field: sum(row[field] for row in rows) for field in fields}

    train = [load(path) for path in sorted((TRAIN / "llama").glob("[0-9][0-9][0-9][0-9].json"))]
    decompositions = load(TRAIN / "decomposition_audit.json")
    validity = load(OUT / "generation_validity.json")
    sonnet = load(OPTIMIZER / "usage.json")
    mapped = load(TRAIN / "mapping/usage.json")
    freeze(OUT / "usage.json", {
        "llama_train": {"records": len(train), **totals(train, ("input_tokens", "output_tokens"))},
        "llama_validation": {"records": sum(row["n"] for row in validity.values()),
                             **totals(list(validity.values()), ("input_tokens", "output_tokens"))},
        "qwen_train_decomposition": {
            "records": len(decompositions), **totals([row["usage"] for row in decompositions.values()],
                                                    ("prompt_tokens", "completion_tokens", "total_tokens")),
        },
        "qwen_train_judges": load(TRAIN / "judge/usage.json"),
        "sonnet_train_mapping": mapped,
        "sonnet_optimization": sonnet,
        "external_api_calls": mapped["attempts"] + sonnet["calls"],
        "external_api_estimated_usd": mapped["estimated_noncache_usd"] + sonnet["estimated_noncache_usd"],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "optimize", "generate", "score"))
    args = parser.parse_args()
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    OUT.mkdir(mode=0o700, exist_ok=True)
    echo.OUT = echo.fixed3.OUT = OUT
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "score":
            echo.score()
            usage()
        else:
            {"prepare": prepare, "optimize": optimize, "generate": generate}[args.phase]()
        print(f"2-B-2 {args.phase} 완료", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (echo.fixed3.StageError, prior.StageError) as error:
        sys.exit(str(error))
    except Exception as error:
        sys.exit(f"2-B-2 failed with {type(error).__name__}.")
