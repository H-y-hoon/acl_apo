"""Measure echo under the original, constrained, and chat-turn few-shot formats."""

import argparse
import fcntl
import importlib.util
import json
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location(
    "stage1_fixed3_run", Path(__file__).resolve().parents[1] / "stage1_fixed3/run.py",
)
fixed3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixed3)
PRIOR_OUT = fixed3.OUT
OUT = fixed3.ROOT / "logs/stage1_echo"
# Bind the shared artifact helpers to this run's directory.
fixed3.OUT = OUT

CONDITIONS = ("A", "B", "C")
OUTPUT_CONSTRAINT = (
    "Output only the summary enclosed in <summary> and </summary> tags. "
    "Do not repeat the dialogue or include anything outside those tags."
)
LLAMA_URL = "http://localhost:8002/v1"
LLAMA_SETTINGS = {"model": "llama-3.1-8b-instruct", "temperature": 0, "max_tokens": 1024, "seed": 35}


def user_message(text):
    return {"role": "user", "content": text}


def messages_for(dialogue, examples):
    plain = fixed3.task_message("E8", dialogue, {}, examples)
    chat = []
    for example in examples:
        chat.append(user_message(fixed3.task_message("E0", example["x"], {}, [])))
        chat.append({"role": "assistant", "content": f'<summary>{example["y"]}</summary>'})
    chat.append(user_message(fixed3.task_message("E0", dialogue, {}, [])))
    return {"A": [user_message(plain)], "B": [user_message(f"{plain}\n\n{OUTPUT_CONSTRAINT}")], "C": chat}


def request_digest(messages):
    # Retain the source digest format for a single user message.
    prompt = messages[0]["content"] if len(messages) == 1 else messages
    return fixed3.sha256(fixed3.json_text([LLAMA_URL, LLAMA_SETTINGS, prompt]).encode())


def keys_for(ids):
    return [(condition, val_id) for condition in CONDITIONS for val_id in ids]


def prepare():
    source, ids, _ = fixed3.load_source_artifacts()
    fixed3.require(source["pool_size"] == 10545 and source["seed"] == 35 and len(source["examples"]) == 3,
                   "The fixed example archive differs from H35.")
    fixed3.require(len(ids) == len(set(ids)) == 300, "Expected 300 unique evaluation IDs.")
    fixed3.require(json.loads((PRIOR_OUT / "validation_ids.json").read_bytes()) == ids,
                   "The prior experiment used a different evaluation order.")
    expected_settings = {"url": LLAMA_URL, **LLAMA_SETTINGS, "conditions": list(fixed3.CONDITIONS)}
    fixed3.require(json.loads((PRIOR_OUT / "llama_settings.json").read_bytes()) == expected_settings,
                   "The prior Llama settings differ.")
    dialogues = {row["id"]: row["dialogue"]
                 for row in fixed3.samsum_rows("validation.csv", ["id", "dialogue"])}
    fixed3.require(set(ids).issubset(dialogues) and all(dialogues[i].strip() for i in ids),
                   "A validation dialogue is missing.")
    by_dialogue = {i: messages_for(dialogues[i], source["examples"]) for i in ids}
    prompts = {(c, i): by_dialogue[i][c] for c, i in keys_for(ids)}
    prior = (PRIOR_OUT / "generations.jsonl").read_bytes()
    frozen = json.loads((PRIOR_OUT / "generation_frozen.json").read_bytes())
    fixed3.require(frozen == {"n": 3300, "sha256": fixed3.sha256(prior)},
                   "The prior generation artifact fails its freeze check.")
    prior_rows = [json.loads(line) for line in prior.splitlines()]
    fixed3.require(len(prior_rows) == frozen["n"], "The prior generation count differs.")
    e8 = [row for row in prior_rows if row["condition"] == "E8"]
    fixed3.require([row["id"] for row in e8] == ids, "The prior E8 result does not have the same ordered ID set.")
    reused = {}
    for row in e8:
        key = ("A", row["id"])
        fixed3.validate_generation(row, request_digest(prompts[key]))
        reused[key] = row | {"condition": "A"}
    fixed3.save_json("validation_ids.json", ids, keep_existing=True)
    fixed3.save_json("source_e8.json", {"prior_sha256": frozen["sha256"], "verified_e8": len(reused),
                                      "source_condition": "E8", "condition": "A"}, keep_existing=True)
    fixed3.save_json("llama_settings.json", {"url": LLAMA_URL, **LLAMA_SETTINGS, "conditions": list(CONDITIONS)},
                     keep_existing=True)
    return prompts, reused


def generate_record(client, key, messages):
    result = client.chat.completions.create(**LLAMA_SETTINGS, messages=messages)
    fixed3.require(result.model == LLAMA_SETTINGS["model"] and len(result.choices) == 1 and result.usage is not None,
                   "Llama returned a different model, invalid choices, or missing usage.")
    choice = result.choices[0]
    text = choice.message.content
    fixed3.require(text is None or isinstance(text, str), "Llama content is not text.")
    digest = request_digest(messages)
    record = {
        "condition": key[0], "id": key[1], "prompt_sha256": digest,
        "raw_output": text, "summary": fixed3.extract_summary(text or ""),
        "input_tokens": result.usage.prompt_tokens, "output_tokens": result.usage.completion_tokens,
        "finish_reason": choice.finish_reason, "response_id": result.id,
    }
    fixed3.validate_generation(record, digest)
    return record


def persist_generations(prompts, completed):
    from openai import OpenAI

    client = OpenAI(base_url=LLAMA_URL, api_key="EMPTY", max_retries=0, timeout=600)
    with sqlite3.connect(OUT / "generations.sqlite3") as database:
        database.execute("CREATE TABLE IF NOT EXISTS generations (condition TEXT, id TEXT, payload TEXT, "
                         "PRIMARY KEY (condition, id))")
        for condition, val_id, payload in database.execute("SELECT condition, id, payload FROM generations"):
            key = (condition, val_id)
            fixed3.require(key in prompts and condition in {"B", "C"}, "Unexpected cached generation job.")
            row = json.loads(payload)
            fixed3.require((row["condition"], row["id"]) == key, "A cached generation has mismatched keys.")
            fixed3.validate_generation(row, request_digest(prompts[key]))
            completed[key] = row
        pending = [key for key in prompts if key not in completed]
        with ThreadPoolExecutor(max_workers=32) as executor:
            for start in range(0, len(pending), 32):
                batch = {executor.submit(generate_record, client, key, prompts[key]): key
                         for key in pending[start:start + 32]}
                errors = []
                for result in as_completed(batch):
                    key = batch[result]
                    try:
                        row = result.result()
                    except Exception as error:
                        errors.append({"condition": key[0], "id": key[1], "error_type": type(error).__name__,
                                       "status_code": getattr(error, "status_code", None),
                                       "detail": str(error) if isinstance(error, fixed3.StageError) else None})
                        continue
                    database.execute("INSERT INTO generations VALUES (?, ?, ?)", (*key, fixed3.json_text(row)))
                    database.commit()
                    completed[key] = row
                if errors:
                    with (OUT / "generation_errors.jsonl").open("a", encoding="utf-8") as file:
                        for error in errors:
                            file.write(fixed3.json_text(error) + "\n")
                    raise fixed3.StageError(f"Llama failed on {len(errors)} jobs. Completed generations are stored for resumption.")


def freeze(prompts, completed):
    fixed3.require(len(completed) == len(prompts) == 900 and set(completed) == set(prompts),
                   "Expected all 900 generation keys before freezing.")
    rows = [completed[key] for key in prompts]
    data = fixed3.save_jsonl("generations.jsonl", rows, keep_existing=True)
    status = {}
    for condition in CONDITIONS:
        group = [row for row in rows if row["condition"] == condition]
        status[condition] = {
            "n": len(group), "empty_output": sum(not row["summary"] for row in group),
            "missing_summary_tag": sum(fixed3.SUMMARY_TAG.search(row["raw_output"] or "") is None for row in group),
            "max_tokens_finish": sum(row["finish_reason"] == "length" for row in group),
            "input_tokens": sum(row["input_tokens"] for row in group),
            "output_tokens": sum(row["output_tokens"] for row in group),
        }
    fixed3.save_json("generation_validity.json", status, keep_existing=True)
    fixed3.save_json("usage.json", {"reused_records": status["A"]["n"], "new_local_records": 600,
                                   "new_local_input_tokens": status["B"]["input_tokens"] + status["C"]["input_tokens"],
                                   "new_local_output_tokens": status["B"]["output_tokens"] + status["C"]["output_tokens"],
                                   "external_api_calls": 0, "external_api_usd": 0}, keep_existing=True)
    fixed3.save_json("generation_frozen.json", {"n": len(rows), "sha256": fixed3.sha256(data)}, keep_existing=True)


def score():
    from rouge_score.rouge_scorer import RougeScorer

    frozen = fixed3.read_json("generation_frozen.json")
    data = (OUT / "generations.jsonl").read_bytes()
    fixed3.require(frozen == {"n": 900, "sha256": fixed3.sha256(data)}, "The frozen generation artifact changed.")
    rows = [json.loads(line) for line in data.splitlines()]
    ids = fixed3.read_json("validation_ids.json")
    fixed3.require(len(ids) == len(set(ids)) == 300 and [(row["condition"], row["id"]) for row in rows] == keys_for(ids),
                   "The frozen generation keys are invalid.")
    wanted = set(ids)
    refs = {row["id"]: (row["dialogue"], row["summary"])
            for row in fixed3.samsum_rows("validation.csv", ["id", "dialogue", "summary"]) if row["id"] in wanted}
    fixed3.require(set(refs) == wanted and all(x.strip() and y.strip() for x, y in refs.values()),
                   "A validation reference or dialogue is missing.")
    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    fixed3.save_jsonl("scores.jsonl", (fixed3.metric_row(scorer, row, *refs[row["id"]]) for row in rows),
                      keep_existing=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("check", "generate", "score"))
    args = parser.parse_args()
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "score":
            score()
            print("Scored all 900 frozen results.", flush=True)
        else:
            prompts, reused = prepare()
            if args.phase == "check":
                print("Verified 300 frozen E8 results and all 900 request layouts.", flush=True)
            else:
                persist_generations(prompts, reused)
                freeze(prompts, reused)
                print("Froze 300 reused E8 results and 600 new results.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except fixed3.StageError as error:
        sys.exit(str(error))
    except Exception as error:
        sys.exit(f"Stage 1 echo failed with {type(error).__name__}.")
