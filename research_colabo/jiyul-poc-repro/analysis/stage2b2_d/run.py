"""Run the 2-B-2 control using practice summaries without edit feedback."""

import argparse
import fcntl
import logging
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from stage2b2_edit import run as edit

echo, prior = edit.echo, edit.prior
fixed3 = echo.fixed3
load, freeze, require = edit.load, edit.freeze, edit.require
SOURCE = edit.OUT
OUT = edit.ROOT / "logs/stage2b2_d"
OPTIMIZER = OUT / "optimizer"


def prepare():
    inputs = {"requests": SOURCE / "optimizer/requests.json",
              "train_sample": SOURCE / "train/sample.json",
              "train_summaries": SOURCE / "train/summaries.json"}
    requests = load(inputs["requests"])
    samples = load(inputs["train_sample"])["samples"]
    summaries = load(inputs["train_summaries"])
    examples = prior.read_fixed_examples()
    require(len(samples) == len({row["id"] for row in samples}) == len(summaries) == 32
            and [row["number"] for row in samples] == list(range(1, 33)), "Unexpected training sample")
    train_dialogues = {row["id"]: row["dialogue"] for row in fixed3.samsum_rows("train.csv", ["id", "dialogue"])}
    records = []
    for row in samples:
        number = row["number"]
        summary = summaries[f"{number:03d}"]
        generation = load(SOURCE / "train/llama" / f"{number:04d}.json")
        require(row["dialogue"] == train_dialogues[row["id"]] and summary.strip()
                and (generation["condition"], generation["id"], generation["summary"]) == ("B", row["id"], summary),
                "Training dialogue or generated summary differs")
        fixed3.validate_generation(generation, echo.request_digest(edit.llama_messages(row["dialogue"], examples)))
        records.append({"dialogue": row["dialogue"], "generated_summary": summary})
    expected = {"starting_task_instruction": fixed3.config.INITIAL_PROMPT,
                "demonstrations": examples, "output_format_instruction": echo.OUTPUT_CONSTRAINT,
                "practice_records": records}
    removed = {}
    for arm in ("A", "C"):
        request = requests[arm]
        require(set(request) == set(edit.OPTIMIZER_SETTINGS) | {"system", "messages"}
                and all(request[key] == value for key, value in edit.OPTIMIZER_SETTINGS.items()),
                "Existing optimizer settings differ")
        message, = request["messages"]
        require(set(message) == {"role", "content"} and message["role"] == "user", "Invalid optimizer message")
        content = prior.load_json(message["content"])
        rows = content["practice_records"]
        removed[arm] = sum("recommendation" in row for row in rows)
        for row in rows:
            row.pop("recommendation", None)
        require(prior.json_bytes(content) == prior.json_bytes(expected), "Optimizer inputs differ after removal")
    require(removed == {"A": 3, "C": 3}, "Unexpected source feedback counts")

    sample = load(edit.QWEN / "sample.json")["samples"]
    ids = load(SOURCE / "validation_ids.json")
    validation = {row["id"]: row["dialogue"] for row in fixed3.samsum_rows("validation.csv", ["id", "dialogue"])}
    require(len(ids) == len(set(ids)) == 300 and [row["id"] for row in sample] == ids
            and all(row["dialogue"] == validation[row["id"]] for row in sample),
            "Validation order or dialogues differ")
    previous_llama = load(SOURCE / "llama_settings.json")
    require({key: value for key, value in previous_llama.items() if key != "conditions"}
            == {"url": echo.LLAMA_URL, **echo.LLAMA_SETTINGS}, "Validation Llama settings differ")

    OPTIMIZER.mkdir(mode=0o700, exist_ok=True)
    system = (HERE / "optimizer_prompt.txt").read_text(encoding="utf-8")
    freeze(OPTIMIZER / "requests.json", {"D": {**edit.OPTIMIZER_SETTINGS, "system": system,
           "messages": [{"role": "user", "content": prior.json_bytes(expected).decode()}]}})
    freeze(OUT / "input_audit.json", {
        "source_sha256": {key: prior.file_hash(path) for key, path in inputs.items()},
        "recommendations_removed": removed,
        "train_records_verified": len(records), "demonstrations_verified": len(examples),
        "validation_dialogues_verified": len(ids),
        "optimizer_user_sha256": fixed3.sha256(prior.json_bytes(expected)),
        "optimizer_system_sha256": fixed3.sha256(system.encode()),
    })


def score():
    from rouge_score.rouge_scorer import RougeScorer

    data = (OUT / "generations.jsonl").read_bytes()
    require(load(OUT / "generation_frozen.json") == {"n": 300, "sha256": fixed3.sha256(data)},
            "The frozen generation artifact changed")
    rows = [prior.load_json(line) for line in data.splitlines()]
    ids = load(OUT / "validation_ids.json")
    require(len(ids) == len(set(ids)) == 300 and [(row["condition"], row["id"]) for row in rows]
            == [("D", identifier) for identifier in ids], "Unexpected frozen generation keys")
    wanted = set(ids)
    refs = {row["id"]: (row["dialogue"], row["summary"])
            for row in fixed3.samsum_rows("validation.csv", ["id", "dialogue", "summary"]) if row["id"] in wanted}
    require(set(refs) == wanted and all(x.strip() and y.strip() for x, y in refs.values()),
            "A validation reference or dialogue is missing")
    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    fixed3.save_jsonl("scores.jsonl", (fixed3.metric_row(scorer, row, *refs[row["id"]]) for row in rows),
                      keep_existing=True)

    llama = load(OUT / "generation_validity.json")["D"]
    sonnet = load(OPTIMIZER / "usage.json")
    freeze(OUT / "usage.json", {
        "llama_train": {"records": 0, "input_tokens": 0, "output_tokens": 0},
        "llama_validation": {"records": llama["n"], "input_tokens": llama["input_tokens"],
                             "output_tokens": llama["output_tokens"]},
        "qwen_train_decomposition": {"records": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "qwen_train_judges": {"started_at_utc": None, "completed_at_utc": None, "wall_seconds": 0,
                              "concurrency": 0, "model_settings": {}, "by_condition": {},
                              "external_api_cost_usd": 0, "gpu_cost_usd": None},
        "sonnet_train_mapping": {"attempts": 0, "responses": 0, "validated": 0,
                                 "tokens": dict.fromkeys(sonnet["tokens"], 0),
                                 "estimated_noncache_usd": 0, "cache_samples": []},
        "sonnet_optimization": sonnet,
        "external_api_calls": sonnet["calls"],
        "external_api_estimated_usd": sonnet["estimated_noncache_usd"],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "optimize", "generate", "score"))
    args = parser.parse_args()
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    OUT.mkdir(mode=0o700, exist_ok=True)
    edit.OUT = echo.OUT = fixed3.OUT = OUT
    edit.OPTIMIZER = OPTIMIZER
    edit.ARMS = ("D",)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        {"prepare": prepare, "optimize": edit.optimize, "generate": edit.generate, "score": score}[args.phase]()
    print(f"2-B-2 D {args.phase} 완료", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (fixed3.StageError, prior.StageError) as error:
        sys.exit(str(error))
    except Exception as error:
        sys.exit(f"2-B-2 D failed with {type(error).__name__}.")
