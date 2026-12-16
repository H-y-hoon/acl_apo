"""Generate paired validation summaries and score the frozen outputs."""

import argparse
import fcntl
import logging
import os
import sys

sys.dont_write_bytecode = True
from run import ARMS, OPTIMIZER, OUT, SOURCES, echo, edit, fixed3, freeze, load, prior, require


def generate():
    settings = {"url": echo.LLAMA_URL, **echo.LLAMA_SETTINGS}
    samples = load(edit.QWEN / "sample.json")["samples"]
    ids = [row["id"] for row in samples]
    for arm, directory in SOURCES.items():
        old_settings = load(directory / "llama_settings.json")
        old_conditions = old_settings.pop("conditions")
        require(arm in old_conditions and old_settings == settings, f"Original Llama settings differ for {arm}")
        require(load(directory / "validation_ids.json") == ids, f"Original validation order differs for {arm}")
    dialogues = {row["id"]: row["dialogue"] for row in fixed3.samsum_rows("validation.csv", ["id", "dialogue"])}
    require(len(ids) == len(set(ids)) == 300 and all(row["dialogue"] == dialogues[row["id"]] for row in samples),
            "Validation dialogue sample differs from SAMSum")
    edit.generate()


def frozen_rows():
    data = (OUT / "generations.jsonl").read_bytes()
    require(load(OUT / "generation_frozen.json") == {"n": 600, "sha256": fixed3.sha256(data)},
            "The frozen generation artifact changed")
    rows = [prior.load_json(line) for line in data.splitlines()]
    ids = load(OUT / "validation_ids.json")
    require(len(ids) == len(set(ids)) == 300 and [(row["condition"], row["id"]) for row in rows]
            == [(arm, identifier) for arm in ARMS for identifier in ids], "Unexpected frozen generation keys")
    return rows, ids


def score():
    from rouge_score.rouge_scorer import RougeScorer

    rows, ids = frozen_rows()
    wanted = set(ids)
    refs = {row["id"]: (row["dialogue"], row["summary"])
            for row in fixed3.samsum_rows("validation.csv", ["id", "dialogue", "summary"]) if row["id"] in wanted}
    require(set(refs) == wanted and all(x.strip() and y.strip() for x, y in refs.values()),
            "A validation reference or dialogue is missing")
    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    fixed3.save_jsonl("scores.jsonl", (fixed3.metric_row(scorer, row, *refs[row["id"]]) for row in rows),
                      keep_existing=True)
    freeze(OUT / "scoring_inputs.json", {
        "generations_sha256": prior.file_hash(OUT / "generations.jsonl"),
        "references_sha256": fixed3.sha256(prior.json_bytes([refs[identifier] for identifier in ids])),
        "metrics": ["rouge1", "rouge2", "rougeL"], "use_stemmer": True,
    })
    optimizer = load(OPTIMIZER / "usage.json")
    freeze(OUT / "usage.json", {
        "llama_train": {"records": 0, "input_tokens": 0, "output_tokens": 0},
        "llama_validation": {"records": len(rows),
                             "input_tokens": sum(row["input_tokens"] for row in rows),
                             "output_tokens": sum(row["output_tokens"] for row in rows)},
        "qwen_train_decomposition": {"records": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "qwen_train_judges": {"started_at_utc": None, "completed_at_utc": None, "wall_seconds": 0,
                              "concurrency": 0, "model_settings": {}, "by_condition": {},
                              "external_api_cost_usd": 0, "gpu_cost_usd": None},
        "sonnet_train_mapping": {"attempts": 0, "responses": 0, "validated": 0,
                                 "tokens": dict.fromkeys(("input_tokens", "output_tokens",
                                                          "cache_creation_input_tokens", "cache_read_input_tokens"), 0),
                                 "estimated_noncache_usd": 0, "cache_samples": []},
        "sonnet_optimization": {"calls": 0, "tokens": {}, "conditions": {}, "estimated_noncache_usd": 0},
        "qwen_optimization": optimizer,
        "external_api_calls": 0,
        "external_api_estimated_usd": 0,
        "local_gpu_cost_usd": None,
    })
    files = ("input_audit.json", "optimizer/requests.json", "optimizer/usage.json", "instructions.json",
             "validation_ids.json", "llama_settings.json", "evaluation_inputs.json", "generation_frozen.json",
             "generation_validity.json", "generations.jsonl", "scoring_inputs.json", "scores.jsonl", "usage.json")
    freeze(OUT / "artifact_hashes.json", {name: prior.file_hash(OUT / name) for name in files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("generate", "score"))
    args = parser.parse_args()
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    edit.OUT = echo.OUT = fixed3.OUT = OUT
    edit.OPTIMIZER = OPTIMIZER
    edit.ARMS = ARMS
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        {"generate": generate, "score": score}[args.phase]()
    print(f"2-B-2 Qwen C/D {args.phase} 완료", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (fixed3.StageError, prior.StageError) as error:
        sys.exit(str(error))
