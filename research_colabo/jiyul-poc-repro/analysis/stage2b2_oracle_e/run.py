"""Prepare and run the seed-35 Stage 2-B-2 Oracle comparison."""

import argparse
from collections import Counter
import csv
import fcntl
import logging
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from stage2b2_edit import run as edit
from stage2b2_qwen_cd import run as qwen

prior, echo, fixed3 = edit.prior, edit.echo, edit.echo.fixed3
audit, mapping = edit.audit, edit.mapping
load, freeze, require = edit.load, edit.freeze, edit.require
LOGS = edit.ROOT / "logs"
OUT = LOGS / "stage2b2_oracle_e"
SOURCE = LOGS / "stage2b2_edit"
TRAIN = SOURCE / "train"
ORIGINAL = ("026", "023", "011")
MODELS = ("Claude", "Qwen")


def train_data():
    paths = {name: TRAIN / path for name, path in {
        "samples": "sample.json", "summaries": "summaries.json", "facts": "facts.json",
        "generated_labels": "mapping/labels.json", "predictions": "judge/predictions.json",
        "recommendation_selection": "recommendation_selection.json", "sampling": "sampling.json",
    }.items()}
    data = {name: load(path) for name, path in paths.items()}
    samples = {f"{row['number']:03d}": row for row in data["samples"]["samples"]}
    require(list(samples) == [f"{n:03d}" for n in range(1, 33)]
            and len({row["id"] for row in samples.values()}) == 32, "Invalid existing train sample")
    for name in ("summaries", "facts", "generated_labels", "predictions"):
        require(list(data[name]) == list(samples), f"Train order differs for {name}")
    order = data["sampling"]["common_order"]
    require(data["sampling"]["seed"] == 35 and set(order) == set(samples) and len(order) == 32,
            "Invalid seed or existing practice order")
    return samples, data, {name: prior.file_hash(path) for name, path in paths.items()}


def qwen_inventory(data):
    predictions, facts, labels = (data[name] for name in ("predictions", "facts", "generated_labels"))
    strict = {}
    for n, prediction in predictions.items():
        expected = edit.judge.match_facts(facts[n], labels[n])
        pairs = prediction["pairs"]
        require([{key: pair[key] for key in ("in", "out")} for pair in pairs] == expected,
                f"Existing Qwen matching differs at {n}")
        strict[n] = [pair for pair in pairs if pair["forward"] == pair["reverse"] == "swap"]
    order = data["sampling"]["common_order"]
    selected = tuple(n for n in order if strict[n])
    saved = data["recommendation_selection"]
    require(selected == tuple(saved["selected"]["C"]) == ORIGINAL and saved["available"]["C"] == len(selected),
            "Existing strict Qwen recommendation inventory differs")
    return strict


def map_train():
    samples, data, hashes = train_data()
    strict = qwen_inventory(data)
    freeze(OUT / "source_audit.json", {
        "sha256": hashes, "design_sha256": prior.file_hash(HERE / "설계.md"),
        "qwen_by_dialogue": {
            n: {"existing_pairs": len(data["predictions"][n]["pairs"]), "strict_pairs": pairs}
            for n, pairs in strict.items()
        },
    })
    wanted = {row["id"]: (n, row["dialogue"]) for n, row in samples.items()}
    references = {}
    with (fixed3.SAMSUM / "train.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["id"] not in wanted:
                continue
            n, dialogue = wanted[row["id"]]
            require(n not in references and dialogue == row["dialogue"] and row["summary"].strip(),
                    f"Invalid source train dialogue or reference at {n}")
            references[n] = row["summary"]
    require(set(references) == set(samples), "Authorized train references are incomplete")
    references = {n: references[n] for n in samples}
    freeze(OUT / "train_references.json", references)
    directory = OUT / "reference_mapping"
    directory.mkdir(mode=0o700, exist_ok=True)
    prompt_path = prior.HERE / "claude_prompt.txt"
    prompt = prompt_path.read_text(encoding="utf-8")
    # Reuse the generated-summary runner with the original reference-summary request builder.
    mapping.judge_request = lambda facts, reference: audit.request_for(prompt, facts, reference)
    mapping.run_mapping(directory, data["facts"], references, {
        "scope": "32 existing SAMSum train practice dialogues",
        "train_inputs_sha256": hashes,
        "references_sha256": prior.file_hash(OUT / "train_references.json"),
        "rubric_sha256": prior.file_hash(prompt_path),
    })


def selections():
    _, data, hashes = train_data()
    require(load(OUT / "source_audit.json")["sha256"] == hashes, "Train artifact hash changed")
    manual = load(OUT / "manual_audit.json")
    strict, generated = qwen_inventory(data), data["generated_labels"]
    references = load(OUT / "reference_mapping/labels.json")
    require(tuple(manual["existing_C"]) == ORIGINAL and len(manual["E"]) == 3,
            "Missing direct C audit or three Oracle swaps")
    for n, pair in manual["existing_C"].items():
        require((pair["remove"], pair["include"]) == (strict[n][0]["in"], strict[n][0]["out"]),
                "Direct C audit differs from selected original swap")
    for n, pair in manual["E"].items():
        remove, include = pair["remove"], pair["include"]
        require((generated[n][remove], references[n][remove]) == ("Included", "Absent")
                and (generated[n][include], references[n][include]) == ("Absent", "Included"),
                f"Oracle swap labels differ from protocol at {n}")
    return manual["E"]


def select_qwen_matches(ordinals):
    """Select among existing C judge pairs, using only data the original critic received."""
    samples, data, _ = train_data()
    directory = OUT / "matched_selection"
    directory.mkdir(mode=0o700, exist_ok=True)
    qwen.OPTIMIZER = directory
    prompt = (HERE / "matched_prompt.txt").read_text(encoding="utf-8")
    examples = prior.read_fixed_examples()
    requests = {}
    for n in ordinals:
        pairs = {f"P{i}": {"in": pair["in"], "out": pair["out"]}
                 for i, pair in enumerate(data["predictions"][n]["pairs"], 1)}
        require(pairs, f"No existing Qwen matches at {n}")
        content = {
            "examples": examples, "target_dialogue": samples[n]["dialogue"],
            "generated_summary": data["summaries"][n], "facts": data["facts"][n], "pairs": pairs,
        }
        requests[n] = {**qwen.QWEN_SETTINGS, "temperature": 0, "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": prior.json_bytes(content).decode()},
        ]}
    freeze(directory / "requests.json", requests)
    for n, request in requests.items():
        qwen.call_once(n, request)
    result, usage = {}, {}
    for n, request in requests.items():
        digest = fixed3.sha256(prior.json_bytes(request))
        response, choice, usage[n] = qwen.optimizer_result(n, {"request_body_sha256": digest})
        message = choice["message"]
        require(response["model"] == qwen.QWEN_SETTINGS["model"] and choice["finish_reason"] == "stop"
                and not (message.get("reasoning") or message.get("reasoning_content")),
                f"Unexpected matched selection response at {n}")
        content, _, _ = edit.decompose.pilot.normalize_review_content(message["content"])
        picked = prior.load_json(content)
        require(set(picked) == {"pair_id"}, f"Unexpected matched selection fields at {n}")
        number = picked["pair_id"]
        candidates = prior.load_json(request["messages"][1]["content"])["pairs"]
        require(number in candidates, f"Matched selection pair is outside existing candidates at {n}")
        result[n] = {"remove": candidates[number]["in"], "include": candidates[number]["out"]}
    freeze(directory / "usage.json", usage)
    freeze(directory / "selection.json", result)
    return result


def optimizer_requests():
    oracle = selections()
    selected = {"E": oracle}
    if set(oracle) != set(ORIGINAL):
        selected["C_matched"] = select_qwen_matches(tuple(oracle))
    source_path = SOURCE / "optimizer/requests.json"
    source = load(source_path)["C"]
    samples, data, _ = train_data()
    facts = {n: {fact["id"]: fact["statement"] for fact in data["facts"][n]} for n in samples}
    system = source["system"]
    original_user, = source["messages"]
    expected = {
        "starting_task_instruction": fixed3.config.INITIAL_PROMPT,
        "demonstrations": prior.read_fixed_examples(),
        "output_format_instruction": echo.OUTPUT_CONSTRAINT,
        "practice_records": [{"dialogue": row["dialogue"], "generated_summary": data["summaries"][n]}
                             for n, row in samples.items()],
    }
    source_user = prior.load_json(original_user["content"])
    source_feedback = {n: record.pop("recommendation") for n, record in
                       zip(samples, source_user["practice_records"], strict=True) if "recommendation" in record}
    approved_feedback = data["recommendation_selection"]["first_recommendations"]["C"]
    require(source_feedback == approved_feedback and prior.json_bytes(source_user) == prior.json_bytes(expected)
            and system == (edit.HERE / "optimizer_prompt.txt").read_text(encoding="utf-8")
            and set(source) == set(edit.OPTIMIZER_SETTINGS) | {"system", "messages"}
            and all(source[k] == v for k, v in edit.OPTIMIZER_SETTINGS.items()),
            "Prior C input differs from its fixed records, settings, prompt or recommendations")
    claude_requests, qwen_requests = {}, {}
    for arm, recommendations in selected.items():
        user = prior.load_json(original_user["content"])
        for n, record in zip(samples, user["practice_records"], strict=True):
            record.pop("recommendation", None)
            if n in recommendations:
                pair = recommendations[n]
                record["recommendation"] = {
                    "action": "replace", "include": facts[n][pair["include"]], "remove": facts[n][pair["remove"]],
                }
        content = prior.json_bytes(user).decode()
        require(sum(record.pop("recommendation", None) is not None for record in user["practice_records"]) == 3
                and prior.json_bytes(user) == prior.json_bytes(expected), "Unexpected optimizer input changes")
        message = {**original_user, "content": content}
        claude_requests[arm] = {**source, "messages": [message]}
        qwen_requests[arm] = {**qwen.QWEN_SETTINGS, "messages": [{"role": "system", "content": system}, message]}
    model_requests = dict(zip(MODELS, (claude_requests, qwen_requests), strict=True))
    directory = OUT / "optimizer"
    for model, requests in model_requests.items():
        path = directory / model / "optimizer"
        path.mkdir(parents=True, mode=0o700, exist_ok=True)
        freeze(path / "requests.json", requests)
    freeze(OUT / "optimizer_input_audit.json", {
        "source_C_sha256": prior.file_hash(source_path),
        "system_sha256": fixed3.sha256(system.encode()),
        "common_user_content_sha256": fixed3.sha256(prior.json_bytes(expected)),
        "fixed_shots": 3, "records": len(samples),
        "manual_audit_sha256": prior.file_hash(OUT / "manual_audit.json"),
        "conditions": {model: {arm: fixed3.sha256(prior.json_bytes(request)) for arm, request in requests.items()}
                       for model, requests in model_requests.items()},
    })
    return model_requests


def optimize():
    model_requests = optimizer_requests()
    directory = OUT / "optimizer"
    instructions = {}
    for model, requests in model_requests.items():
        model_out = directory / model
        path = model_out / "optimizer"
        if model == "Claude":
            edit.OUT = fixed3.OUT = model_out
            edit.OPTIMIZER = path
            edit.ARMS = tuple(requests)
            edit.optimize()
            edits = load(model_out / "instructions.json")
        else:
            qwen.OPTIMIZER = path
            edits, usage = {}, {}
            for arm, request in requests.items():
                qwen.call_once(arm, request)
                digest = fixed3.sha256(prior.json_bytes(request))
                result, choice, usage[arm] = qwen.optimizer_result(arm, {"request_body_sha256": digest})
                edits[arm] = qwen.parse_instruction(arm, result, choice)
            freeze(path / "usage.json", usage)
            freeze(path / "instructions.json", edits)
        instructions.update({f"{model} {arm}": instruction for arm, instruction in edits.items()})
    freeze(OUT / "instructions.json", instructions)


def generate():
    arms = load(OUT / "instructions.json")
    samples = load(edit.QWEN / "sample.json")["samples"]
    ids = [row["id"] for row in samples]
    settings = {"url": echo.LLAMA_URL, **echo.LLAMA_SETTINGS}
    for folder, expected_arms in {
        "stage1_echo": {"B"}, "stage2b2_edit": {"C"}, "stage2b2_d": {"D"}, "stage2b2_qwen_cd": {"C", "D"},
    }.items():
        path = LOGS / folder
        old = load(path / "llama_settings.json")
        require(set(old.pop("conditions")) >= expected_arms and old == settings
                and load(path / "validation_ids.json") == ids, f"Existing validation input differs at {folder}")
    dialogues = {row["id"]: row["dialogue"]
                 for row in fixed3.samsum_rows("validation.csv", ["id", "dialogue"])}
    require(len(ids) == len(set(ids)) == 300 and all(row["dialogue"] == dialogues[row["id"]] for row in samples),
            "Validation dialogues differ from sealed source or SAMSum")
    edit.OUT = echo.OUT = fixed3.OUT = OUT
    edit.ARMS = tuple(arms)
    edit.generate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("map", "optimize", "generate"))
    args = parser.parse_args()
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    OUT.mkdir(mode=0o700, exist_ok=True)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        {"map": map_train, "optimize": optimize, "generate": generate}[args.phase]()


if __name__ == "__main__":
    main()
