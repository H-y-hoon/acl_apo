"""Score only sealed generations and compute paired seed-35 bootstrap contrasts."""

import fcntl
import os
import sys

sys.dont_write_bytecode = True
from .run import HERE, LOGS, MODELS, OUT, fixed3, freeze, load, prior, require, train_data
from ..stage2b2_qwen_analysis.analyze import CONDITIONS, METRICS, check_optimizer, evaluate, verify

import numpy as np
from rouge_score.rouge_scorer import RougeScorer


def frozen_rows():
    raw = (OUT / "generations.jsonl").read_bytes()
    rows = [prior.load_json(line) for line in raw.splitlines()]
    arms = list(load(OUT / "instructions.json"))
    ids = load(OUT / "validation_ids.json")
    require(len(ids) == len(set(ids)) == 300
            and [(row["condition"], row["id"]) for row in rows] == [(arm, x) for arm in arms for x in ids]
            and load(OUT / "generation_frozen.json") == {"n": len(rows), "sha256": fixed3.sha256(raw)},
            "Oracle generations are incomplete or differ from seal")
    inputs = load(OUT / "evaluation_inputs.json")
    for name in ("instructions", "llama_settings"):
        require(prior.file_hash(OUT / f"{name}.json") == inputs[f"{name}_sha256"], f"Changed {name}")
    return rows, ids, arms


def train_summary():
    _, data, _ = train_data()
    ref = load(OUT / "reference_mapping/labels.json")
    generated = data["generated_labels"]
    manual = load(OUT / "manual_audit.json")
    qwen_audit = load(OUT / "source_audit.json")["qwen_by_dialogue"]
    inventory = {
        "matched_pairs": sum(item["existing_pairs"] for item in qwen_audit.values()),
        "dialogues_with_matched_pairs": sum(bool(item["existing_pairs"]) for item in qwen_audit.values()),
        "strict_qwen_pairs": sum(len(item["strict_pairs"]) for item in qwen_audit.values()),
        "dialogues_with_strict_qwen_pairs": sum(bool(item["strict_pairs"]) for item in qwen_audit.values()),
    }

    def summarize(pairs):
        valid_remove = valid_add = valid_pair = 0
        for n, pair in pairs.items():
            remove, include = pair["remove"], pair["include"]
            deletion = (generated[n][remove], ref[n][remove]) == ("Included", "Absent")
            addition = (generated[n][include], ref[n][include]) == ("Absent", "Included")
            valid_remove += deletion
            valid_add += addition
            valid_pair += deletion and addition
        return {"swaps": len(pairs), "strict_removals": valid_remove,
                "strict_additions": valid_add, "strict_swaps": valid_pair}

    matches = OUT / "matched_selection/selection.json"
    variants = {name: summarize(manual[name]) for name in ("existing_C", "E")}
    if matches.exists():
        variants["C_matched"] = summarize(load(matches))
    oracle_dialogues = sum(
        any((generated[n][f], ref[n][f]) == ("Included", "Absent") for f in labels)
        and any((generated[n][f], ref[n][f]) == ("Absent", "Included") for f in labels)
        for n, labels in generated.items()
    )
    pairs = manual["E"]
    quote_audit = load(OUT / "reference_mapping/audit.json")
    affected = [n for n, audit in quote_audit.items() if audit["quote_issues"]]
    return {
        "reference_mapping": load(OUT / "reference_mapping/aggregate.json"),
        "qwen_inventory": inventory, "comparison": variants,
        "dialogues_with_label_eligible_oracle_swaps": oracle_dialogues,
        "original_C_dialogues_eligible": len(set(pairs) & set(manual["existing_C"])),
        "oracle_selected_dialogues_with_quote_issue": len(set(pairs) & set(affected)),
        "matched_case_control": matches.exists(),
        "oracle_edit_phrase_words": {
            field: sum(len(row[field].split()) for row in pairs.values())
            for field in ("remove_phrase", "include_phrase")
        },
    }


def usage(rows):
    mapping = load(OUT / "reference_mapping/usage.json")
    claude = load(OUT / "optimizer/Claude/optimizer/usage.json")
    local = {"qwen_optimization": load(OUT / "optimizer/Qwen/optimizer/usage.json")}
    if (OUT / "matched_selection/usage.json").exists():
        local["qwen_selection"] = load(OUT / "matched_selection/usage.json")
    freeze(OUT / "usage.json", {
        "sonnet_reference_mapping": mapping, "sonnet_optimization": claude,
        "sonnet_api_calls": mapping["attempts"] + claude["calls"],
        "sonnet_estimated_usd": round(mapping["estimated_noncache_usd"] + claude["estimated_noncache_usd"], 6),
        "sonnet_pricing_usd_per_million": {"input": 3, "output": 15},
        **local, "llama_validation": {
            "generations": len(rows), "input_tokens": sum(row["input_tokens"] for row in rows),
            "output_tokens": sum(row["output_tokens"] for row in rows),
        },
        "local_gpu_cost_usd": None,
    })


def analyze():
    rows, ids, arms = frozen_rows()
    hashes, _ = verify(ids)
    hashes[OUT.name] = prior.file_hash(OUT / "generations.jsonl")
    examples = prior.read_fixed_examples()
    check_optimizer(examples)
    shots = [{"x": example["dialogue"], "y": example["human_summary"]} for example in examples]
    samples = load(LOGS / "stage2a_full_qwen/sample.json")["samples"]
    wanted = set(ids)
    refs = {row["id"]: (row["dialogue"], row["summary"])
            for row in fixed3.samsum_rows("validation.csv", ["id", "dialogue", "summary"]) if row["id"] in wanted}
    require(set(refs) == set(ids) and all(dialogue.strip() and reference.strip() for dialogue, reference in refs.values())
            and all(row["dialogue"] == refs[row["id"]][0] for row in samples),
            "Validation references or dialogues differ")
    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    fixed3.OUT = OUT
    fixed3.save_jsonl("scores.jsonl", (fixed3.metric_row(scorer, row, *refs[row["id"]]) for row in rows),
                      keep_existing=True)
    freeze(OUT / "scoring_inputs.json", {
        "generations_sha256": hashes[OUT.name],
        "references_sha256": fixed3.sha256(prior.json_bytes([refs[x] for x in ids])),
        "metrics": ["rouge1", "rouge2", "rougeL"], "use_stemmer": True,
    })
    metrics, data, generated = {}, {}, {}
    conditions = {**CONDITIONS, **{arm: (OUT, arm) for arm in arms}}
    previous = load(HERE.parent / "stage2b2_qwen_analysis/results.json")
    for name, (path, arm) in conditions.items():
        metrics[name], data[name], generated[name] = evaluate(path, arm, shots, ids, refs, scorer)
        if name in previous["metrics"]:
            require(metrics[name] == previous["metrics"][name] and hashes[path.name] == previous["hashes"][path.name],
                    f"Existing score or generation hash differs for {name}")

    draws = np.random.default_rng(35).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=10000)
    contrasts = {}
    for model in MODELS:
        treatment = f"{model} E"
        controls = [f"{model} D", f"{model} C"]
        matched = f"{model} C_matched"
        if matched in conditions:
            controls.append(matched)
        for control in controls:
            dif = data[treatment] - data[control]
            interval = np.quantile(draws @ dif / len(ids), [.025, .975], axis=0).T
            rouge = dif[:, 0]
            contrasts[f"{treatment} - {control}"] = {
                "win": int(sum(rouge > 1e-12)), "tie": int(sum(abs(rouge) <= 1e-12)),
                "loss": int(sum(rouge < -1e-12)),
                "identical_outputs": sum(a == b for a, b in zip(generated[treatment], generated[control], strict=True)),
                "metrics": {
                    k: {"mean": mean, "ci": ci.tolist()}
                    for k, mean, ci in zip(METRICS, dif.mean(axis=0).tolist(), interval, strict=True)
                },
            }
    usage(rows)
    optimizer_files = tuple(
        str(path.relative_to(OUT)) for path in sorted((OUT / "optimizer").rglob("*")) if path.is_file()
    )
    matched_files = tuple(
        str(path.relative_to(OUT)) for path in sorted((OUT / "matched_selection").rglob("*")) if path.is_file()
    )
    files = ("source_audit.json", "manual_audit.json", "optimizer_input_audit.json", "instructions.json",
             "validation_ids.json", "llama_settings.json", "evaluation_inputs.json", "generation_frozen.json",
             "generation_validity.json", "generations.jsonl", "scoring_inputs.json", "scores.jsonl", "usage.json",
             "reference_mapping/labels.json", "reference_mapping/usage.json")
    freeze(OUT / "artifact_hashes.json", {name: prior.file_hash(OUT / name) for name in (*files, *optimizer_files, *matched_files)})
    freeze(HERE / "results.json", {
        "design": {"seed": 35, "validation_dialogues": len(ids), "bootstrap_draws": 10000,
                   "bootstrap_confidence": 0.95, "new_llama_generations": len(rows),
                   "rechecked_validation_requests_and_scores": len(ids) * len(metrics)},
        "training": train_summary(), "instructions": load(OUT / "instructions.json"),
        "hashes": hashes, "metrics": metrics, "contrasts": contrasts,
    })


if __name__ == "__main__":
    os.umask(0o077)
    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        analyze()
