"""Summarize frozen SAMSum validation responses and paired ROUGE-1 contrasts."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


CONDITIONS = ("A", "B", "C")
N_DIALOGUES = 300
A_REPLAYED = 282
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 35
ALPHA = 0.05
PRIMARY_PAIRS = (("B", "A"), ("C", "A"))
ROUGE_FIELDS = ("rouge1_f1", "rouge1_precision", "rouge1_recall", "rouge2_f1", "rougeL_f1")
TOKEN_FIELDS = ("input_tokens", "output_tokens")
SUMMARY_TAG = re.compile(r"<summary>(.*?)</summary>", re.DOTALL)
ROOT = Path(__file__).resolve().parents[2]
VALIDATION_CSV = ROOT.parents[4] / (
    ".cache/huggingface/hub/datasets--knkarthick--samsum/"
    "snapshots/6b929ff10edec703164e3ddb2e94aae058c9ab5f/validation.csv"
)


def normalize_whitespace(text):
    return " ".join(text.split())


def load_validation(input_dir, validation_csv):
    ids = json.loads((input_dir / "validation_ids.json").read_text(encoding="utf-8"))
    if (
        not isinstance(ids, list) or len(ids) != N_DIALOGUES
        or any(not isinstance(dialogue_id, str) or not dialogue_id.strip() for dialogue_id in ids)
        or len(set(ids)) != N_DIALOGUES
    ):
        raise ValueError(f"validation_ids.json must contain {N_DIALOGUES} unique nonempty string IDs")
    validation = pd.read_csv(validation_csv, usecols=["id", "dialogue"], dtype=str, keep_default_na=False)
    selected = validation.loc[validation["id"].isin(ids)]
    if len(selected) != N_DIALOGUES or selected["id"].nunique() != N_DIALOGUES:
        raise ValueError("validation.csv must contain every expected validation ID exactly once")
    dialogues = {row.id: normalize_whitespace(row.dialogue) for row in selected.itertuples(index=False)}
    if not all(dialogues.values()):
        raise ValueError("validation.csv contains an empty evaluation dialogue")
    return ids, dialogues


def load_jsonl(path, expected_keys):
    rows = {}
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                key = (row["condition"], row["id"])
                if key not in expected_keys:
                    raise ValueError("unexpected condition or validation ID")
                if key in rows:
                    raise ValueError("duplicate condition and validation ID")
                rows[key] = row
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path.name} line {line_number}: {exc}") from exc
    if rows.keys() != expected_keys:
        raise ValueError(f"{path.name} is missing {len(expected_keys - rows.keys())} condition and ID pairs")
    return rows


def diagnose(generation, score, dialogue):
    raw = generation["raw_output"]
    if raw is not None and not isinstance(raw, str):
        raise ValueError("raw_output must be a string or null")
    raw = raw or ""
    summary_tag = SUMMARY_TAG.search(raw)
    summary = (summary_tag.group(1) if summary_tag else raw).strip()
    if generation["summary"] != summary:
        raise ValueError("frozen summary differs from the scoring extraction rule")
    if type(score["empty_output"]) is not bool or score["empty_output"] != (not summary):
        raise ValueError("empty output flag differs from the frozen summary")
    if type(score["words"]) is not int or score["words"] != len(summary.split()):
        raise ValueError("word count differs from the frozen summary")
    if generation["finish_reason"] not in ("stop", "length"):
        raise ValueError("unexpected finish reason")
    for field in TOKEN_FIELDS:
        value = score[field]
        if type(value) is not int or value < 0 or type(generation[field]) is not int or generation[field] != value:
            raise ValueError(f"{field} is invalid or differs between scores and generations")
    for field in ROUGE_FIELDS:
        value = score[field]
        if type(value) not in (float, int) or not 0 <= value <= 1:
            raise ValueError(f"{field} must be between 0 and 1")

    prefix, opening_tag, _ = raw.partition("<summary>")
    prefix = prefix if opening_tag else ""
    return {
        "missing_summary_tag": summary_tag is None,
        "max_tokens_finish": generation["finish_reason"] == "length",
        "empty_output": score["empty_output"],
        "nonempty_summary_prefix": bool(prefix.strip()),
        "starts_with_example": raw.lstrip().startswith("<example>"),
        "prefix_replays_dialogue": normalize_whitespace(prefix.replace("<example>", "")) == dialogue,
        "raw_contains_dialogue": dialogue in normalize_whitespace(raw),
        "summary_pair_only": (
            SUMMARY_TAG.fullmatch(raw.strip()) is not None
            and raw.count("<summary>") == raw.count("</summary>") == 1
        ),
    }


def summarize_conditions(ids, dialogues, generations, scores):
    summaries = []
    diagnostics = {}
    for condition in CONDITIONS:
        keys = [(condition, dialogue_id) for dialogue_id in ids]
        flags = []
        for key in keys:
            try:
                flags.append(diagnose(generations[key], scores[key], dialogues[key[1]]))
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{condition}, validation position {len(flags) + 1}: {exc}") from exc
        diagnostics[condition] = {field: np.array([row[field] for row in flags]) for field in flags[0]}
        summary = {"condition": condition, "n": len(ids)}
        for field in (*ROUGE_FIELDS, "words", *TOKEN_FIELDS):
            summary[f"mean_{field}"] = float(np.mean([scores[key][field] for key in keys]))
        for field in TOKEN_FIELDS:
            summary[f"total_{field}"] = sum(scores[key][field] for key in keys)
        for field, values in diagnostics[condition].items():
            summary[f"{field}_n"] = int(values.sum())
        summaries.append(summary)

    baseline_tokens = summaries[0]["total_output_tokens"]
    for row in summaries:
        row["output_token_reduction_vs_a"] = (
            1 - row["total_output_tokens"] / baseline_tokens if baseline_tokens else None
        )
    return summaries, diagnostics


def resample(n):
    if n == 0:
        return None
    return np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(BOOTSTRAP_DRAWS, n))


def contrast_row(group, plus, minus, values, indices=None, simultaneous=False):
    row = {
        "group": group,
        "contrast": f"{plus}-{minus}",
        "n": len(values),
        "rouge1_f1_delta": float(values.mean()) if values.size else None,
        "ci95_low": None,
        "ci95_high": None,
        "bonferroni_familywise_ci95_low": None,
        "bonferroni_familywise_ci95_high": None,
    }
    if indices is not None:
        means = values[indices].mean(axis=1)
        row["ci95_low"], row["ci95_high"] = np.quantile(means, [ALPHA / 2, 1 - ALPHA / 2])
        if simultaneous:
            tail = ALPHA / (2 * len(PRIMARY_PAIRS))
            row["bonferroni_familywise_ci95_low"], row["bonferroni_familywise_ci95_high"] = np.quantile(
                means, [tail, 1 - tail]
            )
    return row


def summarize_contrasts(ids, scores, diagnostics):
    rouge1 = {
        condition: np.array([scores[condition, dialogue_id]["rouge1_f1"] for dialogue_id in ids])
        for condition in CONDITIONS
    }
    replayed = {condition: flags["prefix_replays_dialogue"] for condition, flags in diagnostics.items()}
    if replayed["A"].sum() != A_REPLAYED:
        raise ValueError(f"A must reproduce {A_REPLAYED} prefix replays, found {replayed['A'].sum()}")
    all_tagged = np.logical_and.reduce([~diagnostics[c]["missing_summary_tag"] for c in CONDITIONS])
    full_indices = resample(len(ids))
    tagged_indices = resample(int(all_tagged.sum()))

    pairs = (*PRIMARY_PAIRS, ("C", "B"))
    rows = []
    for plus, minus in pairs:
        primary = (plus, minus) in PRIMARY_PAIRS
        differences = rouge1[plus] - rouge1[minus]
        group = "primary" if primary else "exploratory"
        rows.append(contrast_row(group, plus, minus, differences, full_indices, simultaneous=primary))
        rows.append(contrast_row(
            "all_complete_summary_tags", plus, minus, differences[all_tagged], tagged_indices, simultaneous=primary
        ))
        if primary:
            rows.append(contrast_row("a_replayed", plus, minus, differences[replayed["A"]]))
            removed = replayed["A"] & ~replayed[plus]
            rows.append(contrast_row("a_replay_disappeared", plus, minus, differences[removed]))
    return rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.9f}" if isinstance(value, float) else value for key, value in row.items()})


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "logs" / here.name)
    parser.add_argument("--validation-csv", type=Path, default=VALIDATION_CSV)
    parser.add_argument("--output-dir", type=Path, default=here)
    args = parser.parse_args()
    try:
        ids, dialogues = load_validation(args.input_dir, args.validation_csv)
        keys = {(condition, dialogue_id) for condition in CONDITIONS for dialogue_id in ids}
        generations = load_jsonl(args.input_dir / "generations.jsonl", keys)
        scores = load_jsonl(args.input_dir / "scores.jsonl", keys)
        conditions, diagnostics = summarize_conditions(ids, dialogues, generations, scores)
        contrasts = summarize_contrasts(ids, scores, diagnostics)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "conditions.csv", conditions)
    write_csv(args.output_dir / "contrasts.csv", contrasts)
    print(f"Wrote {len(conditions)} conditions and {len(contrasts)} contrasts to {args.output_dir}")


if __name__ == "__main__":
    main()
