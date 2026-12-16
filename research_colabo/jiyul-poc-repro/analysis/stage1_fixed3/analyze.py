"""Aggregate SAMSum validation scores and bootstrap paired ROUGE-1 contrasts."""

import argparse
import csv
import json
from collections import Counter
from math import prod
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


N_DIALOGUES = 300
N_OVERLAP = 9
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 35
ALPHA = 0.05

CONDITIONS = {
    "E0": "Baseline",
    "E1": "Length",
    "E2": "Style",
    "E3": "Content",
    "E4": "Length + style",
    "E5": "Length + content",
    "E6": "Style + content",
    "E7": "Length + style + content",
    "E8": "Fixed 3",
    "E9": "Random 3",
    "E10": "BERT similar 3",
}
FACTORIAL_CELLS = {"E0": "", "E1": "L", "E2": "S", "E3": "C", "E4": "LS", "E5": "LC", "E6": "SC", "E7": "LSC"}
FACTORIAL_CONTRASTS = ("L", "S", "C", "LS", "LC", "SC", "LSC")
EXPLORATORY_PAIRS = [(condition, "E0") for condition in tuple(CONDITIONS)[1:]] + [
    ("E5", "E1"),
    ("E6", "E2"),
    ("E7", "E4"),
    ("E7", "E8"),
    ("E9", "E8"),
    ("E10", "E9"),
    ("E10", "E8"),
]
CONTENT_PAIRS = [("E3", "E0"), ("E5", "E1"), ("E6", "E2"), ("E7", "E4")]
ROUGE_FIELDS = ("rouge1_f1", "rouge1_precision", "rouge1_recall", "rouge2_f1", "rougeL_f1")
COUNT_FIELDS = ("words", "input_tokens", "output_tokens")
BOOLEAN_FIELDS = ("exact_copy", "empty_output")


def load_ids(path, n):
    ids = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(ids, list)
        or len(ids) != n
        or any(not isinstance(dialogue_id, str) or not dialogue_id.strip() for dialogue_id in ids)
        or len(set(ids)) != n
    ):
        raise ValueError(f"{path.name} must contain {n} unique nonempty string IDs")
    return ids


def load_scores(input_dir):
    ids = load_ids(input_dir / "validation_ids.json", N_DIALOGUES)
    expected_ids = set(ids)
    rows = {condition: {} for condition in CONDITIONS}
    with (input_dir / "scores.jsonl").open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                condition, dialogue_id = row["condition"], row["id"]
                if not isinstance(condition, str) or condition not in rows:
                    raise ValueError(f"unrecognized condition {condition!r}")
                if not isinstance(dialogue_id, str) or dialogue_id not in expected_ids:
                    raise ValueError(f"unexpected validation ID {dialogue_id!r}")
                if dialogue_id in rows[condition]:
                    raise ValueError(f"duplicate ID {dialogue_id!r} for {condition}")
                for field in (*ROUGE_FIELDS, "copy_rate"):
                    value = row[field]
                    if field == "copy_rate" and value is None:
                        continue
                    if type(value) not in (float, int) or not 0 <= value <= 1:
                        raise ValueError(f"{field} must be numeric and between 0 and 1")
                for field in COUNT_FIELDS:
                    if type(row[field]) is not int or row[field] < 0:
                        raise ValueError(f"{field} must be a nonnegative integer")
                for field in BOOLEAN_FIELDS:
                    if type(row[field]) is not bool:
                        raise ValueError(f"{field} must be a boolean")
                rows[condition][dialogue_id] = row
            except (KeyError, ValueError) as exc:
                raise ValueError(f"scores.jsonl line {line_number}: {exc}") from exc

    missing = {condition: len(expected_ids - by_id.keys()) for condition, by_id in rows.items()}
    if any(missing.values()):
        details = ", ".join(f"{condition}={count}" for condition, count in missing.items() if count)
        raise ValueError(f"missing validation IDs by condition: {details}")

    return {condition: [by_id[dialogue_id] for dialogue_id in ids] for condition, by_id in rows.items()}


def summarize_conditions(scores):
    summaries = []
    for condition, rows in scores.items():
        summary = {"condition": condition, "label": CONDITIONS[condition], "n": len(rows)}
        for field in (*ROUGE_FIELDS, *COUNT_FIELDS):
            summary[f"mean_{field}"] = float(np.mean([row[field] for row in rows]))
        copy_rates = [row["copy_rate"] for row in rows if row["copy_rate"] is not None]
        summary["mean_copy_rate"] = float(np.mean(copy_rates)) if copy_rates else None
        summary["copy_rate_n"] = len(copy_rates)
        summary["copy_rate_undefined_n"] = len(rows) - len(copy_rates)
        for label, field in (("full_copy", "exact_copy"), ("empty", "empty_output")):
            count = sum(row[field] for row in rows)
            summary[f"{label}_n"] = count
            summary[f"{label}_rate"] = count / len(rows)
        for field in ("input_tokens", "output_tokens"):
            summary[f"total_{field}"] = sum(row[field] for row in rows)
        summaries.append(summary)
    return summaries


def bootstrap_contrast(group, label, weights, differences, sample_indices):
    bootstrap_means = differences[sample_indices].mean(axis=1)
    low, high = np.quantile(bootstrap_means, [ALPHA / 2, 1 - ALPHA / 2])
    simultaneous_low, simultaneous_high = None, None
    if group == "factorial":
        tail = ALPHA / (2 * len(FACTORIAL_CONTRASTS))
        simultaneous_low, simultaneous_high = np.quantile(bootstrap_means, [tail, 1 - tail])
    return {
        "group": group,
        "contrast": label,
        "weights": " ".join(f"{condition}={weight:+g}" for condition, weight in weights.items()),
        "n": len(differences),
        "rouge1_f1_delta": differences.mean(),
        "ci95_low": low,
        "ci95_high": high,
        "bonferroni_familywise_ci95_low": simultaneous_low,
        "bonferroni_familywise_ci95_high": simultaneous_high,
        "max_abs_word_difference": None,
    }


def summarize_contrasts(scores):
    rouge1 = {
        condition: np.array([row["rouge1_f1"] for row in rows], dtype=float)
        for condition, rows in scores.items()
    }
    words = {
        condition: np.array([row["words"] for row in rows], dtype=int)
        for condition, rows in scores.items()
    }
    # Every full-sample contrast uses the same resampled validation-dialogue indices.
    n = len(scores["E0"])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample_indices = rng.integers(0, n, (BOOTSTRAP_DRAWS, n))
    contrasts = []
    for factors in FACTORIAL_CONTRASTS:
        # Alternate signs within the contrast and average across the remaining factors.
        weights = {
            condition: prod(1 if factor in cell else -1 for factor in factors) / 2 ** (3 - len(factors))
            for condition, cell in FACTORIAL_CELLS.items()
        }
        differences = sum(weight * rouge1[condition] for condition, weight in weights.items())
        contrasts.append(bootstrap_contrast("factorial", factors, weights, differences, sample_indices))

    for plus, minus in EXPLORATORY_PAIRS:
        label = f"{plus}-{minus}"
        weights = {plus: 1, minus: -1}
        differences = rouge1[plus] - rouge1[minus]
        contrasts.append(bootstrap_contrast("exploratory", label, weights, differences, sample_indices))

    for plus, minus in CONTENT_PAIRS:
        # This descriptive subset is selected using both conditions' output lengths.
        differences = (rouge1[plus] - rouge1[minus])[np.abs(words[plus] - words[minus]) <= 3]
        contrasts.append({
            "group": "posthoc_length_subset",
            "contrast": f"{plus}-{minus}",
            "weights": f"{plus}=+1 {minus}=-1",
            "n": len(differences),
            "rouge1_f1_delta": differences.mean() if differences.size else None,
            "ci95_low": None,
            "ci95_high": None,
            "bonferroni_familywise_ci95_low": None,
            "bonferroni_familywise_ci95_high": None,
            "max_abs_word_difference": 3,
        })
    return contrasts


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.9f}" if isinstance(value, float) else value for key, value in row.items()})


def plot_results(path, conditions, contrasts, e10_exact_matches):
    navy = "#143e57"
    teal = "#007d74"
    family_color = "#7896a8"
    fig, (means, effects) = plt.subplots(1, 2, figsize=(12, 6.2))
    fig.subplots_adjust(left=0.22, right=0.97, bottom=0.20, top=0.78, wspace=0.25)
    fig.text(0.06, 0.94, "ROUGE-1 on SAMSum validation", fontsize=20, fontweight="bold", color=navy)
    fig.text(
        0.06, 0.89, f"{N_DIALOGUES} paired dialogues · {BOOTSTRAP_DRAWS:,} bootstrap draws",
        fontsize=11, color="#3d565f",
    )
    overlap_note = f"The E10 candidate pool includes {N_OVERLAP} exact dialogue overlaps with validation."
    if e10_exact_matches is not None:
        overlap_note = f"E10 retrieved an exact dialogue match for {e10_exact_matches} validation inputs."
    fig.text(0.06, 0.855, overlap_note, fontsize=10, color="#3d565f")

    mean_y = np.arange(len(conditions))
    mean_f1 = np.array([row["mean_rouge1_f1"] for row in conditions]) * 100
    mean_colors = [navy if row["condition"] in FACTORIAL_CELLS else teal for row in conditions]
    means.scatter(mean_f1, mean_y, color=mean_colors, s=44, zorder=3)
    margin = max(float(np.ptp(mean_f1)) * 0.13, 0.9)
    means.set_xlim(mean_f1.min() - margin, mean_f1.max() + 2 * margin)
    for value, y in zip(mean_f1, mean_y):
        means.annotate(f"{value:.2f}", (value, y), xytext=(7, 0), textcoords="offset points", va="center", fontsize=9)
    means.set_yticks(mean_y, [f'{row["condition"]}  {row["label"]}' for row in conditions])
    means.set_ylim(len(mean_y) - 0.35, -0.65)
    means.set_title("Condition means", loc="left", color=navy, fontweight="bold", pad=10)
    means.set_xlabel("Mean ROUGE-1 F1 (0–100)", labelpad=9)

    primary = [row for row in contrasts if row["group"] == "factorial"]
    effect_y = np.arange(len(primary))
    effects.axvline(0, color="#64757e", linestyle="--", linewidth=1.1, zorder=2)
    intervals = [
        ("bonferroni_familywise_ci95", family_color, 1.6, "95% Bonferroni simultaneous CI"),
        ("ci95", navy, 3.6, "95% percentile CI"),
    ]
    for prefix, color, linewidth, label in intervals:
        low = [100 * row[f"{prefix}_low"] for row in primary]
        high = [100 * row[f"{prefix}_high"] for row in primary]
        effects.hlines(effect_y, low, high, color=color, linewidth=linewidth, label=label, zorder=3)
    effects.scatter([100 * row["rouge1_f1_delta"] for row in primary], effect_y, color=navy, s=30, zorder=4)
    effects.set_yticks(effect_y, [" × ".join(row["contrast"]) for row in primary])
    effects.set_ylim(len(effect_y) - 0.35, -0.65)
    effects.margins(x=0.12)
    effects.set_title("Factorial effects", loc="left", color=navy, fontweight="bold", pad=10)
    effects.set_xlabel("ROUGE-1 F1 difference (points)", labelpad=9)
    effects.legend(loc="upper left", bbox_to_anchor=(0, -0.22), frameon=False, fontsize=9, borderaxespad=0)

    for axis in (means, effects):
        axis.grid(axis="x", color="#e4eaed", linewidth=0.7)
        axis.spines[["top", "left", "right"]].set_visible(False)
        axis.spines["bottom"].set_color("#b7c5cd")
        axis.tick_params(axis="both", length=0, pad=7)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=here.parent.parent / "logs" / here.name)
    parser.add_argument("--output-dir", type=Path, default=here)
    args = parser.parse_args()
    e10_exact_matches = None
    try:
        scores = load_scores(args.input_dir)
        overlap_ids = set(load_ids(args.input_dir / "overlap_ids.json", N_OVERLAP))
        if not overlap_ids <= {row["id"] for row in scores["E0"]}:
            raise ValueError("overlap_ids.json contains an ID absent from validation_ids.json")
        retrieval_path = args.input_dir / "retrieval_summary.json"
        if retrieval_path.is_file():
            retrieval = json.loads(retrieval_path.read_text(encoding="utf-8"))
            e10_exact_matches = retrieval["E10"]["evaluations_with_exact_dialogue_match"]
            if type(e10_exact_matches) is not int or not 0 <= e10_exact_matches <= len(overlap_ids):
                raise ValueError("retrieval_summary.json contains an invalid E10 exact match count")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    clean_scores = {
        condition: [row for row in rows if row["id"] not in overlap_ids]
        for condition, rows in scores.items()
    }
    conditions = summarize_conditions(scores)
    contrasts = summarize_contrasts(scores)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "conditions.csv", conditions)
    write_csv(args.output_dir / "contrasts.csv", contrasts)
    write_csv(args.output_dir / "conditions_clean.csv", summarize_conditions(clean_scores))
    write_csv(args.output_dir / "contrasts_clean.csv", summarize_contrasts(clean_scores))
    plot_results(args.output_dir / "rouge1_effects.png", conditions, contrasts, e10_exact_matches)
    group_counts = Counter(row["group"] for row in contrasts)
    print(f"Wrote {len(conditions)} conditions and {dict(group_counts)} contrasts per analysis to {args.output_dir}")


if __name__ == "__main__":
    main()
