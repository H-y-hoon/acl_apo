"""Join sealed mappings and quantify changes by validation dialogue."""

import re

import numpy as np

from .inputs import ARMS, HERE, LOGS, OUT, ORDINALS, aligned_rows, digest, freeze, plan_seal, read, require, validated_facts, oracle
from ..stage2b2_analysis.analyze import records

N = len(ORDINALS)
LABELS = ("Absent", "Included", "Partial", "Contradicted", "Uncertain")
TYPES = {
    "T": "time", "N": "name", "A": "action", "S": "attitude", "D": "decision",
    "R": "request", "M": "concrete_detail", "B": "background", "G": "reason",
}


def weights(n):
    if n == 0:
        return np.empty((1, 0))
    draws = np.random.default_rng(35).multinomial(n, np.full(n, 1 / n), size=10000)
    return np.vstack([np.ones((1, n)), draws])


def evaluate_stats(draws, columns):
    matrix = np.column_stack(list(columns.values()))
    result = draws @ matrix
    return dict(zip(columns, result.T, strict=True))


def ratio(x, y):
    return np.divide(x, y, out=np.full_like(x, np.nan, dtype=float), where=y > 0)


def interval(values):
    sampled = values[1:]
    valid = sampled[np.isfinite(sampled)]
    return {
        "value": float(values[0]) if np.isfinite(values[0]) else None,
        "ci": np.quantile(valid, [.025, .975]).tolist() if valid.size else None,
        "valid_draws": int(valid.size),
    }


def counts(column):
    return dict(zip(LABELS, np.bincount(column, minlength=len(LABELS)).astype(int).tolist(), strict=True))


def per_dialogue(dialogue, mask):
    return np.bincount(dialogue, weights=mask, minlength=N)


def score_columns(ids, summaries):
    saved = read(oracle.HERE / "results.json")
    expected = read(oracle.OUT / "artifact_hashes.json")["scores.jsonl"]
    require(digest(oracle.OUT / "scores.jsonl") == expected, "Oracle score seal changed")
    cols = {}
    for name, (folder, arm) in ARMS.items():
        rows = records(folder / "scores.jsonl", arm, ids)
        array = np.asarray([[rows[id_][k] for k in ("words", "rouge1_f1")] for id_ in ids])
        require(np.array_equal(array[:, 0], [len(s.split()) for s in summaries[name].values()])
                and np.allclose(array.mean(axis=0),
                                [saved["metrics"][name][k] for k in ("words", "rouge1_f1")],
                                rtol=0, atol=1e-12), f"Stored score / length mismatch for {name}")
        cols[name] = array.T
    return cols


def load_data():
    mapping_seal = read(OUT / "mapping_seal.json")
    type_seal = read(OUT / "type_seal.json")
    anchor_seal = read(OUT / "anchor_review_seal.json")
    ids, _, facts, facts_seal = validated_facts()
    for seal in (mapping_seal, type_seal):
        require(seal["plan"] == plan_seal() and all(
            seal[f"{k}_sha256"] == facts_seal[f"{k}_sha256"] for k in ("facts", "sample")
        ), "Sealed plan or inventory differs")
    for path, expected in [
        (OUT / "mapped.json", mapping_seal["mapped_sha256"]),
        (OUT / "mapped_quote_audit.json", mapping_seal["mapped_quote_audit_sha256"]),
        (OUT / "qwen_types/labels.json", type_seal["labels_sha256"]),
        (OUT / "qwen_anchor_review/labels.json", anchor_seal["labels_sha256"]),
        (OUT / "sonnet/usage.json", mapping_seal["usage_sha256"]),
        (OUT / "qwen_types/usage.json", type_seal["usage_sha256"]),
        (OUT / "qwen_anchor_review/usage.json", anchor_seal["usage_sha256"]),
    ]:
        require(digest(path) == expected, "Sealed mapping or type file differs")
    require(all(anchor_seal[k] == type_seal[k] for k in ("facts_sha256", "sample_sha256"))
            and anchor_seal["initial_labels_sha256"] == type_seal["labels_sha256"]
            and anchor_seal["review_prompt_sha256"] == digest(HERE / "anchor_review_prompt.txt"),
            "Anchor validation provenance differs")
    summaries, hashes = aligned_rows(ids)
    require(hashes == mapping_seal["generation_sha256"], "Generation provenance differs")

    # Only join the preexisting reference labels once both blind stages are sealed.
    reference_source = LOGS / "stage2a_full_labels"
    require(read(reference_source / "inputs.json")["qwen_seal_sha256"]
            == digest(LOGS / "stage2a_full_qwen/qwen_seal.json"), "Reference inventory differs")
    ref_path = reference_source / "labels.json"
    original_refs = read(ref_path)
    original_types = read(OUT / "qwen_anchor_review/labels.json")
    mapped = read(OUT / "mapped.json")
    quote = read(OUT / "mapped_quote_audit.json")
    require(list(mapped) == list(quote) == list(ARMS), "Arm order differs")
    entries = [(n, f["id"]) for n, group in facts.items() for f in group]
    for group in [original_refs, original_types, *mapped.values()]:
        require(list(group) == list(ORDINALS) and all(
            list(group[n]) == [fact["id"] for fact in facts[n]] for n in ORDINALS
        ), "Reference, mapped or typed fact inventory differs")

    def labels(group):
        return np.asarray([LABELS.index(group[n][f]) for n, f in entries])

    dialogue = np.asarray([int(n) - 1 for n, _ in entries])
    types = [original_types[n][f] for n, f in entries]
    coded = {display: np.asarray([code in t["codes"] for t in types]) for code, display in TYPES.items()}
    codes = {display: coded[display] for display in TYPES.values()}
    codes["qwen_emphasis"] = coded["time"] | coded["name"] | coded["action"]
    codes["claude_broad_factual"] = codes["qwen_emphasis"] | coded["concrete_detail"] | coded["decision"]
    codes["qwen_other"] = ~codes["qwen_emphasis"]
    codes["claude_other"] = ~codes["claude_broad_factual"]
    codes["attitude_or_reason"] = coded["attitude"] | coded["reason"]
    invalid = {}
    for arm, records in quote.items():
        per_row = {n: {i["id"] for i in row["quote_issues"]} for n, row in records.items()}
        invalid[arm] = np.asarray([f in per_row[n] for n, f in entries])
    return (dialogue, entries, types, codes, labels(original_refs),
            {arm: labels(group) for arm, group in mapped.items()}, invalid,
            summaries, score_columns(ids, summaries), digest(ref_path))


def retained(values, mode):
    return values <= 2 if mode in {"partial_0", "partial_1"} else values <= 1


def present(values, mode):
    return (values == 1) | ((values == 2) & (mode == "partial_1"))


def information_metrics(stats, side):
    hits = stats[f"tp_{side}"]
    inc = stats[f"included_{side}"]
    ref = stats["reference"]
    return {
        "precision": ratio(hits, inc), "recall": ratio(hits, ref), "f1": ratio(2 * hits, inc + ref),
        "reference_facts_per_dialogue": ratio(hits, stats["n"]),
        "reference_facts_per_20_words": 20 * ratio(hits, stats[f"words_{side}"]),
        "included_facts_per_dialogue": ratio(inc, stats["n"]),
        "nonreference_facts_per_dialogue": ratio(inc - hits, stats["n"]),
    }


def pearson(stats):
    count = stats["n"]
    x, y = stats["len_delta"], stats["rouge_delta"]
    xx = np.maximum(count * stats["len_delta_sq"] - x * x, 0)
    yy = np.maximum(count * stats["rouge_delta_sq"] - y * y, 0)
    return ratio(count * stats["len_rouge_product"] - x * y, np.sqrt(xx * yy))


def eligibility(ref, target, control, quote_bad, mode):
    valid = retained(ref, mode) & retained(target, mode) & retained(control, mode)
    if mode == "quote_clear":
        valid &= ~quote_bad
    return valid, present(ref, mode), present(target, mode), present(control, mode)


def transition_counts(dialogue, valid, ref, target, control):
    add = valid & target & ~control
    loss = valid & ~target & control
    return {
        "reference_add": per_dialogue(dialogue, add & ref),
        "reference_loss": per_dialogue(dialogue, loss & ref),
        "nonreference_add": per_dialogue(dialogue, add & ~ref),
        "nonreference_loss": per_dialogue(dialogue, loss & ~ref),
        "reference_add_opportunity": per_dialogue(dialogue, valid & ref & ~control),
        "reference_loss_opportunity": per_dialogue(dialogue, valid & ref & control),
        "nonreference_add_opportunity": per_dialogue(dialogue, valid & ~ref & ~control),
        "nonreference_loss_opportunity": per_dialogue(dialogue, valid & ~ref & control),
    }


def comparison(dialogue, ref, target, control, quote_bad, t_score, c_score, subset, mode, draws):
    valid, gold, t, c = eligibility(ref, target, control, quote_bad, mode)

    def group(mask):
        return per_dialogue(dialogue, mask & valid)

    delta_w, delta_r = t_score - c_score
    columns = {
        "n": np.ones(N), "eligible": group(np.ones_like(gold)), "reference": group(gold),
        "words_t": t_score[0], "words_c": c_score[0], "len_delta": delta_w,
        "rouge_delta": delta_r, "len_delta_sq": delta_w ** 2, "rouge_delta_sq": delta_r ** 2,
        "len_rouge_product": delta_w * delta_r, "tp_t": group(gold & t), "tp_c": group(gold & c),
        "included_t": group(t), "included_c": group(c),
        **transition_counts(dialogue, valid, gold, t, c),
    }
    event = {
        "reference_loss": columns["reference_loss"] > 0,
        "nonreference_add": columns["nonreference_add"] > 0,
    }
    columns["same_dialogue"] = event["reference_loss"] & event["nonreference_add"]
    for name, indicator in event.items():
        columns[f"any_{name}"] = indicator
    s = evaluate_stats(draws, {k: v[subset] for k, v in columns.items()})
    out = {
        "dialogues": int(subset.sum()), "eligible_facts": int(s["eligible"][0]),
        "excluded_facts": int(subset[dialogue].sum() - s["eligible"][0]),
        "eligible_reference_included": int(s["reference"][0]),
        "eligible_reference_absent": int(s["eligible"][0] - s["reference"][0]),
        "words_delta": interval(ratio(s["len_delta"], s["n"])),
        "rouge1_delta": interval(ratio(s["rouge_delta"], s["n"])),
        "word_vs_rouge1_pearson": interval(pearson(s)),
        "exact_same_length": int((subset & (delta_w == 0)).sum()),
        "longer": int((subset & (delta_w > 0)).sum()),
    }
    tm, cm = information_metrics(s, "t"), information_metrics(s, "c")
    out["information"] = {
        k: {"target": interval(tm[k]), "control": interval(cm[k]), "delta": interval(tm[k] - cm[k])}
        for k in tm
    }
    out["transitions"] = {}
    for group_name, denominator in [("reference", s["reference"]),
                                    ("nonreference", s["eligible"] - s["reference"])]:
        added, lost = s[group_name + "_add"], s[group_name + "_loss"]
        for action in ("add", "loss"):
            key = f"{group_name}_{action}"
            chance = s[f"{key}_opportunity"]
            out["transitions"][key] = {
                "count": int(s[key][0]), "opportunity": int(chance[0]),
                "per_opportunity": interval(ratio(s[key], chance)),
                "per_eligible_reference_class": interval(ratio(s[key], denominator)),
            }
        out["transitions"][group_name + "_net"] = {
            "count": int(added[0] - lost[0]), "per_eligible_reference_class": interval(ratio(added - lost, denominator)),
        }
    out["dialogue_events"] = {
        key: {"count": int(s[key][0]), "rate": interval(ratio(s[key], s["n"]))}
        for key in ("same_dialogue", "any_reference_loss", "any_nonreference_add")
    }
    return out


def arms_summary(dialogue, ref, generated, scores, draws):
    out = {}
    for arm, arm_labels in generated.items():
        valid, gold, target, _ = eligibility(ref, arm_labels, arm_labels, False, "strict")
        def group(mask):
            return per_dialogue(dialogue, mask & valid)
        w, r = scores[arm]
        s = evaluate_stats(draws, {"n": np.ones(N), "words_t": w, "rouge": r,
                                  "tp_t": group(gold & target), "included_t": group(target),
                                  "reference": group(gold), "eligible": group(np.ones_like(gold))})
        out[arm] = {"labels": counts(arm_labels), "eligible": int(s["eligible"][0]),
                    "eligible_reference_included": int(s["reference"][0]),
                    "words": interval(ratio(s["words_t"], s["n"])),
                    "rouge1": interval(ratio(s["rouge"], s["n"])),
                    **{k: interval(v) for k, v in information_metrics(s, "t").items()}}
    return out


def type_rates(dialogue, ref, target, control, groups, draws):
    valid, gold, t, c = eligibility(ref, target, control, False, "strict")
    columns = {}
    for label, typed in groups.items():
        for ref_group, selected in [("reference_included", gold), ("reference_absent", ~gold)]:
            mask = valid & typed & selected
            name = (label, ref_group)
            for field, submask in [
                ("eligible", mask), ("t", mask & t), ("c", mask & c), ("add", mask & t & ~c),
                ("lost", mask & ~t & c),
            ]:
                columns[name, field] = per_dialogue(dialogue, submask)
    s = evaluate_stats(draws, columns)
    out, deltas = {}, {}
    for label in groups:
        out[label], deltas[label] = {}, {}
        for ref_group in ("reference_included", "reference_absent"):
            name = (label, ref_group)
            n, t, c, add, lost = [s[name, field] for field in ("eligible", "t", "c", "add", "lost")]
            t_rate, c_rate = ratio(t, n), ratio(c, n)
            deltas[label][ref_group] = t_rate - c_rate
            out[label][ref_group] = {
                "n": int(n[0]), "dialogues": int((columns[name, "eligible"] > 0).sum()),
                "target_count": int(t[0]), "control_count": int(c[0]), "added": int(add[0]), "lost": int(lost[0]),
                "target_rate": interval(t_rate), "control_rate": interval(c_rate),
                "delta": interval(deltas[label][ref_group]),
            }
    interactions = {
        emphasis: {k: interval(deltas[emphasis][k] - deltas[other][k])
                   for k in ("reference_included", "reference_absent")}
        for emphasis, other in [("qwen_emphasis", "qwen_other"), ("claude_broad_factual", "claude_other")]
    }
    return {"rates": out, "emphasis_delta_minus_other_delta": interactions}


def lex(text):
    return " " + " ".join(re.findall(r"[^\W_]+", text.casefold())) + " "


def expression_inventory(entries, types, summaries):
    normalized = {arm: {n: lex(s) for n, s in rows.items()} for arm, rows in summaries.items()}
    return {
        typename: [
            (i, {arm: lex(anchor) in by_n[n] for arm, by_n in normalized.items()})
            for i, ((n, _), typed) in enumerate(zip(entries, types, strict=True))
            for anchor in dict.fromkeys(typed[typename]) if lex(anchor).strip()
        ] for typename in ("times", "names")
    }


def expression_rates(dialogue, ref, expressions, target, control, draws):
    out = {}
    for typename, records in expressions.items():
        columns = {}
        for label, code in [("reference_included_fact", 1), ("reference_absent_fact", 0)]:
            selected = [(dialogue[i], present[target], present[control]) for i, present in records if ref[i] == code]
            by_dialogue = np.zeros((N, 3))
            for n, t, c in selected:
                by_dialogue[n] += (1, t, c)
            for k, values in zip(("n", "t", "c"), by_dialogue.T, strict=True):
                columns[label, k] = values
        s = evaluate_stats(draws, columns)
        out[typename] = {}
        for label in ("reference_included_fact", "reference_absent_fact"):
            n, t, c = [s[label, k] for k in ("n", "t", "c")]
            out[typename][label] = {"n_expressions": int(n[0]), "target_hits": int(t[0]), "control_hits": int(c[0]),
                                    "target_rate": interval(ratio(t, n)), "control_rate": interval(ratio(c, n)),
                                    "delta": interval(ratio(t - c, n))}
    return out


def main():
    dialogue, entries, typ, groups, ref, gen, quote, summaries, scores, ref_hash = load_data()
    expressions = expression_inventory(entries, typ, summaries)
    pairs = [(f"{model} {target}", f"{model} {control}") for model in ("Claude", "Qwen")
             for target, control in ("ED", "CD", "EC")]
    pairs += [(arm, "base") for arm in ARMS if arm != "base"]
    all_rows = np.ones(N, dtype=bool)
    full = weights(N)
    contrasts = {}
    for t, c in pairs:
        args = (dialogue, ref, gen[t], gen[c], quote[t] | quote[c], scores[t], scores[c])
        contrast = {
            "main": comparison(*args, all_rows, "strict", full),
            "sensitivity": {mode: comparison(*args, all_rows, mode, full)
                            for mode in ("partial_0", "partial_1", "quote_clear")},
            "types": type_rates(dialogue, ref, gen[t], gen[c], groups, full),
            "expressions": expression_rates(dialogue, ref, expressions, t, c, full),
        }
        for tolerance in (3, 5):
            subset = abs(scores[t][0] - scores[c][0]) <= tolerance
            contrast[f"length_gap_le_{tolerance}"] = comparison(*args, subset, "strict", weights(int(subset.sum())))
        contrasts[f"{t} - {c}"] = contrast
    out = {
        "design": {"seed": 35, "bootstrap_draws": 10000, "interval": .95, "dialogues": N,
                   "summaries": N * len(ARMS), "facts": len(ref), "length_gap_words": [3, 5],
                   "reference_labels_sha256": ref_hash, "plan": plan_seal(),
                   "anchor_review_sha256": digest(OUT / "anchor_review_seal.json")},
        "inventory": {"reference_labels": counts(ref),
                      "quote_issues_in_facts": {arm: int(bad.sum()) for arm, bad in quote.items()},
                      "facts_by_type": {label: int(mask.sum()) for label, mask in groups.items()}},
        "arms": arms_summary(dialogue, ref, gen, scores, full), "contrasts": contrasts,
    }
    freeze(HERE / "results.json", out)
    print("분석 집계 저장 완료", flush=True)


if __name__ == "__main__":
    main()
