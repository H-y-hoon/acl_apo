"""Compute paired dialogue-level contrasts for one edit per critic."""

from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from rouge_score.rouge_scorer import RougeScorer

from analysis.stage1_echo import run as echo


HERE = Path(__file__).resolve().parent
LOGS = HERE.parents[1] / "logs"
BASE = LOGS / "stage1_echo"
EDIT = LOGS / "stage2b2_edit"
METRICS = ("rouge1_f1", "rouge1_precision", "rouge1_recall", "rouge2_f1", "rougeL_f1",
           "words", "copy_rate", "output_tokens")


def records(path, arm, ids):
    rows = [r for r in map(json.loads, path.read_bytes().splitlines()) if r["condition"] == arm]
    assert len(rows) == len(ids) and {r["id"] for r in rows} == set(ids)
    return {r["id"]: r for r in rows}


def evaluate(folder, arm, examples, ids, refs, scorer):
    instruction = "" if folder == BASE else json.loads((folder / "instructions.json").read_bytes())[arm]
    outputs = records(folder / "generations.jsonl", arm, ids)
    scores = records(folder / "scores.jsonl", arm, ids)
    summary_only = re.compile(r"\s*<summary>.*?</summary>\s*", re.S)
    invalid = dict(empty=0, format_issue=0, truncated=0, dialogue_repeated=0)
    values, generated = [], []
    normalize = echo.fixed3.normalize_whitespace
    for key in ids:
        record = outputs[key]
        dialogue, reference = refs[key]
        raw = record["raw_output"] or ""
        assert echo.fixed3.extract_summary(raw) == record["summary"]
        messages = echo.messages_for(dialogue, examples)["B"]
        if instruction:
            suffix = "\n\n" + echo.OUTPUT_CONSTRAINT
            content = messages[0]["content"]
            assert content.endswith(suffix)
            messages[0]["content"] = content[:-len(suffix)] + "\n\n" + instruction + suffix
        assert record["prompt_sha256"] == echo.request_digest(messages)
        gold = echo.fixed3.metric_row(scorer, record, dialogue, reference)
        assert all(abs(gold[k] - scores[key][k]) < 1e-10 for k in METRICS)
        invalid["empty"] += int(not record["summary"].strip())
        invalid["format_issue"] += int(not summary_only.fullmatch(raw) or raw.count("<summary>") != 1
                                       or raw.count("</summary>") != 1)
        invalid["truncated"] += int(record["finish_reason"] == "length")
        invalid["dialogue_repeated"] += int(normalize(dialogue) in normalize(raw))
        values.append([gold[k] for k in METRICS])
        generated.append(record["summary"])
    return dict(**invalid, **dict(zip(METRICS, np.mean(values, axis=0).tolist()))), np.array(values), generated


def main():
    ids = json.loads((BASE / "validation_ids.json").read_bytes())
    assert len(set(ids)) == len(ids) == 300
    hashes = {}
    for folder in (BASE, EDIT):
        data = (folder / "generations.jsonl").read_bytes()
        assert len(data.splitlines()) == 900
        hashes[folder.name] = sha256(data).hexdigest()
        assert hashes[folder.name] == json.loads((folder / "generation_frozen.json").read_bytes())["sha256"]
    assert ids == json.loads((EDIT / "validation_ids.json").read_bytes())
    assert json.loads((BASE / "llama_settings.json").read_bytes()) == json.loads((EDIT / "llama_settings.json").read_bytes())
    from analysis.stage21_importance.run import read_fixed_examples

    examples = [{"x": e["dialogue"], "y": e["human_summary"]} for e in read_fixed_examples()]
    refs = {r["id"]: (r["dialogue"], r["summary"]) for r in
            echo.fixed3.samsum_rows("validation.csv", ["id", "dialogue", "summary"]) if r["id"] in ids}
    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    metrics, data, summaries = {}, {}, {}
    for k in ("base", "A", "B", "C"):
        folder, arm = (BASE, "B") if k == "base" else (EDIT, k)
        metrics[k], data[k], summaries[k] = evaluate(folder, arm, examples, ids, refs, scorer)
    rng = np.random.default_rng(35)
    draws = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=10000)
    differences = {}
    for a, b in [("A", "base"), ("B", "base"), ("C", "base"), ("B", "A"), ("C", "A"), ("C", "B")]:
        dif = data[a] - data[b]
        ci = np.quantile((draws @ dif) / len(ids), [.025, .975], axis=0).T
        r = dif[:, 0]
        differences[f"{a}-{b}"] = dict(win=int(sum(r > 1e-12)), loss=int(sum(r < -1e-12)),
                                         tie=int(sum(abs(r) <= 1e-12)),
                                         identical=sum(x == y for x, y in zip(summaries[a], summaries[b])),
                                         metrics={k: dict(mean=m, ci=ci[i].tolist())
                                                  for i, (k, m) in enumerate(zip(METRICS, dif.mean(axis=0).tolist()))})
    (HERE / "results.json").write_text(json.dumps(dict(hashes=hashes, metrics=metrics, contrasts=differences),
                                                  indent=2) + "\n")


if __name__ == "__main__":
    main()
