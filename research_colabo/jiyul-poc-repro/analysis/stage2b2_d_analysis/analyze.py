"""Verify no-feedback control and score its paired contrasts on the frozen validation set."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from rouge_score.rouge_scorer import RougeScorer

from analysis.stage2b2_analysis.analyze import BASE, EDIT, LOGS, METRICS, echo, evaluate
from analysis.stage21_importance.run import read_fixed_examples


HERE = Path(__file__).resolve().parent
CONTROL = LOGS / "stage2b2_d"


def read(path):
    return json.loads(path.read_bytes())


def check_optimizer(examples):
    prior = read(EDIT / "optimizer/requests.json")
    new = read(CONTROL / "optimizer/requests.json")
    assert set(prior) == {"A", "C"} and set(new) == {"D"}
    d = new["D"]
    assert set(d) == {"model", "max_tokens", "temperature", "thinking", "messages", "system"}
    assert d["model"] == "claude-sonnet-4-6" and d["max_tokens"] == 512
    assert d["thinking"] == {"type": "disabled"} and d["temperature"] == 1.0
    assert len(d["messages"]) == 1 and d["messages"][0]["role"] == "user"
    actual = json.loads(d["messages"][0]["content"])
    assert actual["demonstrations"] == examples
    samples = read(EDIT / "train/sample.json")["samples"]
    generated = read(EDIT / "train/summaries.json")
    assert len(samples) == len(generated) == 32
    assert actual["practice_records"] == [
        {"dialogue": s["dialogue"], "generated_summary": generated[f"{s['number']:03d}"]}
        for s in samples]
    for request in prior.values():
        assert all(request[k] == d[k] for k in ("model", "max_tokens", "temperature", "thinking"))
        payload = json.loads(request["messages"][0]["content"])
        recommendations = [r.pop("recommendation", None) for r in payload["practice_records"]]
        assert sum(bool(item) for item in recommendations) == 3 and payload == actual


def main():
    ids = read(BASE / "validation_ids.json")
    assert len(ids) == len(set(ids)) == 300
    hashes = {}
    for folder, count in ((BASE, 900), (EDIT, 900), (CONTROL, 300)):
        assert read(folder / "validation_ids.json") == ids
        settings = read(folder / "llama_settings.json")
        assert settings.pop("conditions") == (["D"] if folder == CONTROL else ["A", "B", "C"])
        assert settings == {"url": echo.LLAMA_URL, **echo.LLAMA_SETTINGS}
        raw = (folder / "generations.jsonl").read_bytes()
        assert len(raw.splitlines()) == count
        hashes[folder.name] = sha256(raw).hexdigest()
        assert read(folder / "generation_frozen.json") == {"n": count, "sha256": hashes[folder.name]}
    examples = read_fixed_examples()
    check_optimizer(examples)
    shots = [{"x": e["dialogue"], "y": e["human_summary"]} for e in examples]
    refs = {r["id"]: (r["dialogue"], r["summary"]) for r in
            echo.fixed3.samsum_rows("validation.csv", ["id", "dialogue", "summary"]) if r["id"] in ids}
    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    metrics, data, summaries = {}, {}, {}
    for key, folder, arm in [("base", BASE, "B"), ("A", EDIT, "A"), ("B", EDIT, "B"),
                             ("C", EDIT, "C"), ("D", CONTROL, "D")]:
        metrics[key], data[key], summaries[key] = evaluate(folder, arm, shots, ids, refs, scorer)
    old = read(HERE.parent / "stage2b2_analysis/results.json")
    assert all(metrics[k] == v for k, v in old["metrics"].items())
    draws = np.random.default_rng(35).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=10000)
    contrasts = {}
    for a, b in [("C", "D"), ("D", "base"), ("D", "A"), ("D", "B")]:
        delta = data[a] - data[b]
        ci = np.quantile(draws @ delta / len(ids), [.025, .975], axis=0).T
        r1 = delta[:, 0]
        contrasts[f"{a}-{b}"] = dict(
            win=int(sum(r1 > 1e-12)), loss=int(sum(r1 < -1e-12)), tie=int(sum(abs(r1) <= 1e-12)),
            identical=sum(x == y for x, y in zip(summaries[a], summaries[b], strict=True)),
            metrics={k: dict(mean=m, ci=ci[i].tolist())
                     for i, (k, m) in enumerate(zip(METRICS, delta.mean(axis=0).tolist()))})
    out = dict(hashes=hashes, metrics=metrics, contrasts=contrasts)
    (HERE / "results.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
