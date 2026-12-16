"""Recompute structural metrics from the saved 2-A responses, without model calls."""

import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from stage2a_pilot.decompose import normalize_review_content

LOGS = HERE.parents[1] / "logs"
METHODS = ("stage2a_pilot", "stage2a_event", "stage2a_twopass")
PAIRS = [(2, 7, 8), (4, 1, 2), (5, 3, 4), (5, 5, 6), (7, 1, 2),
         (7, 2, 3), (7, 5, 6), (9, 5, 6), (13, 3, 4), (16, 6, 7)]


def read_facts(path):
    response = json.loads(path.read_bytes())
    choice, = response["choices"]
    assert choice["finish_reason"] == "stop"
    content, _, _ = normalize_review_content(choice["message"]["content"])
    return json.loads(content)["facts"]


def measure(method, samples):
    counts = []
    events = cited = multiple = both = 0
    for sample in samples:
        n = sample["number"]
        lines = sample["dialogue"].splitlines()
        facts = read_facts(LOGS / method / "responses" / f"{n:02d}.body")
        counts.append(len(facts))
        events += len({fact["event_id"] for fact in facts if "event_id" in fact})
        sources = []
        for fact in facts:
            turns = {item["turn"] for item in fact["evidence"]
                     if 1 <= item["turn"] <= len(lines) and item["quote"].strip()
                     and item["quote"] in lines[item["turn"] - 1]}
            sources.append(turns)
            multiple += len(turns) > 1
        cited += len(set().union(*sources))
        for number, a, b in PAIRS:
            if n == number:
                both += any({a, b} <= turns for turns in sources)
    return dict(facts=sum(counts), median=median(counts), events=events or None,
                cited_turns=cited, multi_turn_facts=multiple, jointly_cited_pairs=both)


def main():
    data = [(LOGS / method / "sample.json").read_bytes() for method in METHODS]
    assert len(set(data)) == 1
    samples = json.loads(data[0])["samples"]
    assert [s["number"] for s in samples] == list(range(1, 21))
    summary = {method: measure(method, samples) for method in METHODS}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
