"""Prepare the approved validation summaries without opening reference labels."""

from collections import defaultdict
from hashlib import sha256
import sys
from pathlib import Path

sys.dont_write_bytecode = True

from ..stage2b1_mapping import run as mapping
from ..stage2b2_oracle_e import analyze as oracle

HERE = Path(__file__).resolve().parent
OUT = mapping.ROOT / "logs/feedback_generalization"
LOGS = OUT.parent
read = mapping.audit.read_json
freeze = mapping.audit.freeze_json
require = mapping.rubric.require
digest = mapping.rubric.file_hash
ORDINALS = mapping.ORDINALS
ARMS = {**oracle.CONDITIONS, "Claude E": (oracle.OUT, "Claude E"), "Qwen E": (oracle.OUT, "Qwen E")}


def validated_facts():
    source = LOGS / "stage2a_full_qwen"
    seal = read(source / "qwen_seal.json")
    for name in ("sample", "facts"):
        require(digest(source / f"{name}.json") == seal[f"{name}_sha256"], f"{name} seal changed")
    samples = read(source / "sample.json")["samples"]
    facts = read(source / "facts.json")
    ids = read(LOGS / "stage1_echo/validation_ids.json")
    require(len(ids) == len(set(ids)) == 300 and [s["id"] for s in samples] == ids
            and [s["number"] for s in samples] == list(range(1, 301)), "Validation IDs changed")
    require(list(facts) == list(ORDINALS) and sum(map(len, facts.values())) == 4014
            and all(len({f["id"] for f in group}) == len(group)
                    and all(set(f) == {"id", "statement"} and f["statement"] for f in group)
                    for group in facts.values()), "Fact inventory changed")
    return ids, samples, facts, seal


def aligned_rows(ids):
    expected = read(oracle.HERE / "results.json")["hashes"]
    wanted = defaultdict(set)
    for folder, arm in ARMS.values():
        wanted[folder].add(arm)
    rows = {}
    for folder, arms in wanted.items():
        require(read(folder / "validation_ids.json") == ids, "Generation IDs changed")
        raw = (folder / "generations.jsonl").read_bytes()
        lines = raw.splitlines()
        current = sha256(raw).hexdigest()
        require(current == expected[folder.name]
                and read(folder / "generation_frozen.json") == {"n": len(lines), "sha256": current},
                f"Generation seal changed for {folder.name}")
        selected = {arm: {} for arm in arms}
        for line in lines:
            row = mapping.rubric.load_json(line)
            if row["condition"] in arms:
                items = selected[row["condition"]]
                require(row["id"] not in items and isinstance(row["summary"], str)
                        and row["summary"].strip(), "Empty or duplicate generation")
                items[row["id"]] = row["summary"]
        for arm, items in selected.items():
            require(list(items) == ids, f"Generation ID order changed for {arm}")
            rows[folder, arm] = dict(zip(ORDINALS, items.values(), strict=True))
    return {name: rows[source] for name, source in ARMS.items()}, expected


def plan_seal():
    return {name: digest(HERE / name) for name in ("계획.md", "types_prompt.txt")}
