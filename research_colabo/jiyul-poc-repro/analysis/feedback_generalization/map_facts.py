"""Reuse baseline labels and run the Sonnet rubric once per unique input."""

import fcntl
from hashlib import sha256
import os

from .inputs import ARMS, HERE, LOGS, OUT, aligned_rows, digest, freeze, mapping, plan_seal, read, require, validated_facts


def main():
    os.umask(0o077)
    OUT.mkdir(mode=0o700, exist_ok=True)
    work = OUT / "sonnet"
    work.mkdir(mode=0o700, exist_ok=True)
    with (work / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(work)


def execute(work):
    ids, _, facts, source = validated_facts()
    summaries, hashes = aligned_rows(ids)
    base = LOGS / "stage2b1_mapping"
    inputs = read(base / "inputs.json")
    labels = read(base / "labels.json")
    base_quotes = read(base / "audit.json")
    base_requests = read(base / "requests.json")
    require(inputs["facts_sha256"] == source["facts_sha256"]
            and inputs["sample_sha256"] == source["sample_sha256"]
            and inputs["generations_sha256"] == hashes["stage1_echo"]
            and inputs["summaries_sha256"] == digest(base / "summaries.json")
            and inputs["requests_sha256"] == digest(base / "requests.json")
            and summaries["base"] == read(base / "summaries.json")
            and list(labels) == list(facts) == list(base_quotes), "Baseline mapping provenance differs")
    for n, group in facts.items():
        require(list(labels[n]) == [fact["id"] for fact in group]
                and set(labels[n].values()) <= mapping.rubric.LABELS
                and base_requests[n] == mapping.judge_request(group, summaries["base"][n]),
                "Baseline mapping IDs, labels, or request changed")
    first = {}
    uses = {}
    new_facts = {}
    new_summaries = {}
    for arm in ARMS:
        uses[arm] = {}
        for n, summary in summaries[arm].items():
            # Exact serialized fact list and raw extracted summary determine reuse.
            request = mapping.rubric.json_bytes({"facts": facts[n], "summary": summary})
            key = sha256(request).hexdigest()
            if arm == "base":
                require(key not in first or labels[n] == labels[first[key][2:]],
                        "Identical baseline request has inconsistent saved labels")
                first.setdefault(key, f"B:{n}")
            elif key not in first:
                u = f"{len(new_facts) + 1:04d}"
                first[key] = u
                new_facts[u] = facts[n]
                new_summaries[u] = summary
            uses[arm][n] = first[key]
    provenance = {
        "plan": plan_seal(), "sample_sha256": source["sample_sha256"],
        "facts_sha256": source["facts_sha256"], "generation_sha256": hashes,
        "baseline_labels_sha256": digest(base / "labels.json"),
        "baseline_audit_sha256": digest(base / "audit.json"),
        "request_uses_sha256": sha256(mapping.rubric.json_bytes(uses)).hexdigest(),
    }
    freeze(work / "request_uses.json", uses)
    if not (work / "labels.json").exists():
        mapping.audit.WORKERS = 24
        mapping.run_mapping(work, new_facts, new_summaries, provenance)
    fresh = read(work / "labels.json")
    require(list(fresh) == list(new_facts) and all(
        list(fresh[k]) == [fact["id"] for fact in new_facts[k]]
        and set(fresh[k].values()) <= mapping.rubric.LABELS for k in fresh),
        "Unique mapping is incomplete")
    require(read(work / "inputs.json") == {
        **provenance, "requests_sha256": digest(work / "requests.json"),
        "settings": mapping.rubric.SONNET_SETTINGS,
    }, "Unique mapping provenance differs")
    quotes = read(work / "audit.json")
    mapped = {}
    quote_audit = {}
    for arm, destinations in uses.items():
        mapped[arm] = {}
        quote_audit[arm] = {}
        for n, dest in destinations.items():
            mapped[arm][n] = labels[dest[2:]] if dest.startswith("B:") else fresh[dest]
            quote_audit[arm][n] = (base_quotes[dest[2:]] if dest.startswith("B:") else quotes[dest])
    freeze(OUT / "mapped.json", mapped)
    freeze(OUT / "mapped_quote_audit.json", quote_audit)
    freeze(OUT / "mapping_seal.json", {
        **provenance, "summaries": len(ARMS) * len(ids), "baseline": len(labels),
        "new_unique": len(fresh), "duplicate_requests_saved": (len(ARMS) - 1) * len(ids) - len(fresh),
        "mapped_sha256": digest(OUT / "mapped.json"), "mapped_quote_audit_sha256": digest(OUT / "mapped_quote_audit.json"),
        "usage_sha256": digest(work / "usage.json"),
    })


if __name__ == "__main__":
    main()
