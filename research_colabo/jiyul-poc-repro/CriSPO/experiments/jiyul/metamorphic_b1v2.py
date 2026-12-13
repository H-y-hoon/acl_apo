# Pilot revision after spec 10.43 (design doc 9.4): B1 v2 widens the changed facts to plain numbers and changes up to
# two facts per dialogue (one perturbation each), because B1 was the only relation that beat the shorter-is-better
# baseline in the length-matched paired test, but covered only 44 of 200 dialogues. Same 13 prompts, same model,
# train 200; original summaries are reused from the pilot cache. Reports the length-matched paired accuracy too.
#   ../.venv/bin/python -m experiments.jiyul.metamorphic_b1v2
import itertools
import json
import re
import statistics

from openai import OpenAI

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_pilot as M
from experiments.jiyul.run import load_samsum_train_dev_test

NUM_RE = re.compile(r"(?<![\d:.$£€])\b(\d{1,4})\b(?![:.,]\d)")
OUT = M.OUT + "/b1v2"


def find_facts2(text):
    """Pilot facts plus plain numbers that are not part of a clock time."""
    facts = M.find_facts(text)
    times = [f[2] for f in facts if f[0] == "time"]
    for m in NUM_RE.finditer(text):
        if not any(a <= m.start() < b for a, b in times):
            facts.append(("number", int(m.group(1)), m.span()))
    return facts


def plans2(dialogue):
    """Up to two (kind, old, new) changes, the first occurrence of each distinct (kind, value), earliest first."""
    facts = sorted(find_facts2(dialogue), key=lambda f: f[2][0])
    out, seen = [], set()
    for kind, old, _ in facts:
        if (kind, old) in seen:
            continue
        seen.add((kind, old))
        present = {f[1] for f in facts if f[0] == kind}
        if kind == "number":
            new = next(old + k for k in (2, 3, 4, 5) if old + k not in present)
        elif kind == "time":
            new = next(((old[0] + k) % 12, old[1]) for k in (2, 3, 4, 5) if ((old[0] + k) % 12, old[1]) not in present)
        else:
            n = 7 if kind == "day" else 12
            new = next((old + k) % n for k in (2, 3, 4, 5) if (old + k) % n not in present)
        out.append((kind, old, new))
        if len(out) == 2:
            break
    return out


def apply2(dialogue, plan):
    kind, old, new = plan
    if kind != "number":
        return M.apply_fact(dialogue, plan)
    out, last = [], 0
    for k, v, (a, b) in sorted(find_facts2(dialogue), key=lambda f: f[2][0]):
        if k == "number" and v == old:
            out.append(dialogue[last:a] + str(new))
            last = b
    return "".join(out) + dialogue[last:]


def values2(summary, kind):
    if kind != "number":
        return M.values_in_summary(summary, kind)
    t = summary.lower()
    vals = {int(m.group(1)) for m in NUM_RE.finditer(summary)}
    return vals | {n for w, n in M.WORD_NUM.items() if re.search(rf"\b{w}\b", t)}


def judge2(summary, plan):
    kind, old, new = plan
    vals = values2(summary, kind)
    return "violated" if old in vals else "reflected" if new in vals else "missing"


def main():
    cdroot()
    import os
    os.makedirs(OUT, exist_ok=True)
    train, _, _ = load_samsum_train_dev_test(42)
    D = [e.x for e in train]
    prompts = json.load(open(f"{M.OUT}/prompts.json"))
    plans = [plans2(d) for d in D]
    jobs = [(f"{k}|b2v_{j}|{i}", pr, apply2(d, pl)) for k, pr in prompts.items() for i, d in enumerate(D) for j, pl in enumerate(plans[i])]
    cache_path = f"{OUT}/generations.jsonl"
    cache = {}
    if os.path.exists(cache_path):
        for line in open(cache_path):
            r = json.loads(line)
            cache[r["key"]] = r["text"]
    M.generate(OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600), jobs, cache, cache_path)
    rows = {(r["prompt"], r["i"]): r for r in json.load(open(f"{M.OUT}/rows.json"))}
    for (k, i), r in rows.items():
        outs = [judge2(M.extract(cache[f"{k}|b2v_{j}|{i}"]), pl) for j, pl in enumerate(plans[i])]
        if outs:
            r["b1v2"] = statistics.mean(o == "reflected" for o in outs)
            r["b1v2_outcomes"] = outs
            r["b1v2_in_gold"] = statistics.mean(pl[1] in values2(train[i].y, pl[0]) for pl in plans[i])
    real = [k for k in prompts if k.startswith("P")]
    res = {"coverage": sum(bool(p) for p in plans) / len(D), "n_perturbations": sum(len(p) for p in plans),
           "kinds": {kd: sum(pl[0] == kd for p in plans for pl in p) for kd in ["day", "time", "month", "number"]}}
    p0 = [r for (k, _), r in rows.items() if k == "P0" and "b1v2" in r]
    res["P0_outcomes"] = {o: statistics.mean(x == o for r in p0 for x in r["b1v2_outcomes"]) for o in ["reflected", "violated", "missing"]}
    res["fact_in_gold"] = statistics.mean(r["b1v2_in_gold"] for r in p0)
    table = {}
    for k in prompts:
        rs = [rows[(k, i)] for i in range(len(D))]
        b = [0.0 if r["filter_fail"] else r["b1v2"] for r in rs if "b1v2" in r]
        a1 = [0.0 if r["filter_fail"] else 1 - r["a1_change"] for r in rs if "a1_change" in r]
        table[k] = {"b1v2": statistics.mean(r["b1v2"] for r in rs if "b1v2" in r), "b1v2_filter": statistics.mean(b),
                    "min_a1_b1v2_filter": min(statistics.mean(a1), statistics.mean(b)),
                    "train_rouge1": statistics.mean(r["rouge1"] for r in rs), "words": statistics.mean(r["words"] for r in rs)}
    res["table"] = table
    y = [table[k]["train_rouge1"] for k in real]
    res["spearman"] = {c: M.spearman([table[k][c] for k in real], y) for c in ["b1v2", "b1v2_filter", "min_a1_b1v2_filter", "words"]}
    res["caught_b1v2_filter"] = {x: table[x]["b1v2_filter"] < min(table[k]["b1v2_filter"] for k in real) for x in prompts if x.startswith("X")}
    # length-matched paired accuracy (same dialogue, two real prompts, summaries within 1.2x length, both >= 5 words)
    acc = {}
    for name, f in [("b1v2", lambda r: r.get("b1v2")), ("shorter", lambda r: -r["words"]), ("judge", lambda r: r["judge"]), ("consensus", lambda r: r["consensus"])]:
        for tol in [1.2, None]:
            win = tot = 0
            for i in range(len(D)):
                for a, b in itertools.combinations(real, 2):
                    ra, rb = rows[(a, i)], rows[(b, i)]
                    if ra["words"] < 5 or rb["words"] < 5 or (tol and max(ra["words"], rb["words"]) > tol * min(ra["words"], rb["words"])):
                        continue
                    sa, sb = f(ra), f(rb)
                    if sa is None or sb is None or sa == sb or ra["rouge1"] == rb["rouge1"]:
                        continue
                    tot += 1
                    win += (sa > sb) == (ra["rouge1"] > rb["rouge1"])
            acc[f"{name}_len{tol}"] = {"acc": win / tot if tot else None, "pairs": tot}
    res["paired"] = acc
    json.dump(res, open(f"{OUT}/summary.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
