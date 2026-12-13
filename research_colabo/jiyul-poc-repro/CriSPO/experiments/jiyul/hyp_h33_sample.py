"""H33: blind fabrication reading of candidates the nli gate alone rejected in the H30 loop (design_cards/H33.md).

Builds a blinded sample from cached dev generations (no LLM calls):
40 random dev dialogues x 5 conditions -> 200 items, shuffled, split into 4 reader files of 50.
The condition key is written separately and must not be shown to readers.
Run from CriSPO/: ../.venv/bin/python -m experiments.jiyul.hyp_h33_sample
"""
import json, os, random, re, sys

from experiments.jiyul.hyp_common import HYP
from experiments.jiyul.hyp_h26 import dev300

LOOP = f"{HYP}/H30_loop/dev"
OUT = f"{HYP}/H33_read"
PIDS = ["h30plain", "h30s3c0", "h30s3c2", "h30s5c2", "h30s6c1"]
N_DLG, N_READERS = 40, 4
if "--h34" in sys.argv:  # H34 2단계 판독 (design_cards/H34.md): plain, H30 최종, H34 최종을 같은 대화 40개에서
    OUT, PIDS, N_READERS = f"{HYP}/H34_read", ["h30plain", "h30s6c1", "h34s15c0"], 3


def load(name, field):
    out = {}
    for loop in [LOOP, f"{HYP}/H34_loop/dev"]:
        if os.path.exists(f"{loop}/{name}.jsonl"):
            out.update({r["key"]: r.get(field) for r in map(json.loads, open(f"{loop}/{name}.jsonl"))})
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    dev, ids = dev300()
    gen, nli = load("generations", "text"), load("nli", "nli")
    pick = random.Random(33).sample(range(len(ids)), N_DLG)
    items = []
    for i in pick:
        for pid in PIDS:
            text = gen[f"{pid}|{ids[i]}"]
            m = re.search(r"<summary>(.*?)</summary>", text, re.S)
            items.append({"dialogue": dev[i].x, "summary": (m.group(1) if m else text).strip(),
                          "pid": pid, "sid": ids[i], "nli": nli.get(f"{pid}|{ids[i]}")})
    random.Random(34).shuffle(items)
    key = []
    for n, it in enumerate(items):
        code = f"R{n:03d}"
        key.append({"code": code, "pid": it["pid"], "sid": it["sid"], "nli": it["nli"]})
        it["code"] = code
    for r in range(N_READERS):
        part = items[r::N_READERS]
        with open(f"{OUT}/reader{r}.md", "w") as f:
            for it in part:
                f.write(f"## {it['code']}\n\n### Dialogue\n{it['dialogue']}\n\n### Summary\n{it['summary']}\n\n")
    json.dump(key, open(f"{OUT}/key.json", "w"), indent=1)
    print(len(items), "items ->", OUT)


if __name__ == "__main__":
    main()
