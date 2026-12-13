# H19 post-hoc measurement (design card change line, 2026-12-10, fixed before results): each arm's accepted chain
# (start + every accepted prompt) is summarized by the 8B on dev 100 and re-scored with the same judge (Sonnet 4.6,
# T=0, same rubric; Loop.evaluate as in hyp_h8.py). Per step: dev judge, discuss share, "will" share, mean words,
# Density, dev ROUGE-1 (reference); the NLI arm also gets the dev MiniCheck score. The loops themselves are unchanged.
import hashlib
import json
import os
import re
import statistics
import sys

from experiments import cdroot
from experiments.jiyul.hyp_h16 import DISCUSS
from experiments.jiyul.hyp_h19 import ARMS, OUT as H19, density
from experiments.jiyul.metamorphic_loop import OUT as LOOP, Loop
from experiments.jiyul.run import load_samsum_train_dev_test

WILL = re.compile(r"\bwill\b", re.I)


def main():
    debug = "--debug" in sys.argv
    cdroot()
    _, dev, _ = load_samsum_train_dev_test(42)
    dev = dev[:5] if debug else dev
    out = f"{H19}/chain" + ("_debug" if debug else "")
    os.makedirs(out, exist_ok=True)
    loop = Loop("judge", None, dev, out)  # target None: no length gate, every prompt is judged
    nli = None
    result = {}
    for arm, run in ARMS.items():
        hist = json.load(open(f"{LOOP}/{run}" + ("_debug" if debug else "") + "/history.json"))
        chain = []
        for h in hist:
            if not h["accepted"]:
                continue
            pid = hashlib.sha256(h["prompt"].encode()).hexdigest()[:12]  # identical prompts (the shared start) share outputs
            rows, js, info = loop.evaluate(pid, h["prompt"])
            S = [r["summary"] for r in rows]
            c = {"step": h["step"], "train_signal": h["score"], "train_words": h["info"]["words"], "dev_judge": js,
                 "dev_words": info["words"], "dev_discuss": statistics.mean(bool(DISCUSS.search(s)) for s in S),
                 "dev_will": statistics.mean(bool(WILL.search(s)) for s in S),
                 "dev_density": statistics.mean(d for d in (density(e.x, s) for e, s in zip(dev, S)) if d is not None),
                 "dev_rouge1": statistics.mean(loop.rouge.score(e.y, s)["rouge1"].fmeasure for e, s in zip(dev, S))}
            if arm == "nli":
                if nli is None:
                    from experiments.jiyul.nli_minicheck import MiniCheck
                    nli = MiniCheck()
                c["dev_nli"] = statistics.mean(x["nli"] for x in nli.score([(e.x, s) for e, s in zip(dev, S)]))
            chain.append(c)
            print(arm, json.dumps(c), flush=True)
        result[arm] = chain
    json.dump(result, open(f"{out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
