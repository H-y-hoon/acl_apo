# H8 (hypothesis ledger): is part of the judge loop's gain selection noise (winner's curse)?
# Re-scores every candidate of the two judge loops (spec 10.46 judge from P0, spec 10.52 judge with 5 examples) on the
# dev 100 dialogues, which no loop has used. Same judge (Sonnet 4.6, temperature 0, same rubric).
# Compares the in-loop train judge score with the fresh dev judge score: step winners vs the other candidates, and
# best-of-k for k = 1..3 within a step. Dev ROUGE-1 is recorded for reference. Design card: jiyul-poc-repro/design_cards/H8.md
import itertools
import json
import os
import statistics
import sys
from types import SimpleNamespace

from experiments import cdroot
from experiments.jiyul.fewshot_baseline import OUT as FS_OUT, with_examples
from experiments.jiyul.hyp_h13 import paired_boot
from experiments.jiyul.metamorphic_loop import Loop
from experiments.jiyul.run import load_samsum_train_dev_test

LOOP = "data/experiments/jiyul/metamorphic_loop"
OUT = "data/experiments/jiyul/hyp/H8_winners_curse"
RUNS = {"judge": False, "judge_fs": True}  # run -> uses the 5 examples


def boot_mean(x):
    lo, hi = paired_boot(x, [0.0] * len(x))
    return [statistics.mean(x), lo, hi]


def main():
    cdroot()
    debug = "--debug" in sys.argv
    _, dev, _ = load_samsum_train_dev_test(42)
    dev = dev[:5] if debug else dev
    ex = [SimpleNamespace(**e) for e in json.load(open(f"{FS_OUT}/summary.json"))["examples"]]
    result = {}
    for run, fs in RUNS.items():
        out = f"{OUT}/{run}" + ("_debug" if debug else "")
        os.makedirs(out, exist_ok=True)
        loop = Loop("judge", None, dev, out)
        if fs:
            loop.fewshot, loop.wrap = True, (lambda p: with_examples(p, ex))
        hist = json.load(open(f"{LOOP}/{run}/history.json"))
        cands, j_in_step = [], {}
        for h in hist[: 4 if debug else None]:
            j = j_in_step.get(h["step"], 0)
            j_in_step[h["step"]] = j + 1
            pid = f"s{h['step']}c{j}" if h["step"] else "s0c0"
            rows, js, info = loop.evaluate(pid, h["prompt"])
            rouge = statistics.mean(loop.rouge.score(loop.refs[r["i"]], r["summary"])["rouge1"].fmeasure for r in rows)
            cands.append({"pid": pid, "step": h["step"], "accepted": h["accepted"], "train_judge": h["info"]["judge"],
                          "dev_judge": js, "dev_rouge1": rouge, "dev_words": info["words"]})
            print(run, pid, round(h["info"]["judge"], 4), round(js, 4), flush=True)
        steps = {}
        for c in cands[1:]:
            steps.setdefault(c["step"], []).append(c)
        win, rest = [], []
        for cs in steps.values():
            best = max(cs, key=lambda c: c["train_judge"])
            win.append(best["train_judge"] - best["dev_judge"])
            rest += [c["train_judge"] - c["dev_judge"] for c in cs if c is not best]
        best_of = {}
        for k in (1, 2, 3):
            gaps = []
            for cs in steps.values():
                for sub in itertools.combinations(cs, k):
                    b = max(sub, key=lambda c: c["train_judge"])
                    gaps.append(b["train_judge"] - b["dev_judge"])
            best_of[k] = statistics.mean(gaps)
        start = cands[0]
        acc = [c for c in cands if c["accepted"]]
        result[run] = {"winner_gap": boot_mean(win), "other_gap": boot_mean(rest), "start_gap": start["train_judge"] - start["dev_judge"],
                       "best_of_k_gap": best_of,
                       "accepted_chain": [{k: c[k] for k in ("pid", "train_judge", "dev_judge", "dev_rouge1", "dev_words")} for c in acc],
                       "candidates": cands}
        print(run, json.dumps({k: v for k, v in result[run].items() if k != "candidates"}, indent=1), flush=True)
    json.dump(result, open(f"{OUT}/summary{'_debug' if debug else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
