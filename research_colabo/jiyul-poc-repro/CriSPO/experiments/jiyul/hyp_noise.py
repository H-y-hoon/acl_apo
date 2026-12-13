# Noise floor for the hypothesis loop: the same prompt re-run 3 times on the 8B (temperature 0, vLLM batching makes
# outputs differ slightly). Any difference smaller than this spread is reported as "판정 불가".
# Prompts: P0 and P0 + the 5 gold examples. Splits: test 500 and dev 100. 8B only, no Claude calls.
import json
import os
import statistics
from types import SimpleNamespace

from openai import OpenAI

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_pilot as M
from experiments.jiyul.fewshot_baseline import OUT as FS_OUT, with_examples
from experiments.jiyul.hyp_common import HYP, paired_boot, record
from experiments.jiyul.hyp_h13 import run_test
from experiments.jiyul.run import load_samsum_train_dev_test

OUT = f"{HYP}/noise_floor"
REPS = 3


def main():
    cdroot()
    os.makedirs(OUT, exist_ok=True)
    _, dev, test = load_samsum_train_dev_test(42)
    ex = [SimpleNamespace(**e) for e in json.load(open(f"{FS_OUT}/summary.json"))["examples"]]
    p0 = json.load(open(f"{M.OUT}/prompts.json"))["P0"]
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
    out = {}
    for pname, prompt in {"P0": p0, "P0_ex5": with_examples(p0, ex)}.items():
        for split, data in {"test": test, "dev": dev}.items():
            runs = [[r["rouge1"] for r in run_test(task, prompt, data, f"{OUT}/{pname}_{split}_r{k}.json")] for k in range(REPS)]
            means = [statistics.mean(r) for r in runs]
            diffs = [(i, j, means[i] - means[j], paired_boot(runs[i], runs[j])) for i in range(REPS) for j in range(i + 1, REPS)]
            changed = statistics.mean(sum(a != b for a, b in zip(runs[0], runs[k])) / len(data) for k in range(1, REPS))
            out[f"{pname}_{split}"] = {"means": means, "max_spread": max(means) - min(means), "pair_diffs": diffs,
                                       "share_items_changed": changed}
            record("noise", pname, split, {"rouge1_runs": means, "max_spread": max(means) - min(means),
                                           "share_items_changed": changed})
            print(pname, split, json.dumps(out[f"{pname}_{split}"]), flush=True)
    json.dump(out, open(f"{OUT}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
