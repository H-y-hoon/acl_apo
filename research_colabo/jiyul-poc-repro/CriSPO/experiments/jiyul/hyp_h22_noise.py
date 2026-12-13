# H22 noise check: the H22 baseline (guide_len20) was a reused H18 run, so both prompts are re-run here twice at the
# same time on the same server (r1, r2; order guide, copy, guide, copy). Reports each run's ROUGE-1, the same-round
# copy - guide difference with a paired bootstrap 95% interval, and the mean difference over the four runs.
#   TASK_URL=http://localhost:8003/v1 ../.venv/bin/python -m experiments.jiyul.hyp_h22_noise
import json
import os
import statistics

from openai import OpenAI

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul.hyp_common import HYP, paired_boot, record
from experiments.jiyul.hyp_h13 import run_test
from experiments.jiyul.hyp_h22 import COPY
from experiments.jiyul.run import load_samsum_train_dev_test

OUT = f"{HYP}/H22_copy_words/noise_check"
NOTE = "H22 noise check"


def main():
    cdroot()
    os.makedirs(OUT, exist_ok=True)
    _, _, test = load_samsum_train_dev_test(42)
    base = json.load(open(f"{HYP}/H18_guide_len20/prompts.json"))["guide_len20"]
    prompts = {"guide_len20": base, "guide_len20_copy": base + COPY}
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
    r1 = {}
    for r in ["r1", "r2"]:
        for k, p in prompts.items():
            r1[(k, r)] = [x["rouge1"] for x in run_test(task, p, test, f"{OUT}/test_{k}_{r}.json")]
    # earlier runs: guide_len20 from H18, copy from H22 (round r0)
    r1[("guide_len20", "r0")] = [x["rouge1"] for x in json.load(open(f"{HYP}/H18_guide_len20/test_guide_len20.json"))]
    r1[("guide_len20_copy", "r0")] = [x["rouge1"] for x in json.load(open(f"{HYP}/H22_copy_words/test_guide_len20_copy.json"))]
    summary = {"runs": {f"{k}_{r}": statistics.mean(v) for (k, r), v in r1.items()}, "same_round": {}}
    for r in ["r0", "r1", "r2"]:
        a, b = r1[("guide_len20_copy", r)], r1[("guide_len20", r)]
        summary["same_round"][r] = {"diff": statistics.mean(a) - statistics.mean(b), "ci95": list(paired_boot(a, b))}
    m = lambda k, rs: statistics.mean(statistics.mean(r1[(k, r)]) for r in rs)
    summary["mean_diff_r1_r2"] = m("guide_len20_copy", ["r1", "r2"]) - m("guide_len20", ["r1", "r2"])
    summary["mean_diff_r0_r1_r2"] = m("guide_len20_copy", ["r0", "r1", "r2"]) - m("guide_len20", ["r0", "r1", "r2"])
    # item-wise mean over r1, r2 for an interval on the pooled difference
    pool = lambda k: [statistics.mean(x) for x in zip(r1[(k, "r1")], r1[(k, "r2")])]
    summary["pooled_r1_r2_ci95"] = list(paired_boot(pool("guide_len20_copy"), pool("guide_len20")))
    summary["guide_spread_r0_r2"] = max(m("guide_len20", [r]) for r in ["r0", "r1", "r2"]) - min(m("guide_len20", [r]) for r in ["r0", "r1", "r2"])
    summary["copy_spread_r0_r2"] = max(m("guide_len20_copy", [r]) for r in ["r0", "r1", "r2"]) - min(m("guide_len20_copy", [r]) for r in ["r0", "r1", "r2"])
    print(json.dumps(summary, indent=1), flush=True)
    for r in ["r1", "r2"]:
        for k in prompts:
            ci = {"rouge1_copy_minus_guide_same_round": summary["same_round"][r]["ci95"]} if k == "guide_len20_copy" else {}
            record("H22", f"{k}_{r}", "test", {"rouge1": summary["runs"][f"{k}_{r}"]}, ci, note=NOTE)
    record("H22", "copy_minus_guide_pooled", "test", {k: v for k, v in summary.items() if k.startswith("mean_diff") or k.endswith("spread_r0_r2")},
           {"pooled_r1_r2": summary["pooled_r1_r2_ci95"]}, note=NOTE)
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
