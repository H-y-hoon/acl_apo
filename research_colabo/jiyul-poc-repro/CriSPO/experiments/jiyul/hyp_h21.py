# H21 (hypothesis ledger): is the best label-free prompt (guide_len20) on par with the 5 gold examples (ex5) on
# style-neutral measures? No new 8B generation: reuses the test 500 outputs of ex5 (noise_floor r0), guide_len20 (H18),
# len20 (H16) and P0 (noise_floor r0).
# Measures per item: ROUGE-1, fact_incl and speaker_incl (hyp_h12.content), fact_acc (symmetric: values2 on both the
# summary and the dialogue, ledger definition of spec 10.59), BERTScore F1 (hyp_h21_bertscore.py, .venv-vllm), and a
# pairwise judge (Sonnet 4.6, T=0, both orders; agreeing orders give the winner, else tie; no gold summary shown).
# Length control: per-item differences regressed on the word-count difference, intercept with a bootstrap 95% interval.
# Design card: jiyul-poc-repro/design_cards/H21.md
#   ../.venv/bin/python -m experiments.jiyul.hyp_h21 [--debug]
import argparse
import json
import os
import random
import re
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor

from rouge_score.rouge_scorer import RougeScorer

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_b1v2 as B
from experiments.jiyul.hyp_common import HYP, paired_boot, record
from experiments.jiyul.hyp_h12 import content
from experiments.jiyul.metamorphic_loop import anth
from experiments.jiyul.run import load_samsum_train_dev_test

OUT = f"{HYP}/H21_style_neutral_parity"
FILES = {"ex5": f"{HYP}/noise_floor/P0_ex5_test_r0.json", "guide_len20": f"{HYP}/H18_guide_len20/test_guide_len20.json",
         "len20": f"{HYP}/H16_annotator_guide/test_len20.json", "P0": f"{HYP}/noise_floor/P0_test_r0.json"}
PAIRS = [("guide_len20", "ex5"), ("len20", "ex5"), ("guide_len20", "len20")]  # first is the main pair
KINDS = ["number", "day", "time", "month"]
METRICS = ["rouge1", "fact_incl", "fact_acc", "speaker_incl", "bertscore"]
VLLM_PY = "../.venv-vllm/bin/python"
JUDGE = """Here is a chat dialogue and two summaries of it.

<dialogue>
{d}
</dialogue>

<summary_A>{a}</summary_A>

<summary_B>{b}</summary_B>

Which summary captures the important content of the dialogue more accurately and completely? Ignore style and wording; judge only the content (facts, people, outcomes) and its correctness.
Give a one-sentence reason, then the answer: A, B, or tie.
<reason>...</reason>
<answer>A|B|tie</answer>"""


def fact_acc(dialogue, summary):
    vals = {(k, v) for k in KINDS for v in B.values2(summary, k)}
    if not vals:
        return None
    facts = {(k, v) for k in KINDS for v in B.values2(dialogue, k)}
    return len(vals & facts) / len(vals)


def ols_boot(d, w, reps=5000):
    """Intercept of d ~ a + b*w and its bootstrap 95% interval."""
    def icpt(idx):
        dd, ww = [d[i] for i in idx], [w[i] for i in idx]
        mw, md = statistics.mean(ww), statistics.mean(dd)
        vw = sum((x - mw) ** 2 for x in ww)
        b = sum((x - mw) * (y - md) for x, y in zip(ww, dd)) / vw if vw else 0.0
        return md - b * mw
    rng = random.Random(42)
    n = len(d)
    bs = sorted(icpt([rng.randrange(n) for _ in range(n)]) for _ in range(reps))
    return icpt(range(n)), [bs[int(0.025 * reps)], bs[int(0.975 * reps)]]


def mean_boot(x, reps=5000):
    rng = random.Random(42)
    n = len(x)
    bs = sorted(statistics.mean(x[rng.randrange(n)] for _ in range(n)) for _ in range(reps))
    return statistics.mean(x), [bs[int(0.025 * reps)], bs[int(0.975 * reps)]]


def judge_pairs(claude, test, preds, out):
    """{(first, second): [{"win": 1/0.5/0, "votes": [...], "reasons": [...]}, ...]}, cached per call."""
    path = f"{out}/judge_calls.jsonl"
    done = {}
    if os.path.exists(path):
        for line in open(path):
            x = json.loads(line)
            done[(x["a"], x["b"], x["i"])] = x
    todo = [(a, b, i) for p, q in PAIRS for i in range(len(test)) for a, b in [(p, q), (q, p)] if (a, b, i) not in done]

    def one(t):
        a, b, i = t
        m = claude.messages.create(model=C.META_MODEL, max_tokens=500, extra_body={"temperature": 0}, messages=[{"role": "user", "content":
            JUDGE.format(d=test[i].x, a=preds[a][i], b=preds[b][i])}])
        text = "".join(x.text for x in m.content if x.type == "text")
        ans = re.search(r"<answer>\s*(A|B|tie)\s*</answer>", text, re.I)
        reason = re.search(r"<reason>(.*?)</reason>", text, re.S)
        return {"a": a, "b": b, "i": i, "answer": ans.group(1).upper().replace("TIE", "tie") if ans else "tie",
                "parsed": bool(ans), "reason": reason.group(1).strip() if reason else text[-300:]}
    with ThreadPoolExecutor(8) as pool, open(path, "a") as f:
        for x in pool.map(one, todo):
            done[(x["a"], x["b"], x["i"])] = x
            f.write(json.dumps(x) + "\n")
    res = {}
    for p, q in PAIRS:
        rows = []
        for i in range(len(test)):
            x, y = done[(p, q, i)], done[(q, p, i)]
            v1 = {"A": p, "B": q}.get(x["answer"], "tie")  # winner name in each order
            v2 = {"A": q, "B": p}.get(y["answer"], "tie")
            win = 1.0 if v1 == v2 == p else 0.0 if v1 == v2 == q else 0.5
            rows.append({"win": win, "votes": [v1, v2], "reasons": [x["reason"], y["reason"]],
                         "unparsed": (not x["parsed"]) + (not y["parsed"])})
        res[(p, q)] = rows
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    cdroot()
    out = OUT + ("_debug" if a.debug else "")
    os.makedirs(out, exist_ok=True)
    _, _, test = load_samsum_train_dev_test(42)
    test = test[:6] if a.debug else test
    res = {k: json.load(open(p))[:len(test)] for k, p in FILES.items()}
    preds = {k: [r["pred"] for r in rs] for k, rs in res.items()}

    # BERTScore in .venv-vllm on this session's MIG instance
    bs_path = f"{out}/bertscore.json"
    if not os.path.exists(bs_path):
        json.dump({k: {"cands": preds[k], "refs": [e.y for e in test]} for k in FILES}, open(f"{out}/bertscore_in.json", "w"))
        env = os.environ | {"PYTHONPATH": os.path.abspath("../.bertscore_pkgs"), "CUDA_VISIBLE_DEVICES": "MIG-ef8d9521-b326-530f-bf9a-10290a7a51fb"}
        subprocess.run([VLLM_PY, "experiments/jiyul/hyp_h21_bertscore.py", f"{out}/bertscore_in.json", bs_path], env=env, check=True)
    bert = json.load(open(bs_path))

    scorer = RougeScorer(["rouge1"], use_stemmer=True)
    items = {}
    for k, rs in res.items():
        items[k] = []
        for i, (e, r) in enumerate(zip(test, rs)):
            c = content(e.x, e.y, r["pred"], scorer)
            items[k].append({"rouge1": r["rouge1"], "words": r["words"], "fact_incl": c["fact_incl"], "speaker_incl": c["speaker_incl"],
                             "fact_acc": fact_acc(e.x, r["pred"]), "bertscore": bert[k][i]})
    summary = {"conditions": {}, "pairs": {}}
    for k, m in items.items():
        summary["conditions"][k] = {key: statistics.mean(v) if (v := [x[key] for x in m if x[key] is not None]) else None for key in METRICS + ["words"]}
        summary["conditions"][k] |= {f"n_{key}": sum(x[key] is not None for x in m) for key in ["fact_incl", "fact_acc"]}
        print(k, json.dumps(summary["conditions"][k]), flush=True)

    judged = judge_pairs(anth(), test, preds, out)
    for p, q in PAIRS:
        s = {}
        for key in METRICS:
            idx = [i for i in range(len(test)) if items[p][i][key] is not None and items[q][i][key] is not None]
            if len(idx) < 2:
                s[key] = None
                continue
            d =[items[p][i][key] - items[q][i][key] for i in idx]
            w = [items[p][i]["words"] - items[q][i]["words"] for i in idx]
            raw = statistics.mean(d)
            s[key] = {"raw": raw, "raw_ci95": list(paired_boot([items[p][i][key] for i in idx], [items[q][i][key] for i in idx])),
                      "len_adj": None, "len_adj_ci95": None, "n": len(idx)}
            s[key]["len_adj"], s[key]["len_adj_ci95"] = ols_boot(d, w)
        win = [r["win"] for r in judged[(p, q)]]
        w = [items[p][i]["words"] - items[q][i]["words"] for i in range(len(test))]
        near = [win[i] for i in range(len(test)) if abs(w[i]) <= 2]
        s["judge"] = {"win_rate": mean_boot(win), "len_adj_win_rate": ols_boot(win, w),
                      "win_rate_within_2_words": mean_boot(near) if near else None, "n_within_2_words": len(near),
                      "first_wins": sum(x == 1 for x in win), "second_wins": sum(x == 0 for x in win), "ties": sum(x == 0.5 for x in win),
                      "order_disagreements": sum(r["votes"][0] != r["votes"][1] for r in judged[(p, q)]),
                      "unparsed": sum(r["unparsed"] for r in judged[(p, q)]), "mean_word_diff": statistics.mean(w)}
        summary["pairs"][f"{p}-{q}"] = s
        print(f"{p}-{q}", json.dumps(s), flush=True)
        if not a.debug:
            record("H21", f"{p}-{q}", "test", {key: s[key]["raw"] for key in METRICS} | {f"{key}_len_adj": s[key]["len_adj"] for key in METRICS}
                   | {"judge_win_rate": s["judge"]["win_rate"][0], "judge_len_adj_win_rate": s["judge"]["len_adj_win_rate"][0]},
                   {f"{key}_len_adj": s[key]["len_adj_ci95"] for key in METRICS} | {"judge_win_rate": s["judge"]["win_rate"][1],
                    "judge_len_adj_win_rate": s["judge"]["len_adj_win_rate"][1]}, note=f"first = {p}, reused outputs")
    if not a.debug:
        for k, s in summary["conditions"].items():
            record("H21", k, "test", s, note="reused outputs")
    # reading: 5 items where the main-pair judge picked each side (both orders agreeing)
    main = judged[PAIRS[0]]
    rng = random.Random(42)
    summary["reading"] = {}
    for side, val in [("ex5", 0.0), ("guide_len20", 1.0)]:
        idx = [i for i, r in enumerate(main) if r["win"] == val]
        summary["reading"][side] = [{"i": i, "dialogue": test[i].x, "guide_len20": preds["guide_len20"][i], "ex5": preds["ex5"][i],
                                     "reasons": main[i]["reasons"]} for i in sorted(rng.sample(idx, min(5, len(idx))))]
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
