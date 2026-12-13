# Ratio experiment figure (2026-11-06 사용자 요청): per step, the mean over that step's 3 new candidates on train,
# smoothed with a trailing moving average and drawn as plain lines. One figure per measure, the four ROUGE weights overlaid.
#   .venv/bin/python assets/make_ratio_lines.py
import json
import statistics

import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = "CriSPO/data/experiments/jiyul/compare"
RUNS = {  # weight -> (run dir, color, marker, label)
    0.3: (f"{ROOT}/poc_keep_jr_concise_lines_zerarca_rw0.3_nostop_50steps_seed42", "#e8a33d", "^", "ROUGE 비중 0.3"),
    0.5: (f"{ROOT}/poc_keep_jr_concise_lines_zerarca_seed42", "#9b7fc7", "D", "ROUGE 비중 0.5 (기준)"),
    0.7: (f"{ROOT}/poc_keep_jr_concise_lines_zerarca_rw0.7_nostop_50steps_seed42", "#5fa36a", "s", "ROUGE 비중 0.7"),
    1.0: (f"{ROOT}/poc_keep_jr_concise_lines_zerarca_rw1_nostop_50steps_seed42", "#4a78b5", "o", "ROUGE 비중 1.0"),
}
STEPS = 50

font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 13})


def per_step(w, path):
    """Per step: the candidates' train ROUGE-1 and raw judge. Step 0 is the initial prompt alone."""
    out = []
    for s in json.load(open(f"{path}/summary.json"))["selection"][: STEPS + 1]:
        r = [c["rouge1"] for c in s["candidates"]]
        # the baseline predates raw-judge logging; undo 0.5 * judge + 0.5 * 2.5 * ROUGE-1
        j = [c["judge_raw"] for c in s["candidates"]] if w != 0.5 else [2 * c["judge"] - 2.5 * c["rouge1"] for c in s["candidates"]]
        out.append((r, j))
    # the current prompt's test ROUGE-1 per step, from experiments.jiyul.test_current (logging only, never selects)
    for t, e in enumerate(json.load(open(f"{path}/test-current.json"))[: STEPS + 1]):
        out[t] = out[t] + ([e["test"]["rouge"]["rouge1"]],)
    # and its test BERTScore F1, from experiments.jiyul.bertscore_current (roberta-large, rescaled)
    for t, e in enumerate(json.load(open(f"{path}/bertscore-current.json"))["current"][: STEPS + 1]):
        out[t] = out[t] + ([e["bertscore_f1"]],)
    return out


data = {w: per_step(w, p) for w, (p, *_) in RUNS.items()}
SMOOTH = 5  # steps in the trailing moving average: a step's mean over 3 candidates is noisy (2026-11-06 사용자 요청: 깔끔한 선)
panels = [("rouge", "train ROUGE-1", 0, "(a) 후보 프롬프트의 train ROUGE-1 (정량)"),
          ("judge", "train judge", 1, "(b) 후보 프롬프트의 train judge 점수 (정성)"),
          ("test", "test ROUGE-1", 2, "(c) 현재 프롬프트의 test ROUGE-1 (공식 지표)"),
          ("bertscore", "test BERTScore F1", 3, "(d) 현재 프롬프트의 test BERTScore F1 (정량, roberta-large, 기준선 보정)")]
for name, ylabel, k, caption in panels:  # one large figure per measure
    fig, ax = plt.subplots(figsize=(11, 7))
    for w, (_, color, marker, label) in RUNS.items():
        mean = [statistics.mean(d[k]) for d in data[w]]
        smooth = [statistics.mean(mean[max(0, t - SMOOTH + 1): t + 1]) for t in range(len(mean))]
        ax.plot(range(len(smooth)), smooth, color=color, lw=2.8, label=label)
    ax.set_xlabel("# steps", fontsize=18)
    ax.set_ylabel(ylabel, fontsize=18)
    ax.tick_params(labelsize=16)
    ax.set_xlim(0, STEPS)
    ax.grid(axis="y", color="#e1e0d9", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=16, frameon=False)
    how = "스텝마다 현재 프롬프트 하나, test 500개" if k >= 2 else "스텝마다 후보 3개의 평균"
    ax.text(0.5, -0.33, f"{caption}\n{how}, {SMOOTH}스텝 이동평균. 비중마다 실행 한 번", transform=ax.transAxes, ha="center", va="top", fontsize=16)
    out = f"assets/ratio_lines_{name}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(out)
