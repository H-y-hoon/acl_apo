# Ratio experiment figure (spec 10.28): how each ROUGE weight's run moves over 50 steps.
# Run after the three runs finish:  .venv/bin/python assets/make_ratio_figures.py
# The combined selection score means something different at each weight, so every panel uses raw measures.
import csv
import glob
import json
import math
import os
import statistics

import matplotlib.pyplot as plt
from matplotlib import font_manager
from rouge_score.rouge_scorer import RougeScorer

ROOT = "CriSPO/data/experiments/jiyul/compare"
BASE = f"{ROOT}/poc_keep_jr_concise_lines_zerarca_seed42"  # w = 0.5: the 100-step run, first 50 steps
RUNS = {0.3: f"{ROOT}/poc_keep_jr_concise_lines_zerarca_rw0.3_nostop_50steps_seed42",
        0.5: BASE,
        0.7: f"{ROOT}/poc_keep_jr_concise_lines_zerarca_rw0.7_nostop_50steps_seed42",
        1.0: f"{ROOT}/poc_keep_jr_concise_lines_zerarca_rw1_nostop_50steps_seed42"}
COLOR = {0.3: "#86b6ef", 0.5: "#3987e5", 0.7: "#1c5cab", 1.0: "#0d366b"}  # ordinal blue ramp, light = less ROUGE
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#898781", "#e1e0d9", "#fcfcfb"
STEPS = 50

font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 10, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})


def replay(path, w):
    """
    A run still going has no summary.json yet: replay keep_current selection from the step CSVs (max combined
    score, a candidate wins a tie), over the steps whose next step has started. Matches the baseline's recorded
    selection exactly. Raw judge = (combined - w * 2.5 * ROUGE-1) / (1 - w); at w = 1 it is not recoverable.
    """
    csv.field_size_limit(10**9)
    scorer = RougeScorer(["rouge1"], use_stemmer=True)

    def ev(f):
        rows = list(csv.DictReader(open(f)))
        r = statistics.mean(scorer.score(x["y"], x["prediction"])["rouge1"].fmeasure for x in rows)
        c = statistics.mean(float(x["score"]) for x in rows)
        return c, r

    cur, sel, t = ev(f"{path}/step-000/train-prompt-001.csv"), [], 1
    sel.append(cur)
    while os.path.isdir(f"{path}/step-{t + 1:03}") and t <= STEPS:
        cur = max([ev(f) for f in sorted(glob.glob(f"{path}/step-{t:03}/train-prompt-*.csv"))] + [cur], key=lambda c: c[0])
        sel.append(cur)
        t += 1
    judge = [(c - w * 2.5 * r) / (1 - w) for c, r in sel] if w < 1 else None
    return [r for _, r in sel], judge


def load(w, path):
    """Per step: the current prompt's train ROUGE-1 and raw judge; per dev evaluation: (step, dev score, test)."""
    if not os.path.exists(f"{path}/summary.json"):
        rouge, judge = replay(path, w)
        dev = [(e["step"], e["dev_score"], e["test"]) for e in json.load(open(f"{path}/dev_test.json")) if e["step"] < len(rouge)]
        return rouge, judge, sorted(dev, key=lambda d: d[0])
    sel = json.load(open(f"{path}/summary.json"))["selection"][: STEPS + 1]
    rouge = [s["chosen_rouge1"] for s in sel]
    if w == 0.5:  # this run predates raw-judge logging; undo 0.5 * judge + 0.5 * 2.5 * ROUGE-1
        judge = [2 * s["chosen_judge"] - 2.5 * s["chosen_rouge1"] for s in sel]
        dev = [(e["dev_step"] if e["dev_step"] % 5 == 0 else 5 * math.ceil(e["dev_step"] / 5), e["dev_score"], e["test"])
               for e in json.load(open(f"{path}/test-dev-first50.json"))]  # scored on dev at the next multiple of 5
    else:
        judge = [s["chosen_judge_raw"] for s in sel]
        dev = [(e["step"], e["dev_score"], e["test"]) for e in json.load(open(f"{path}/dev_test.json"))]
    return rouge, judge, sorted(dev, key=lambda d: d[0])


def best_so_far(dev, n):
    """For each step, the test numbers of the dev best up to then: the final pick if the run stopped there."""
    out, best, i = [], None, 0
    for t in range(n):
        while i < len(dev) and dev[i][0] <= t:
            if best is None or dev[i][1] > best[1]:
                best = dev[i]
            i += 1
        out.append(best[2])
    return out


data = {w: load(w, p) for w, p in RUNS.items()}
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, facecolor=SURFACE)
panels = [
    ("현재 프롬프트의 train ROUGE-1 (정량)", lambda r, j, d: r),
    ("현재 프롬프트의 train judge 점수 (정성)", lambda r, j, d: j),
    ("여기서 멈췄다면: dev 1등의 test ROUGE-1", lambda r, j, d: [x["rouge"]["rouge1"] for x in best_so_far(d, len(r))]),
    ("여기서 멈췄다면: dev 1등의 test 요약 길이 (단어)", lambda r, j, d: [x["words_mean"] for x in best_so_far(d, len(r))]),
]
partial = any(len(r) < STEPS + 1 for r, _, _ in data.values())
for ax, (title, f) in zip(axes.flat, panels):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ends = []
    for w, (r, j, d) in data.items():
        y = f(r, j, d)
        if y is None:  # raw judge at w = 1 in a run still going
            continue
        ax.step(range(len(y)), y, where="post", color=COLOR[w], lw=2)
        ends.append([y[-1], len(y) - 1, w])
    lo, hi = ax.get_ylim()
    ends.sort()
    for k in range(1, len(ends)):  # nudge end labels apart so close lines stay readable
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 0.045 * (hi - lo))
    for y_end, x_end, w in ends:
        ax.annotate(f"{w:g}", (x_end, y_end), xytext=(4, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, STEPS)
for ax in axes[1]:
    ax.set_xlabel("스텝")
for w, (r, j, d) in data.items():  # every dev-evaluated prompt's test, faint, behind the dev-best line
    axes[1][0].scatter([s for s, _, _ in d], [t["rouge"]["rouge1"] for _, _, t in d], s=10, color=COLOR[w], alpha=0.35, lw=0)
FLOOR = 0.27  # a few far-off prompts would squash the dev-best lines; they are counted in the note instead
hidden = sum(t["rouge"]["rouge1"] < FLOOR for _, _, d in data.values() for _, _, t in d)
axes[1][0].set_ylim(bottom=FLOOR)
handles = [plt.Line2D([], [], color=COLOR[w], lw=2) for w in RUNS]
fig.legend(handles, [f"ROUGE 비중 {w:g}" + (" (기준, 궤적 off 100스텝의 앞 50스텝)" if w == 0.5 else "") for w in RUNS],
           loc="upper center", ncol=4, frameon=False, fontsize=9)
fig.text(0.01, 0.005, "점: dev로 잰 프롬프트 각각의 test ROUGE-1. 선: 그 스텝까지 dev 1등의 값. 실행은 비중마다 한 번."
         + (f" {FLOOR} 아래 점 {hidden}개는 생략." if hidden else "")
         + (" 중간 결과: 진행 중인 실행은 끝난 스텝까지만, 비중 1.0의 judge는 실행이 끝나야 나옴." if partial else ""),
         fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.02, 1, 0.95))
out = "assets/ratio_curves_interim.png" if partial else "assets/ratio_curves.png"
fig.savefig(out, dpi=150, facecolor=SURFACE)
print(out)
