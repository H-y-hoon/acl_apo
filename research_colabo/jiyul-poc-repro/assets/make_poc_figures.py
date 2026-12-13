# Redraws the PoC pipeline figure (poc_pipeline.png, shared by Jiyul) in the same layout and colors, with the
# settings added since highlighted in orange.
#   python assets/make_poc_figures.py   ->  assets/poc_pipeline_1st_share.png, assets/poc_pipeline_now.png
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, Polygon
from PIL import Image, ImageOps

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_B = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
REG, BOLD = FontProperties(fname=FONT), FontProperties(fname=FONT_B)

# colors sampled from poc_pipeline.png
TEXT, LINE = "#2B2F33", "#6A6C70"
PROMPT_FILL = "#F4F6F8"
PROC_FILL, PROC_EDGE = "#F9E8EE", "#DCC8CF"
META_BODY, META_HEAD = "#EEF2F5", "#DDE5EB"
GREEN = "#EBF5EF"
ADD, ADD_FILL = "#C2410C", "#FFF1E3"  # added settings

W = 1238
LEFT, RIGHT_COL = (110, 683), (445, 683)
GAP = 44


def px(n):  # font size in px -> points at dpi 100
    return n * 0.72


def text(ax, x, y, s, size=19, bold=False, color=TEXT, ha="left"):
    ax.text(x, y, s, fontproperties=BOLD if bold else REG, fontsize=px(size), color=color, ha=ha, va="center")


def rbox(ax, x, y, w, h, fill, edge, lw=1.6, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=10", fc=fill, ec=edge, lw=lw, ls=ls))


def arrow(ax, x0, y0, x1, y1, color=LINE, ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->,head_length=0.6,head_width=0.35", color=color, lw=1.6, ls=ls, shrinkA=0, shrinkB=0))


def item_height(items):
    h = 0
    for kind, _, _ in items:
        h += 42 if kind == "section" else 34
    return h


def draw_items(ax, x, y, items):
    for kind, s, added in items:
        color = ADD if added else TEXT
        if kind == "section":
            y += 10
            text(ax, x + 26, y + 14, s, 18, color=color)
            y += 32
        else:
            text(ax, x + 30, y + 17, "•", 16, color=color)
            text(ax, x + 56, y + 17, s, 18, color=color)
            y += 34


def proc_box(ax, x, y, w, title, items, fill=PROC_FILL, edge=PROC_EDGE, added=False, lw=1.6, ls="-"):
    h = 26 + 34 * len(title) + item_height(items) + 22
    rbox(ax, x, y, w, h, ADD_FILL if added else fill, ADD if added else edge, lw=2 if added else lw, ls=ls)
    for i, t in enumerate(title):
        text(ax, x + w / 2, y + 30 + 34 * i, t, 21, bold=True, color=ADD if added else TEXT, ha="center")
    draw_items(ax, x, y + 26 + 34 * len(title) - 4, items)
    return h


def meta_box(ax, x, y, w, title, items):
    h = 56 + 12 + item_height(items) + 24
    rbox(ax, x, y, w, h, META_BODY, LINE)
    ax.add_patch(FancyBboxPatch((x, y), w, 56, boxstyle="round,pad=0,rounding_size=10", fc=META_HEAD, ec=LINE, lw=1.6))
    ax.add_patch(plt.Rectangle((x + 0.8, y + 40), w - 1.6, 15.2, fc=META_HEAD, ec="none"))
    ax.plot([x, x + w], [y + 56, y + 56], color=LINE, lw=1.6)
    text(ax, x + w / 2, y + 28, title, 21, bold=True, ha="center")
    draw_items(ax, x, y + 56 + 4, items)
    return h


def figure(path, title, legend, spec):
    H = spec["height"]
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    text(ax, 108, 62, title, 27, bold=True)
    text(ax, 108, 100, legend, 16, color=ADD)

    x, w = RIGHT_COL
    cx = x + w / 2
    y = 130
    h = proc_box(ax, x, y, w, ["Current Prompt · 현재 프롬프트"], spec["prompt"], fill=PROMPT_FILL, edge=LINE)
    top_mid = y + h / 2
    for name in ["summary", "eval"]:
        arrow(ax, cx, y + h, cx, y + h + GAP)
        y += h + GAP
        h = proc_box(ax, x, y, w, spec[name][0], spec[name][1])
    arrow(ax, cx, y + h, cx, y + h + 24)

    # decision
    dy = y + h + 24
    dh, dw = 116, 416
    ax.add_patch(Polygon([(cx, dy), (cx + dw / 2, dy + dh / 2), (cx, dy + dh), (cx - dw / 2, dy + dh / 2)], fc=GREEN, ec=LINE, lw=1.6))
    text(ax, cx, dy + dh / 2, spec["decision"], 20, bold=True, color=ADD if spec["decision_added"] else TEXT, ha="center")

    # pass branch -> final box
    fx, fw = 888, 307
    ax.plot([cx + dw / 2, fx + fw / 2, fx + fw / 2], [dy + dh / 2, dy + dh / 2, dy + dh / 2 + 40], color=LINE, lw=1.6)
    text(ax, fx + fw / 2 + 18, dy + dh / 2 + 34, "예 (Pass)", 17)
    fy = dy + dh + 220
    arrow(ax, fx + fw / 2, dy + dh / 2 + 40, fx + fw / 2, fy)
    final_h = 26 + 34 * 2 + 40 * len(spec["final"]) + 18
    rbox(ax, fx, fy, fw, final_h, GREEN, LINE)
    text(ax, fx + fw / 2, fy + 34, "최종 최적화", 21, bold=True, ha="center")
    text(ax, fx + fw / 2, fy + 68, "프롬프트", 21, bold=True, ha="center")
    for i, (s, added) in enumerate(spec["final"]):
        text(ax, fx + fw / 2, fy + 112 + 40 * i, s, 16, color=ADD if added else TEXT, ha="center")

    # fail branch -> left column
    lx, lw_ = LEFT
    lcx = lx + lw_ / 2
    ax.plot([cx, cx, lcx + 1], [dy + dh, dy + dh + 54, dy + dh + 54], color=LINE, lw=1.6)
    text(ax, cx - 168, dy + dh + 28, "아니요 (Fail)", 17)
    y = dy + dh + 54 + 56
    arrow(ax, lcx, dy + dh + 54, lcx, y)
    h = meta_box(ax, lx, y, lw_, "Root Cause Analysis Meta-Prompt", spec["rca_meta"])
    arrow(ax, lcx, y + h, lcx, y + h + GAP)
    y += h + GAP
    rca_y = y
    h = proc_box(ax, lx, y, lw_, ["Failure Root Cause Analysis : 실패 원인 분석"], spec["rca"])
    rca_h = h
    arrow(ax, lcx, y + h, lcx, y + h + GAP)
    y += h + GAP
    sg_meta_y = y
    h = meta_box(ax, lx, y, lw_, "Solution Generation Meta-Prompt", spec["sg_meta"])
    sg_meta_h = h
    arrow(ax, lcx, y + h, lcx, y + h + GAP)
    y += h + GAP
    h = proc_box(ax, lx, y, lw_, ["Solution Generation :", "개선된 프롬프트 후보 생성·선택"], spec["sg"])
    sg_y, sg_h = y, h

    # prompt tuning loop
    loop_x = 55
    ax.plot([lx, loop_x, loop_x], [sg_y + sg_h / 2, sg_y + sg_h / 2, top_mid], color=LINE, lw=1.6)
    arrow(ax, loop_x, top_mid, x, top_mid)
    ax.text(26, (top_mid + sg_y + sg_h / 2) / 2, "Prompt Tuning Loop", fontproperties=REG, fontsize=px(17), color="#8E9296",
            rotation=90, ha="center", va="center")

    # trajectory store (right of the left column), if any
    if spec.get("store"):
        sx, sw = 860, 340
        sy = rca_y + 10
        sh = proc_box(ax, sx, sy, sw, spec["store"][0], spec["store"][1], added=True, ls="--")
        # records from RCA -> store, store -> Solution Generation meta-prompt
        arrow(ax, lx + lw_, rca_y + rca_h / 2, sx, rca_y + rca_h / 2, color=ADD, ls="--")
        text(ax, (lx + lw_ + sx) / 2, rca_y + rca_h / 2 - 16, "기록", 15, color=ADD, ha="center")
        ax.plot([sx + sw / 2, sx + sw / 2], [sy + sh, sg_meta_y + sg_meta_h / 2], color=ADD, lw=1.6, ls="--")
        arrow(ax, sx + sw / 2, sg_meta_y + sg_meta_h / 2, lx + lw_, sg_meta_y + sg_meta_h / 2, color=ADD, ls="--")
        text(ax, sx + sw / 2 + 14, (sy + sh + sg_meta_y + sg_meta_h / 2) / 2, spec["store_label"], 15, color=ADD)

    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    im = Image.open(path).convert("RGB")
    left, top, right, bottom = ImageOps.invert(im).getbbox()  # drop the empty margin below the last box
    im.crop((0, 0, im.width, min(im.height, bottom + 60))).save(path)


B, S = "bullet", "section"
COMMON_PROMPT = [(B, "{System} + {User} + {Query}", False), (B, "{보안 / 가드레일}", False)]

FIRST_SHARE = dict(
    height=2400,
    prompt=COMMON_PROMPT,
    summary=(["Summary : 요약 생성"], [(B, "Task : 대화 요약 (SAMSum, train 200개)", True), (B, "작업 모델 : gpt-oss-20b", True)]),
    eval=(["EvalOps : 품질 평가 수행"], [
        (B, "정량 : ROUGE-1 (정답 요약과 비교)", True),
        (B, "정성 : 지표 5가지 (명확성, 간결성, ...)", False),
        (B, "judge 모델 : gpt-oss-120b", True),
        (B, "선택 점수 = 0.5 × 정성 + 0.5 × 2.5 × ROUGE-1", True),
    ]),
    decision="선택 점수 ≥ 0.95?",
    decision_added=True,
    final=[("10스텝 안에 못 넘으면", True), ("5스텝마다 잰 dev 1등", True)],
    rca_meta=[
        (S, "# Current Prompt", False), (B, "{System} + {User} + {Query}", False),
        (S, "# Eval Results & Root Cause Analysis", False), (B, "{정량 평가} + {정성 평가}", False),
        (B, "200개 중 전체 평균 + 상위 3개 + 하위 2개만 (ZERA 방식)", True),
    ],
    rca=[(B, "Eval 평가 기반 근본 원인 분석 및 행동 정책 수립", False), (B, "{근본 원인 분석, 행동 정책} 출력", False)],
    sg_meta=[
        (S, "# Current Prompt", False), (B, "{System} + {User} + {Query}", False),
        (S, "# Security Guideline", False), (B, "{보안 / 가드레일}", False),
        (S, "# Eval Results", False), (B, "{정량 평가} + {정성 평가}", False),
        (S, "# Root Cause Analysis & Action Policy", False), (B, "{실패 원인 분석, 행동 정책}", False),
        (S, "# Instructions", True), (B, "\"간결하게\" 문장 (OPRO·CriSPO)", True), (B, "\"5줄 이하\" 문장 (ZERA)", True),
    ],
    sg=[(B, "LLM-as-a-Optimizer로 프롬프트 후보 K = 3개 생성·선택", False),
        (B, "지금 프롬프트도 후보와 경쟁 (후보가 더 나쁘면 유지)", True)],
)

NOW = dict(
    height=2640,
    prompt=COMMON_PROMPT,
    summary=(["Summary : 요약 생성"], [(B, "Task : 대화 요약 (SAMSum, train 200개)", False), (B, "작업 모델 : gpt-oss-20b", False)]),
    eval=(["EvalOps : 품질 평가 수행"], [
        (B, "정량 : ROUGE-1 (정답 요약과 비교)", False),
        (B, "정성 : 지표 5가지 (명확성, 간결성, ...)", False),
        (B, "judge 모델 : gpt-oss-120b", False),
        (B, "선택 점수 = 0.5 × 정성 + 0.5 × 2.5 × ROUGE-1", False),
    ]),
    decision="선택 점수 ≥ 0.95?",
    decision_added=False,
    final=[("50스텝 안에 못 넘으면", True), ("5스텝마다 잰 dev 1등", False)],
    rca_meta=[
        (S, "# Current Prompt", False), (B, "{System} + {User} + {Query}", False),
        (S, "# Eval Results & Root Cause Analysis", False), (B, "{정량 평가} + {정성 평가}", False),
        (B, "200개 중 전체 평균 + 상위 3개 + 하위 2개만 (ZERA 방식)", False),
    ],
    rca=[(B, "Eval 평가 기반 근본 원인 분석 및 행동 정책 수립", False), (B, "{근본 원인 분석, 행동 정책} 출력", False),
         (B, "후보 3개 모두 분석해 기록 (확장 실험 ③)", True)],
    sg_meta=[
        (S, "# Current Prompt", False), (B, "{System} + {User} + {Query}", False),
        (S, "# Security Guideline", False), (B, "{보안 / 가드레일}", False),
        (S, "# Eval Results", False), (B, "{정량 평가} + {정성 평가}", False),
        (S, "# Root Cause Analysis & Action Policy", False), (B, "{실패 원인 분석, 행동 정책}", False),
        (S, "# Previous Prompts", True),
        (B, "점수 상위 20개 프롬프트 + train 점수, 낮은 순 (확장 실험 ①)", True),
        (B, "프롬프트마다 {근본 원인 분석, 행동 정책} (확장 실험 ③)", True),
        (S, "# Instructions", False), (B, "\"간결하게\" 문장 (OPRO·CriSPO)", False), (B, "\"5줄 이하\" 문장 (ZERA)", False),
        (B, "\"이전 프롬프트와 다르고 더 높게\" 문장 (확장 실험 ①)", True),
        (B, "\"높은·낮은 프롬프트를 비교\" 문장 (확장 실험 ③)", True),
    ],
    sg=[(B, "LLM-as-a-Optimizer로 프롬프트 후보 K = 3개 생성·선택", False),
        (B, "지금 프롬프트도 후보와 경쟁 (후보가 더 나쁘면 유지)", False)],
    store=(["궤적 (Trajectory)"], [(B, "평가한 프롬프트 전부", True), (B, "각 train 점수", True), (B, "각 RCA 결과 (확장 실험 ③)", True)]),
    store_label="Previous Prompts로",
)

if __name__ == "__main__":
    out = Path(__file__).parent
    figure(out / "poc_pipeline_1st_share.png", "자동 프롬프트 최적화 파이프라인 · 1차 공유 시점",
           "주황 = 원본 그림 이후 1차 공유 때까지 더하거나 바꾼 설정", FIRST_SHARE)
    figure(out / "poc_pipeline_now.png", "자동 프롬프트 최적화 파이프라인 · 현재",
           "주황 = 1차 공유 이후 더한 설정", NOW)
