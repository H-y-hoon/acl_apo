"""궤적 실험 ①(구현 명세 10.24)의 스텝 0·스텝 3 흐름을 도형으로 그린 4장짜리 그림. 사용자 이해용.
그림 속 점수와 후보 이름은 모두 설명용 값이다.
실행: python3 궤적_흐름_그림.py  ->  같은 폴더에 궤적_흐름_그림.pptx
"""
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.oxml.ns import qn
from lxml import etree

FONT = "맑은 고딕"
INK, GRAY, FAINT, NOTE = "1F2937", "6B7280", "D1D5DB", "B42318"
WORK, WORK_L = "2F6DB5", "E3EEFA"
JUDGE, JUDGE_L = "D9822B", "FCEBD9"
ROUGE, ROUGE_L = "6B7280", "EEF0F3"
RCA, RCA_L = "7B4FB0", "EFE7F8"
SOL, SOL_L = "C8467A", "FBEFF4"
TRAJ, TRAJ_L = "2E8B57", "E3F3EA"
TRAIN, DEV, TEST = "1F7A8C", "B8860B", "4B5563"
DOC_L = "F3F4F6"
TOTAL = 4

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)


def _font(run, size, color, bold):
    f = run.font
    f.size, f.bold, f.name = Pt(size), bold, FONT
    f.color.rgb = RGBColor.from_string(color)
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = etree.SubElement(rPr, qn("a:ea"))
        rPr.find(qn("a:latin")).addnext(ea)
    ea.set("typeface", FONT)


def box(s, x, y, w, h, paras, size=13, color=INK, bold=False, align="c", anchor="m",
        fill=None, line=None, lw=1.25, dash=False, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12, margin=0.06):
    """paras: str ('\n' = new paragraph) or list of paragraphs; a paragraph is str or list of (text, {size,color,bold})."""
    if fill is None and line is None:
        sh = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    else:
        sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
            sh.adjustments[0] = radius
        if fill:
            sh.fill.solid(); sh.fill.fore_color.rgb = RGBColor.from_string(fill)
        else:
            sh.fill.background()
        if line:
            sh.line.color.rgb = RGBColor.from_string(line); sh.line.width = Pt(lw)
            if dash:
                sh.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        else:
            sh.line.fill.background()
        sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    if isinstance(paras, str):
        paras = paras.split("\n")
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        runs = [(p, {})] if isinstance(p, str) else p
        for text, o in runs:
            r = para.add_run(); r.text = text
            _font(r, o.get("size", size), o.get("color", color), o.get("bold", bold))
    return sh


def arrow(s, x1, y1, x2, y2, color=GRAY, w=1.75, dash=False, head=True):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = RGBColor.from_string(color); c.line.width = Pt(w)
    if dash:
        c.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    if head:
        etree.SubElement(c.line._get_or_add_ln(), qn("a:tailEnd"), type="triangle", w="med", len="med")
    return c


def path(s, pts, **kw):
    """Elbow arrow through points; head only on the last segment."""
    for i in range(len(pts) - 1):
        arrow(s, *pts[i], *pts[i + 1], head=kw.get("head", True) and i == len(pts) - 2,
              **{k: v for k, v in kw.items() if k != "head"})


def num(s, x, y, n, color):
    box(s, x, y, 0.36, 0.36, str(n), size=13, color="FFFFFF", bold=True, fill=color, shape=MSO_SHAPE.OVAL, margin=0)


def doc(s, x, y, w, h, text, size=12, fill=DOC_L, line=GRAY, color=INK, bold=False, dash=False):
    """Prompt card: a folded-corner page."""
    return box(s, x, y, w, h, text, size=size, fill=fill, line=line, color=color, bold=bold, dash=dash,
               shape=MSO_SHAPE.FOLDED_CORNER)


def pile(s, x, y, w, h, color, label):
    """Stack of papers = a dataset."""
    for k in (2, 1):
        box(s, x + 0.08 * k, y - 0.08 * k, w, h, "", fill="FFFFFF", line=color, shape=MSO_SHAPE.RECTANGLE)
    box(s, x, y, w, h, label, size=12, bold=True, color=color, fill="FFFFFF", line=color, shape=MSO_SHAPE.RECTANGLE)


def frame(title, sub, n):
    s = prs.slides.add_slide(prs.slide_layouts[5])
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.5), Inches(0.28), Inches(10.6), Inches(0.62)
    t.text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT
    t.text = title
    t.text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT
    _font(t.text_frame.paragraphs[0].runs[0], 26, INK, True)
    t.text_frame.vertical_anchor = MSO_ANCHOR.TOP
    box(s, 0.5, 0.86, 12.3, 0.4, sub, size=14, color=GRAY, align="l", anchor="t", margin=0.02)
    box(s, 9.6, 0.3, 3.23, 0.5, "궤적 실험 ① 설계 · 아직 안 돌림\n(구현 명세 10.24)", size=10, color=GRAY, align="r", anchor="t", margin=0)
    box(s, 0.5, 7.0, 10, 0.32, "그림 속 점수와 후보 이름은 모두 설명용 값 (실제 실행 결과 아님)",
        size=11, color=NOTE, bold=True, align="l", margin=0)
    box(s, 11.8, 7.0, 1.03, 0.32, f"{n} / {TOTAL}", size=11, color=GRAY, align="r", margin=0)
    return s


# ---------- 1. 등장 인물과 데이터 ----------
s = frame("등장 인물과 데이터", "LLM 역할 4개 + 계산 1개, 데이터 3묶음 · 각자 무엇을 보고 무엇을 안 보는지", 1)
cast = [
    ("요약", WORK, WORK_L, "작업 모델", "gpt-oss-20b", "프롬프트대로 대화를 요약", "봄: 프롬프트 + 대화"),
    ("채점", JUDGE, JUDGE_L, "채점 모델 judge", "gpt-oss-120b", "기준 5개 코멘트 + 0–100점", "봄: 대화 + 요약 · 안 봄: 정답"),
    ("겹침", ROUGE, ROUGE_L, "ROUGE-1", "계산 (모델 아님)", "요약과 정답이 겹치는 단어 비율", "봄: 요약 + 정답"),
    ("분석", RCA, RCA_L, "RCA", "gpt-oss-120b", "원인 분석 + 수정 방침 (오답 노트)", "봄: 평가 결과(평균 + 상위 3·하위 2) · 안 봄: 대화·요약·정답"),
    ("작성", SOL, SOL_L, "Solution Generation", "gpt-oss-120b", "새 후보 프롬프트 3개를 씀", "봄: 지금 프롬프트 + 평가 결과 + RCA 분석 + 궤적"),
]
for i, (tag, c, cl, name, model, role, sees) in enumerate(cast):
    y = 1.42 + i * 1.08
    box(s, 0.5, y + 0.12, 0.72, 0.72, tag, size=13, bold=True, color="FFFFFF", fill=c, shape=MSO_SHAPE.OVAL, margin=0)
    box(s, 1.38, y, 6.9, 0.96, [
        [(name, {"size": 15, "bold": True, "color": c}), ("   " + model, {"size": 12, "color": GRAY})],
        [(role, {"size": 13})],
        [(sees, {"size": 11.5, "color": GRAY})],
    ], fill=cl, line=None, align="l", anchor="m", margin=0.12)
# 궤적은 SolGen만 받는다
box(s, 6.15, 1.42 + 4 * 1.08 + 0.1, 1.95, 0.36, "궤적은 이 모델만 받음", size=11, bold=True, color="FFFFFF", fill=TRAJ)

box(s, 8.8, 1.32, 4.0, 0.4, "데이터", size=15, bold=True, align="l", margin=0)
for j, (label, c, desc) in enumerate([
    ("train 200", TRAIN, "최적화용 · 매 스텝 채점\n이 점수가 궤적에 들어감"),
    ("dev 100", DEV, "최종 선택용 · 5스텝마다 잼\n어떤 LLM에도 안 들어감"),
    ("test 500", TEST, "성능 보고용 · 맨 끝에 한 번\nROUGE-1로 보고"),
]):
    y = 1.95 + j * 1.05
    pile(s, 8.85, y, 1.15, 0.72, c, label)
    box(s, 10.3, y - 0.1, 2.55, 0.9, desc, size=11.5, color=INK, align="l", margin=0)

box(s, 8.8, 5.18, 4.03, 1.6, [
    [("합친 점수", {"bold": True, "size": 13.5}), ("  요약 1개마다", {"color": GRAY, "size": 11.5})],
    [("0.5 × judge/100 + 0.5 × 2.5 × ROUGE-1", {"bold": True, "size": 11.5})],
    [("200개 평균 = 그 프롬프트의 train 점수", {"size": 12})],
    [("예: 0.854 → 궤적에는 85로 적음", {"size": 12, "color": TRAJ, "bold": True})],
], fill="FFFFFF", line=FAINT, align="l", anchor="m", margin=0.14)

# ---------- 2. 스텝 0 ----------
s = frame("스텝 0: 초기 프롬프트를 재고, 후보 3개를 만듦",
          "위 줄 = 점수 매기기 · 아래 줄 = 고칠 방향 찾기와 새 후보 쓰기", 2)
# 위 줄: 요약 → 채점 → 평균
num(s, 0.4, 1.38, 1, WORK)
doc(s, 0.55, 1.75, 1.6, 1.0, "초기\n프롬프트", size=13, bold=True)
arrow(s, 2.15, 2.25, 2.55, 2.25)
box(s, 2.55, 1.75, 1.75, 1.0, [[("작업 모델", {"bold": True, "color": WORK})], [("20b", {"size": 11, "color": GRAY})]],
    fill=WORK_L, line=WORK)
pile(s, 2.85, 3.25, 1.15, 0.55, TRAIN, "train 200")
arrow(s, 3.43, 3.17, 3.43, 2.75, color=TRAIN)
arrow(s, 4.3, 2.25, 4.7, 2.25)
box(s, 4.7, 1.75, 1.3, 1.0, "요약\n200개", size=13, fill=DOC_L, line=GRAY)
num(s, 6.15, 1.3, 2, JUDGE)
arrow(s, 6.0, 2.05, 6.5, 1.82)
arrow(s, 6.0, 2.45, 6.5, 2.72)
box(s, 6.5, 1.45, 1.8, 0.72, [[("judge", {"bold": True, "color": JUDGE})], [("120b · 0–100점 + 코멘트", {"size": 10.5, "color": GRAY})]],
    fill=JUDGE_L, line=JUDGE)
box(s, 6.5, 2.37, 1.8, 0.72, [[("ROUGE-1", {"bold": True, "color": ROUGE})], [("정답과 단어 겹침", {"size": 10.5, "color": GRAY})]],
    fill=ROUGE_L, line=ROUGE)
arrow(s, 8.3, 1.82, 8.7, 2.12)
arrow(s, 8.3, 2.72, 8.7, 2.42)
box(s, 8.7, 1.75, 1.45, 1.0, [[("합친 점수", {"bold": True, "size": 12})], [("200개 평균", {"size": 11, "color": GRAY})]],
    fill="FFFFFF", line=INK)
arrow(s, 10.15, 2.25, 10.5, 2.25)
box(s, 10.5, 1.67, 1.15, 1.15, [[("85", {"size": 26, "bold": True, "color": TRAJ})], [("train 점수", {"size": 10, "color": GRAY})]],
    fill=TRAJ_L, line=TRAJ, lw=2, shape=MSO_SHAPE.OVAL, margin=0)
# dev: 따로 잼
num(s, 11.85, 1.38, 3, DEV)
box(s, 11.85, 1.78, 1.0, 1.0, [[("dev 100", {"bold": True, "color": DEV, "size": 12})], [("으로도 잼", {"size": 10.5})],
                                [("→ 86 기록", {"size": 10.5, "bold": True})]], fill="FFFFFF", line=DEV, dash=True, margin=0.03)
box(s, 10.5, 2.95, 2.35, 0.6, "최종 선택용\n어떤 LLM에도 안 들어감", size=10.5, color=DEV, align="r", margin=0)

# 평가 결과 블록
box(s, 6.5, 3.45, 3.65, 0.62, [[("평가 결과 블록", {"bold": True, "color": JUDGE, "size": 12})],
                               [("200개 평균 + 점수 상위 3·하위 2의 점수·코멘트", {"size": 10.5})]],
    fill=JUDGE_L, line=JUDGE, dash=True)
arrow(s, 7.4, 3.09, 7.4, 3.45, color=JUDGE)

# 아래 줄
num(s, 0.4, 4.08, 4, GRAY)
arrow(s, 1.35, 2.75, 1.35, 4.45)
box(s, 1.45, 3.2, 1.35, 0.9, "후보가 없으니\n그대로", size=10.5, color=GRAY, align="l", margin=0)
doc(s, 0.55, 4.45, 1.6, 1.05, [[("지금 프롬프트", {"bold": True, "size": 12.5})], [("= 초기 프롬프트", {"size": 11, "color": GRAY})]])
num(s, 2.75, 4.08, 5, RCA)
arrow(s, 2.15, 4.97, 2.75, 4.97)
box(s, 2.75, 4.45, 2.35, 1.05, [[("RCA", {"bold": True, "color": RCA, "size": 14})], [("120b · 원인 분석 + 수정 방침", {"size": 10.5, "color": GRAY})]],
    fill=RCA_L, line=RCA)
path(s, [(6.5, 3.76), (4.6, 3.76), (4.6, 4.45)], color=JUDGE)
box(s, 2.75, 5.6, 2.35, 0.55, "대화·요약·정답 원문은 안 봄", size=10.5, color=RCA, margin=0)

# Solution Generation이 받는 것
num(s, 5.55, 4.08, 6, SOL)
box(s, 5.55, 4.3, 5.0, 2.58, "", fill=SOL_L, line=SOL, lw=1.75, radius=0.06)
box(s, 5.65, 4.35, 4.8, 0.36, [[("Solution Generation", {"bold": True, "color": SOL, "size": 13})],], align="l", margin=0.04)
box(s, 8.0, 4.35, 2.45, 0.36, "120b가 받는 것", size=10.5, color=GRAY, align="r", margin=0.04)
slots = [
    ("④ 지금 프롬프트", DOC_L, GRAY, INK),
    ("평가 결과 블록", JUDGE_L, JUDGE, INK),
    ("⑤ RCA 원인 분석 + 수정 방침", RCA_L, RCA, INK),
    ("궤적: 「초기 프롬프트 — 85」 한 줄뿐", TRAJ_L, TRAJ, TRAJ),
    ("지시: 간결하게 · 5줄 이하 · 위 프롬프트들과 다르고 점수 더 높게", "FFFFFF", FAINT, INK),
]
for k, (t, f, l, c) in enumerate(slots):
    box(s, 5.75, 4.76 + k * 0.42, 4.6, 0.36, t, size=11, color=c, bold=(k == 3), fill=f, line=l, align="l", radius=0.2, margin=0.1)
arrow(s, 5.1, 5.1, 5.75, 5.78, color=RCA)
arrow(s, 8.3, 4.07, 8.3, 4.3, color=JUDGE)
# 3번 뽑기
arrow(s, 10.55, 5.6, 11.0, 5.6, color=SOL, w=2.25)
box(s, 10.5, 5.15, 0.6, 0.36, "×3", size=12, bold=True, color=SOL, margin=0)
for k, c in enumerate("ABC"):
    doc(s, 11.1, 4.45 + k * 0.6, 1.7, 0.5, f"후보 {c}", size=12, fill="FFFFFF", line=SOL, color=SOL, bold=True)
box(s, 11.0, 6.3, 1.9, 0.55, "→ 스텝 1에서\ntrain 200으로 채점", size=10.5, color=GRAY, margin=0)

# ---------- 3. 스텝 3 ----------
s = frame("스텝 3: 후보를 채점해 고르고, 점수 사다리(궤적)를 같이 넘김",
          "위 줄 = 채점과 선택 · 아래 줄 = 오답 노트(RCA) + 점수표(궤적) → 새 후보", 3)
num(s, 0.4, 1.3, 1, WORK)
for k, (c, sc) in enumerate(zip("ABC", (83, 87, 90))):
    y = 1.62 + k * 0.62
    doc(s, 0.55, y, 1.45, 0.5, f"후보 {c}", size=12, fill="FFFFFF", line=SOL, color=SOL, bold=True)
    arrow(s, 2.0, y + 0.25, 2.4, y + 0.25)
box(s, 2.4, 1.62, 2.1, 1.74, [[("train 200으로", {"bold": True, "size": 12.5})], [("요약 → judge·ROUGE-1", {"size": 10.5})],
                              [("→ 평균", {"size": 11})], [("(스텝 0의 ①②와 같음)", {"size": 10, "color": GRAY})]],
    fill=WORK_L, line=WORK)
for k, sc in enumerate((83, 87, 90)):
    y = 1.62 + k * 0.62
    arrow(s, 4.5, y + 0.25, 4.85, y + 0.25)
    box(s, 4.85, y + 0.02, 0.46, 0.46, str(sc), size=12.5, bold=True, color=TRAJ, fill=TRAJ_L, line=TRAJ, shape=MSO_SHAPE.OVAL, margin=0)

# ② 선택: 막대
num(s, 5.65, 1.3, 2, INK)
box(s, 6.05, 1.27, 3.4, 0.4, "후보 3개 + 지금 프롬프트 중 1등", size=12, bold=True, align="l", margin=0)
base_y, top_y = 3.3, 2.1
for k, (lab, sc, col) in enumerate([("지금", 88, GRAY), ("A", 83, SOL), ("B", 87, SOL), ("C", 90, SOL)]):
    x = 5.95 + k * 0.82
    h = (sc - 75) / 15 * (base_y - top_y)
    win = lab == "C"
    box(s, x, base_y - h, 0.62, h, "", fill=TRAJ if win else ("E5E7EB" if lab == "지금" else "F3D3E0"), line=None,
        shape=MSO_SHAPE.RECTANGLE)
    box(s, x - 0.1, base_y - h - 0.32, 0.82, 0.3, str(sc), size=12, bold=True, color=TRAJ if win else INK, margin=0)
    box(s, x - 0.1, base_y + 0.02, 0.82, 0.3, lab, size=11.5, bold=win, color=col, margin=0)
arrow(s, 5.85, base_y, 9.2, base_y, color=FAINT, head=False)
box(s, 8.41, 2.18, 0.62, 0.3, "1등", size=11, bold=True, color="FFFFFF", margin=0)
box(s, 5.85, 3.62, 3.6, 0.5, "1등 = 다음 지금 프롬프트\n다 낮으면 그대로 유지 · 동점이면 후보", size=10.5, color=GRAY, align="l", margin=0)
# ③ 확인 두 가지
num(s, 9.7, 1.3, 3, GRAY)
box(s, 10.1, 1.62, 2.75, 0.75, [[("0.95 이상이면 멈춤", {"bold": True, "size": 12})], [("90 < 95 → 계속", {"size": 11.5, "color": TRAJ})]],
    fill="FFFFFF", line=FAINT, align="l", margin=0.12)
box(s, 10.1, 2.5, 2.75, 0.75, [[("dev 100은 5의 배수 스텝만", {"bold": True, "size": 12, "color": DEV})],
                               [("스텝 3에는 안 잼", {"size": 11.5, "color": GRAY})]],
    fill="FFFFFF", line=DEV, dash=True, align="l", margin=0.12)

# ⑤ 궤적 사다리 (아래 왼쪽)
num(s, 0.4, 4.0, 5, TRAJ)
box(s, 0.8, 3.98, 4.6, 0.4, [[("궤적", {"bold": True, "color": TRAJ, "size": 14}),
                             ("  지금까지 잰 프롬프트 10개 = 초기 1 + 3스텝 × 3", {"size": 11, "color": GRAY})]], align="l", margin=0)
traj = [("2-C", 79, 0), ("1-A", 80, 0), ("2-A", 82, 0), ("3-A", 83, 0), ("1-C", 84, 0),
        ("초기", 85, 1), ("1-B", 86, 1), ("3-B", 87, 0), ("2-B", 88, 1), ("3-C", 90, 2)]
for k, (lab, sc, kind) in enumerate(traj):
    y = 4.45 + k * 0.235
    fill = {0: "E5E7EB", 1: "A7D7B8", 2: TRAJ}[kind]
    box(s, 0.55, y, 0.62, 0.21, lab, size=10, color=INK if kind < 2 else TRAJ, bold=kind == 2, align="r", margin=0)
    box(s, 1.25, y + 0.02, (sc - 75) / 15 * 2.6, 0.17, "", fill=fill, shape=MSO_SHAPE.RECTANGLE)
    box(s, 1.3 + (sc - 75) / 15 * 2.6, y, 0.4, 0.21, str(sc), size=10, bold=kind == 2, color=INK, align="l", margin=0)
box(s, 4.35, 6.55 - 0.02, 1.4, 0.3, "← 맨 끝 = 지금", size=10, bold=True, color=TRAJ, align="l", margin=0)
box(s, 4.15, 4.42, 1.35, 0.3, "↑ 낮은 점수부터", size=10, color=GRAY, align="l", margin=0)
# 범례와 규칙
box(s, 4.15, 4.8, 1.45, 1.55, [[("■ ", {"color": "A7D7B8", "size": 10}), ("한때 지금", {"size": 10})],
                              [("■ ", {"color": "C9CDD3", "size": 10}), ("탈락 후보", {"size": 10})],
                              [("1-A = 스텝 1에서", {"size": 9.5, "color": GRAY})], [("잰 후보 A", {"size": 9.5, "color": GRAY})],
                              [("최대 20줄", {"size": 9.5, "color": GRAY, "bold": True})], [("(7스텝부터 하위 잘림)", {"size": 9.5, "color": GRAY})]],
    align="l", anchor="t", margin=0)
# 채점 점수가 궤적으로
arrow(s, 3.45, 3.36, 3.45, 3.98, color=TRAJ, dash=True)
box(s, 3.55, 3.45, 2.2, 0.3, "train 점수가 쌓임", size=10, color=TRAJ, align="l", margin=0)

# ④ RCA (가운데)
num(s, 5.85, 4.3, 4, RCA)
arrow(s, 7.2, 4.12, 7.2, 4.62, color=TRAJ)
box(s, 5.85, 4.62, 2.55, 1.2, [[("RCA", {"bold": True, "color": RCA, "size": 14})],
                              [("새 지금 프롬프트(C)의", {"size": 10.5})], [("평가 결과만 보고 분석", {"size": 10.5})],
                              [("유지됐어도 다시 분석", {"size": 10, "color": GRAY})]],
    fill=RCA_L, line=RCA)
box(s, 5.85, 5.95, 2.55, 0.5, "오답 노트", size=11, bold=True, color=RCA, margin=0)

# ⑥ Solution Generation (오른쪽)
num(s, 8.6, 4.0, 6, SOL)
box(s, 8.75, 4.2, 4.1, 2.68, "", fill=SOL_L, line=SOL, lw=1.75, radius=0.06)
box(s, 8.85, 4.24, 3.9, 0.36, [[("Solution Generation", {"bold": True, "color": SOL, "size": 13})]], align="l", margin=0.04)
slots = [
    ("지금 프롬프트 (C)", DOC_L, GRAY, INK, False),
    ("평가 결과 블록 (C)", JUDGE_L, JUDGE, INK, False),
    ("RCA 원인 분석 + 수정 방침 (C)", RCA_L, RCA, INK, False),
    ("궤적 10줄 (프롬프트 + 점수만, 이유 없음)", TRAJ_L, TRAJ, TRAJ, True),
    ("지시 (스텝 0과 같음)", "FFFFFF", FAINT, INK, False),
]
for k, (t, f, l, c, b) in enumerate(slots):
    box(s, 8.95, 4.64 + k * 0.4, 3.7, 0.34, t, size=10.5, color=c, bold=b, fill=f, line=l, align="l", radius=0.2, margin=0.1)
arrow(s, 8.4, 5.22, 8.95, 5.62, color=RCA)
path(s, [(5.55, 6.67), (8.6, 6.67), (8.6, 6.01), (8.95, 6.01)], color=TRAJ, w=2.25)
box(s, 8.95, 6.62, 3.8, 0.26, "×3 따로 뽑기 → 스텝 4의 후보 A·B·C", size=10.5, bold=True, color=SOL, align="l", margin=0)

# ---------- 4. 궤적 off vs on, 그리고 끝 ----------
s = frame("궤적이 바꾸는 것, 그리고 끝내는 법",
          "궤적은 Solution Generation이 보는 범위만 넓힘 · RCA와 선택 규칙은 그대로", 4)
for side, (x0, head, sub, note) in enumerate([
    (0.5, "궤적 off · 지금까지 PoC", "지금 프롬프트 하나만 봄", "이번 시험 오답 노트만 보고 고침"),
    (6.85, "궤적 on · 실험 ①", "지난 프롬프트들의 점수 사다리도 봄", "오답 노트 + 지난 모의고사 점수표\n(점수표엔 점수만, 이유는 없음)"),
]):
    box(s, x0, 1.35, 5.98, 3.3, "", fill="FFFFFF", line=FAINT, radius=0.04)
    box(s, x0 + 0.2, 1.42, 5.6, 0.4, [[(head, {"bold": True, "size": 15, "color": TRAJ if side else GRAY})]], align="l", margin=0)
    box(s, x0 + 0.2, 1.8, 5.6, 0.32, sub, size=11.5, color=GRAY, align="l", margin=0)
    # RCA 노트 (공통)
    box(s, x0 + 0.25, 3.35, 1.7, 0.8, [[("RCA", {"bold": True, "color": RCA})], [("오답 노트", {"size": 10.5})]], fill=RCA_L, line=RCA)
    if side == 0:
        doc(s, x0 + 0.25, 2.3, 1.7, 0.8, [[("지금 프롬프트", {"bold": True, "size": 11.5})], [("1개", {"size": 10.5, "color": GRAY})]])
    else:
        for k, sc in enumerate((79, 80, 82, 83, 84, 85, 86, 87, 88, 90)):
            fill = TRAJ if sc == 90 else ("A7D7B8" if sc in (85, 86, 88) else "E5E7EB")
            box(s, x0 + 0.25, 2.25 + k * 0.088, (sc - 75) / 15 * 1.6 + 0.1, 0.07, "", fill=fill, shape=MSO_SHAPE.RECTANGLE)
        box(s, x0 + 0.25, 3.13, 2.0, 0.22, "궤적 (최대 20줄)", size=9.5, bold=True, color=TRAJ, align="l", margin=0)
    arrow(s, x0 + 2.1, 2.7, x0 + 2.85, 3.1, color=TRAJ if side else GRAY)
    arrow(s, x0 + 2.1, 3.75, x0 + 2.85, 3.35, color=RCA)
    box(s, x0 + 2.85, 2.75, 1.6, 0.95, [[("Solution", {"bold": True, "color": SOL, "size": 12})], [("Generation", {"bold": True, "color": SOL, "size": 12})]],
        fill=SOL_L, line=SOL)
    arrow(s, x0 + 4.45, 3.22, x0 + 4.85, 3.22, color=SOL)
    box(s, x0 + 4.85, 2.95, 0.95, 0.55, "후보 3", size=11.5, bold=True, color=SOL, margin=0)
    box(s, x0 + 0.2, 4.2, 5.6, 0.42, note, size=10.5, color=INK, align="l", anchor="t", margin=0)

# 아래: 점수 길 + 끝내기
box(s, 0.5, 4.85, 4.15, 2.0, "", fill="FFFFFF", line=FAINT, radius=0.05)
box(s, 0.65, 4.9, 3.9, 0.36, "어떤 점수가 궤적에 들어가나", size=12.5, bold=True, align="l", margin=0)
box(s, 0.7, 5.35, 3.8, 0.55, [[("train 점수 → 궤적 ", {"bold": True, "color": TRAIN, "size": 12}), ("O", {"bold": True, "color": TRAJ, "size": 13})]],
    fill="FFFFFF", line=TRAIN, align="l", margin=0.12)
box(s, 0.7, 6.0, 3.8, 0.75, [[("dev 점수 → 궤적 ", {"bold": True, "color": DEV, "size": 12}), ("X", {"bold": True, "color": NOTE, "size": 13})],
                             [("넣으면 dev도 학습 데이터가 됨", {"size": 10.5, "color": GRAY})]],
    fill="FFFFFF", line=DEV, dash=True, align="l", margin=0.12)

box(s, 4.95, 4.9, 7.9, 0.36, "루프가 끝나면 (실험 ① = 10스텝)", size=12.5, bold=True, align="l", margin=0)
ends = [
    ([("10스텝 끝", {"bold": True, "size": 12.5})], [("또는 0.95 이상", {"size": 10.5, "color": GRAY})]),
    ([("dev 점수 1등", {"bold": True, "color": DEV, "size": 12.5})], [("프롬프트 = 최종", {"size": 11})], [("(스텝 0·5·10에 잰 것 중)", {"size": 9.5, "color": GRAY})]),
    ([("test 500", {"bold": True, "color": TEST, "size": 12.5})], [("ROUGE-1로 성능 보고", {"size": 11})]),
]
for k, paras in enumerate(ends):
    x = 5.0 + k * 2.65
    box(s, x, 5.4, 2.15, 1.3, list(paras), fill={0: DOC_L, 1: "FDF6E3", 2: "F1F2F4"}[k], line={0: GRAY, 1: DEV, 2: TEST}[k])
    if k < 2:
        arrow(s, x + 2.15, 6.05, x + 2.65, 6.05, color=INK, w=2)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "궤적_흐름_그림.pptx")
prs.save(out)
print(out)
