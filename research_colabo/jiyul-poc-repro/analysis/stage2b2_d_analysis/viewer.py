"""Create an offline comparison of the four summaries for each validation dialogue."""

from html import escape

from analysis.stage2b2_analysis.analyze import records
from analysis.stage2b2_analysis.viewer import HEADER, SCRIPT
from analysis.stage2b2_d_analysis.analyze import CONTROL, EDIT, HERE, LOGS, echo, read


NAV = """<nav><select id="filter" aria-label="조건"><option>전체 대화</option>
<option>C와 D의 ROUGE-1이 같은 대화</option><option>C가 D보다 높은 대화</option>
<option>D가 C보다 높은 대화</option></select>
<button id="prev">이전</button><select id="pick" aria-label="대화 번호"></select><button id="next">다음</button></nav>"""


def main():
    metrics = read(HERE / "results.json")["metrics"]
    ids = read(CONTROL / "validation_ids.json")
    refs = {r["id"]: r for r in echo.fixed3.samsum_rows("validation.csv", ["id", "dialogue", "summary"])
            if r["id"] in ids}
    titles = {"C": "직접 비교", "D": "Claude 자체 진단", "A": "누락", "B": "개별 점수 · 수정 없음"}
    articles = {key: [] for key in ids}
    scores = {}
    parts = [HEADER, "<p>"]
    for arm, name in titles.items():
        folder = CONTROL if arm == "D" else EDIT
        originals = records(folder / "generations.jsonl", arm, ids)
        scores[arm] = records(folder / "scores.jsonl", arm, ids)
        parts.append(f'<span>{arm} <b>{metrics[arm]["rouge1_f1"]:.4f}</b></span>')
        for key in ids:
            s = scores[arm][key]
            articles[key].append(f"""<article><strong>{arm} · {name}</strong>
                <small>{s['rouge1_f1']:.4f} · {s['words']}단어</small>
                <p>{escape(originals[key]['summary'])}</p></article>""")
    parts.append('</p><details><summary>추가한 지시문 보기</summary>')
    for arm, instruction in (read(EDIT / "instructions.json") | read(CONTROL / "instructions.json")).items():
        parts.append(f'<p><strong>{arm}</strong> {escape(instruction) or "변경 없음"}</p>')
    parts.extend(["</details>", NAV])
    for i, key in enumerate(ids, 1):
        delta = scores["C"][key]["rouge1_f1"] - scores["D"][key]["rouge1_f1"]
        parts.append(f"""<section hidden data-diff="{int(abs(delta) <= 1e-12)}" data-delta="{delta}">
        <h2>대화 {i:03d} · C − D {delta:+.4f}</h2>
        <details><summary>대화 원문 보기</summary><pre>{escape(refs[key]['dialogue'])}</pre></details>
        <article class="ref"><strong>검증 참조 요약</strong><p>{escape(refs[key]['summary'])}</p></article>
        <div class="grid">{''.join(articles[key])}</div></section>""")
    dest = LOGS / "stage2b2_d_analysis"
    dest.mkdir(mode=0o700, exist_ok=True)
    (dest / "대화별비교.html").write_text("".join(parts) + SCRIPT)


if __name__ == "__main__":
    main()
