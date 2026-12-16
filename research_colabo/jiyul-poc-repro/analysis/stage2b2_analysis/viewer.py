"""Create a private offline viewer after all generations have been scored."""

from html import escape
import json

from analysis.stage2b1_analysis.analyze import matched_rows, truth, read
from analysis.stage2b2_analysis.analyze import BASE, EDIT, HERE, LOGS, echo, records


def table_for(facts, pairs):
    verdict = {"keep": "유지", "swap": "교체", "pass": "유보", "both": "둘 다 포함",
               "neither": "둘 다 없음", "unresolved": "불명확"}
    html = ""
    for pair in pairs:
        i, o = pair["i"], pair["o"]
        cells = [facts[i], facts[o], "추가" if pair["A"] == "swap" else "—",
                 verdict[pair["B"]], verdict[pair["C"]], verdict[truth(pair)]]
        html += "<tr>" + "".join(f"<td>{escape(x)}</td>" for x in cells) + "</tr>"
    if not html:
        return "<p>정보를 짝지을 수 없는 대화입니다.</p>"
    return """<div class="scroll"><table><thead><tr><th>기존 요약에 포함</th><th>기존 요약에서 누락</th>
    <th>A</th><th>B</th><th>C</th><th>참조 기준</th></tr></thead><tbody>""" + html + "</tbody></table></div>"


def main():
    results = read(HERE / "results.json")
    ids = read(BASE / "validation_ids.json")
    refs = {r["id"]: r for r in echo.fixed3.samsum_rows("validation.csv", ["id", "dialogue", "summary"])
            if r["id"] in ids}
    facts = read(LOGS / "stage2a_full_qwen/facts.json")
    rows = matched_rows(read(LOGS / "stage2b1_judge/seal.json")["predictions_sha256"])
    conditions = [("기존", BASE, "B"), ("A 누락", EDIT, "A"), ("B 독립", EDIT, "B"), ("C 직접", EDIT, "C")]
    output = {name: records(folder / "generations.jsonl", arm, ids) for name, folder, arm in conditions}
    scores = {name: records(folder / "scores.jsonl", arm, ids) for name, folder, arm in conditions}
    headings = "".join(f'<span>{name} <b>{results["metrics"][key]["rouge1_f1"]:.4f}</b></span>'
                       for name, key in zip(output, ["base", "A", "B", "C"]))
    sections = []
    for n, key in enumerate(ids, 1):
        num = f"{n:03}"
        pairs = [p for p in rows if p["n"] == num]
        choices = {f["id"]: f["statement"] for f in facts[num]}
        table = table_for(choices, pairs)
        cards = ""
        for name, records_by_id in output.items():
            score = scores[name][key]
            cards += f"""<article><strong>{name}</strong><small>ROUGE-1 {score['rouge1_f1']:.4f}
              · {score['words']}단어</small><p>{escape(records_by_id[key]['summary'])}</p></article>"""
        delta = scores["C 직접"][key]["rouge1_f1"] - scores["B 독립"][key]["rouge1_f1"]
        different = int(any(p["B"] != p["C"] for p in pairs))
        sections.append(f"""<section hidden data-diff="{different}" data-delta="{delta}">
          <h2>대화 {num}</h2><details><summary>대화 원문 보기</summary><pre>{escape(refs[key]['dialogue'])}</pre></details>
          <article class="ref"><strong>검증 참조 요약</strong><p>{escape(refs[key]['summary'])}</p></article>
          <h3>2-B-2 · 공통 지시문을 한 번 고친 결과</h3><div class="grid">{cards}</div>
          <h3>2-B-1 · 기존 요약에서 무엇을 바꿀까?</h3>
          <p>이 표는 검증용입니다. 위 지시문은 별도 훈련 대화 32개로 고쳤습니다.
          ‘교체’는 참조 요약에 누락 쪽 정보만 있다는 뜻입니다. ‘유지’는 기존 쪽만 있는 경우입니다.</p>
          {table}</section>""")
    dest = LOGS / "stage2b2_analysis"
    dest.mkdir(mode=0o700, exist_ok=True)
    (dest / "대화별비교.html").write_text(HEADER + headings + NAV + "".join(sections) + SCRIPT)


HEADER = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>2-B · 대화별 요약 비교</title>
<style>
body{font:16px/1.6 system-ui;background:#f4f6f7;color:#122b37;max-width:1100px;margin:auto;padding:20px}
h1{font-size:1.65rem}h2,h3{margin:20px 0 8px}span{margin-right:24px}b{color:#046754}
nav{display:flex;gap:10px;flex-wrap:wrap;background:#f4f6f7;position:sticky;top:0;padding:14px 0}
button,select,article,details{background:white;color:inherit;border:1px solid #c6d3d6;border-radius:9px;padding:10px 16px}
button,select,summary{cursor:pointer;font-size:1rem}pre{white-space:pre-wrap;font:inherit}
.ref{background:#e2f2ee;margin:12px 0}p{margin:5px 0}small{float:right}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr));gap:10px}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;background:white}th,td{text-align:left;padding:9px;
border-bottom:1px solid #ccd6d9}th{background:#dfe7ea}td:nth-child(n+3),th{white-space:nowrap}
</style><h1>2-B · 대화별 요약 비교</h1><p>검증 대화 300개의 평균 ROUGE-1</p>"""
NAV = """<nav><select id="filter" aria-label="조건"><option>전체 대화</option><option>B와 C의 판정이 다른 대화</option>
<option>C의 ROUGE-1이 B보다 높은 대화</option><option>C의 ROUGE-1이 B보다 낮은 대화</option></select>
<button id="prev">이전</button><select id="pick" aria-label="대화 번호"></select><button id="next">다음</button></nav>"""
SCRIPT = """<script>
const all=Array.from(document.querySelectorAll('section')),pick=document.querySelector('#pick'),filter=document.querySelector('#filter');
function show(){all.forEach((el,i)=>el.hidden=String(i)!==pick.value);scrollTo(0,0)}
function update(){pick.replaceChildren();all.forEach((el,i)=>{
if([true,el.dataset.diff==='1',+el.dataset.delta>1e-12,+el.dataset.delta< -1e-12][filter.selectedIndex])
pick.add(new Option('대화 '+(i+1),i))});show()}
function step(d){let n=pick.options.length;if(n){pick.selectedIndex=(pick.selectedIndex+d+n)%n;show()}}
pick.onchange=show;filter.onchange=update;document.querySelector('#prev').onclick=()=>step(-1);
document.querySelector('#next').onclick=()=>step(1);update();
</script></html>"""


if __name__ == "__main__":
    main()
