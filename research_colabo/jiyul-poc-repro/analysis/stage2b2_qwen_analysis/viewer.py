"""Offline paired inspection of Claude and Qwen C/D summaries."""

from html import escape

from analysis.stage2b2_analysis.analyze import records
from analysis.stage2b2_analysis.viewer import HEADER, SCRIPT
from analysis.stage2b2_qwen_analysis.analyze import BASE, CONDITIONS, HERE, LOGS, echo, read


NAV = """<nav><select id="filter" aria-label="조건"><option>전체 대화</option>
<option>두 모델의 우세 조건이 반대인 대화</option><option>Qwen에서 C 우세</option>
<option>Qwen에서 D 우세</option></select>
<button id="prev">이전</button><select id="pick" aria-label="대화 번호"></select><button id="next">다음</button></nav>"""


def main():
    metrics = read(HERE / "results.json")["metrics"]
    ids = read(BASE / "validation_ids.json")
    refs = {r["id"]: r for r in echo.fixed3.samsum_rows("validation.csv", ["id", "dialogue", "summary"])
            if r["id"] in ids}
    parts = [HEADER, "<p>모델명은 지시문을 만든 최적화기입니다. 모든 요약은 Llama가 작성했습니다.</p>",
             "<p>C는 권고 3건을 받고 D는 스스로 개선점을 찾습니다.</p>"]
    cards = {key: [] for key in ids}
    scores, prompts = {}, []
    for name, (folder, arm) in CONDITIONS.items():
        if name == "base":
            continue
        generations = records(folder / "generations.jsonl", arm, ids)
        scores[name] = records(folder / "scores.jsonl", arm, ids)
        parts.append(f'<span>{name} <b>{metrics[name]["rouge1_f1"]:.4f}</b></span>')
        prompts.append(f'<p><strong>{name}</strong> {escape(read(folder / "instructions.json")[arm])}</p>')
        for key in ids:
            s = scores[name][key]
            cards[key].append(f"""<article><strong>{name}</strong>
            <small>ROUGE-1 {s['rouge1_f1']:.4f} · {s['words']}단어</small>
            <p>{escape(generations[key]['summary'])}</p></article>""")
    parts.extend(["<details><summary>추가한 지시문 보기</summary>", *prompts, "</details>", NAV])
    for i, key in enumerate(ids, 1):
        c, q = [scores[m+" C"][key]["rouge1_f1"] - scores[m+" D"][key]["rouge1_f1"] for m in ["Claude", "Qwen"]]
        flip = int(c * q < 0 and min(abs(c), abs(q)) > 1e-12)
        parts.append(f"""<section hidden data-diff="{flip}" data-delta="{q}">
        <h2>대화 {i:03d}</h2><p>피드백 효과(C − D) · Claude {c:+.4f} · Qwen {q:+.4f}</p>
        <details><summary>대화 원문 보기</summary><pre>{escape(refs[key]['dialogue'])}</pre></details>
        <article class="ref"><strong>검증 참조 요약</strong><p>{escape(refs[key]['summary'])}</p></article>
        <div class="grid">{''.join(cards[key])}</div></section>""")
    dest = LOGS / HERE.name
    dest.mkdir(mode=0o700, exist_ok=True)
    (dest / "대화별비교.html").write_text("".join(parts) + SCRIPT)


if __name__ == "__main__":
    main()
