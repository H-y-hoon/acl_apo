# H31 stage 0 (design card jiyul-poc-repro/design_cards/H31.md, "0단계", fixed before results): does a "central
# question" score treat short gold-style summaries as on par with long ones? Dev 300 only, no optimizer, no test data.
#   Central questions: Qwen (:8004, thinking off, T=0) sees the dialogue only and writes 2 questions whose answers a
#     person who has not seen the conversation must know to understand what happened (no words such as outcome /
#     decision / end in the prompt). Filter and scoring are H30 stage 0's (hyp_h30_stage0.answer / match): a question
#     is kept if answered correctly from the dialogue and not from common knowledge; C = share of kept questions the
#     summary-only answer gets right.
#   Summaries: existing plain, ex5, start (guide_len20_copy = H26 start_r1), H29b s4c2, generic, gold (H30_stage0),
#     s6c1 (H30_loop dev); new Llama dev outputs (T=0) of the OPRO and CriSPO final prompts (*_qwen_plain summary.json).
#   Side by side: H30 stage-0 qa (all-facts questions) for the same summaries; opro / crispo scored here with the
#     H30 stage-0 questions.
#   Position of a kept central question: the dialogue line sharing the most content words with its answer (ties:
#     first), as a fraction of the dialogue lines -> first / middle / last third.
#   Criteria: 1 gold - plain C lower > -0.05; 2 generic - plain C upper < -0.2; 3 crispo - s6c1 and opro - s6c1 C
#     lower > -0.05 (point estimates reported too).
#   --q1 (change 1, card "변경 1", fixed before results): one central question per dialogue, "the question whose
#     answer that person must know first"; everything else unchanged (score name C1). Output H31_stage0_q1; the OPRO /
#     CriSPO dev generations and their H30-question scores are copied from H31_stage0 (same keys, same outputs).
#   ../.venv/bin/python -m experiments.jiyul.hyp_h31_stage0 [--q1] [--debug]
import shutil
import json
import os
import re
import statistics
import sys
import time

from openai import OpenAI

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_pilot as M
from experiments.jiyul.hyp_common import HYP, paired_boot
from experiments.jiyul.hyp_h24 import jsonl_cache, parse_json, run_cached
from experiments.jiyul.hyp_h26 import dev300
from experiments.jiyul.hyp_h30 import OUT as LOOP, message
from experiments.jiyul.hyp_h30_stage0 import OUT as S0, answer, chat, match

OUT = f"{HYP}/H31_stage0"
CMP = f"{HYP}/../compare_sonnet46_llama8b"
OLD = ["plain", "ex5", "start", "h29b_s4c2", "generic", "gold"]
CONDS = ["plain", "s6c1", "opro", "crispo", "ex5", "start", "h29b_s4c2", "generic", "gold"]
NC = 2

CQGEN = """Read the conversation. Someone who has not seen it wants to know what happened in it. Write {n} short questions whose answers that person must know to understand what happened, each with a short answer taken from the conversation.

<conversation>
{d}
</conversation>

Return JSON only: {{"qa": [{{"q": "...", "a": "..."}}, ...]}}"""

CQGEN1 = """Read the whole conversation. Someone who has not seen it wants to know what happened in it. Write the one short question whose answer that person must know first to understand what happened, with a short answer taken from the conversation.

<conversation>
{d}
</conversation>

Return JSON only: {{"qa": [{{"q": "...", "a": "..."}}]}}"""
Q1 = "--q1" in __import__("sys").argv
if Q1:
    CQGEN, NC = CQGEN1, 1

STOP = set("a an the and or but to of in on at for with is are was were be been it this that i you he she we they me him her us them my your his our their do does did not no yes so just will would can could have has had what who when where why how".split())


def central(dev, ids, out):
    def one(i):
        d = dev[i].x
        qa = (parse_json(chat(CQGEN.format(n=NC, d=d)).message.content) or {}).get("qa") or []
        qa = [q for q in qa if isinstance(q, dict) and q.get("q") and q.get("a")][:NC]
        if not qa:
            return {"qa": [], "kept": []}
        ok_d = match(qa, answer(f"\n<text>\n{d}\n</text>\n", qa))
        ok_0 = match(qa, answer("\n(no text is given; use general knowledge only)\n", qa))
        return {"qa": qa, "dialogue_ok": ok_d, "common_ok": ok_0, "kept": [j for j in range(len(qa)) if ok_d[j] and not ok_0[j]]}
    return run_cached(f"{out}/central_questions.jsonl", {ids[i]: i for i in range(len(dev))}, one, workers=64)


def score_with(Q, dev, ids, S, out, name, conds):
    def one(args):
        c, i = args
        qs = [Q[ids[i]]["qa"][j] for j in Q[ids[i]]["kept"]]
        if not qs:
            return {"score": None}
        ok = match(qs, answer(f"\n<text>\n{S[c][i]}\n</text>\n", qs))
        return {"score": sum(ok) / len(ok), "ok": ok}
    return run_cached(f"{out}/{name}.jsonl", {f"h31{c}|{ids[i]}": (c, i) for c in conds for i in range(len(dev))}, one, workers=64)


def words(t):
    return {w for w in re.findall(r"[a-z0-9']+", t.lower()) if w not in STOP}


def position(dialogue, ans):
    lines = [l for l in dialogue.split("\n") if l.strip()]
    a = words(ans)
    ov = [len(a & words(l.split(":", 1)[-1])) for l in lines]
    if not a or max(ov) == 0:
        return None
    j = ov.index(max(ov))
    f = j / len(lines)
    return "first" if f < 1 / 3 else "middle" if f < 2 / 3 else "last"


def main():
    debug = "--debug" in sys.argv
    cdroot()
    out = OUT + ("_q1" if Q1 else "") + ("_debug" if debug else "")
    os.makedirs(out, exist_ok=True)
    if Q1:
        for name in ["generations.jsonl", "qa_scores_h30q.jsonl"]:
            src = f"{OUT}{'_debug' if debug else ''}/{name}"
            if not os.path.exists(f"{out}/{name}"):
                shutil.copy(src, f"{out}/{name}")
    t0 = time.time()
    dev, ids = dev300()
    n = 6 if debug else len(dev)
    dev, ids = dev[:n], ids[:n]
    old = json.load(open(f"{S0}/rows.json"))
    S = {c: [r["summary"] for r in old[c][:n]] for c in OLD}
    assert all(old["plain"][i]["id"] == ids[i] for i in range(n))
    g = jsonl_cache(f"{LOOP}/dev/generations.jsonl")
    S["s6c1"] = [M.extract(g[f"h30s6c1|{i}"]["text"]) for i in ids]
    prompts = {m: json.load(open(f"{CMP}/{m}_15steps_seed42_qwen_plain/summary.json"))["final_prompt"] for m in ["opro", "crispo"]}
    json.dump(prompts, open(f"{out}/prompts.json", "w"), indent=1)
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)

    def gen(args):
        c, i = args
        r = task.chat.completions.create(model=C.TASK_MODEL, temperature=0, max_tokens=1024,
                                         messages=[{"role": "user", "content": message(prompts[c], dev[i].x)}])
        return {"text": r.choices[0].message.content or ""}
    done = run_cached(f"{out}/generations.jsonl", {f"h31{c}|{ids[i]}": (c, i) for c in prompts for i in range(n)}, gen, workers=32)
    for c in prompts:
        S[c] = [M.extract(done[f"h31{c}|{ids[i]}"]["text"]) for i in range(n)]

    CQ = central(dev, ids, out)
    cs = score_with(CQ, dev, ids, S, out, "central_scores", CONDS)
    # H30 qa: existing for OLD (H30_stage0 rows) and s6c1 (H30_loop qa_scores); new for opro / crispo
    Q0 = jsonl_cache(f"{S0}/questions.jsonl")
    qa_new = score_with(Q0, dev, ids, S, out, "qa_scores_h30q", ["opro", "crispo"])
    loop_qa = jsonl_cache(f"{LOOP}/dev/qa_scores.jsonl")
    QA = {c: [old[c][i]["qa"] for i in range(n)] for c in OLD}
    QA["s6c1"] = [loop_qa[f"h30s6c1|{i}"]["qa"] for i in ids]
    for c in ["opro", "crispo"]:
        QA[c] = [qa_new[f"h31{c}|{ids[i]}"]["score"] for i in range(n)]

    rows = {c: [{"i": i, "id": ids[i], "summary": S[c][i], "words": len(S[c][i].split()), "C": cs[f"h31{c}|{ids[i]}"]["score"],
                 "qa": QA[c][i]} for i in range(n)] for c in CONDS}
    json.dump(rows, open(f"{out}/rows.json", "w"))

    def diff(a, b, k):
        idx = [i for i in range(n) if rows[a][i][k] is not None and rows[b][i][k] is not None]
        x, y = [rows[a][i][k] for i in idx], [rows[b][i][k] for i in idx]
        return {"diff": statistics.mean(x) - statistics.mean(y), "ci95": list(paired_boot(x, y)), "n": len(idx)}
    means = {c: {k: statistics.mean(v) for k in ["C", "qa", "words"] if (v := [r[k] for r in rows[c] if r[k] is not None])} for c in CONDS}
    vs_plain = {c: {k: diff(c, "plain", k) for k in ["C", "qa", "words"]} for c in CONDS if c != "plain"}
    vs_s6c1 = {c: diff(c, "s6c1", "C") for c in ["opro", "crispo"]}
    crit = {"1_gold-plain_C_lower>-0.05": vs_plain["gold"]["C"]["ci95"][0] > -0.05,
            "2_generic-plain_C_upper<-0.2": vs_plain["generic"]["C"]["ci95"][1] < -0.2,
            "3_crispo-s6c1_C_lower>-0.05": vs_s6c1["crispo"]["ci95"][0] > -0.05,
            "3_opro-s6c1_C_lower>-0.05": vs_s6c1["opro"]["ci95"][0] > -0.05}
    pos = {"first": 0, "middle": 0, "last": 0, None: 0}
    for i in range(n):
        q = CQ[ids[i]]
        for j in q["kept"]:
            pos[position(dev[i].x, q["qa"][j]["a"])] += 1
    qstat = {"generated": sum(len(CQ[i]["qa"]) for i in ids), "kept": sum(len(CQ[i]["kept"]) for i in ids),
             "dialogues_with_kept": sum(bool(CQ[i]["kept"]) for i in ids)}
    gen_keys = [json.loads(l)["key"] for l in open(f"{out}/generations.jsonl")]
    summary = {"n": n, "questions": qstat, "position": {str(k): v for k, v in pos.items()}, "means": means, "vs_plain": vs_plain,
               "vs_s6c1_C": vs_s6c1, "criteria": crit,
               "cache_keys": {"generations": len(gen_keys), "non_h31": sum(not k.startswith("h31") for k in gen_keys)},
               "minutes": round((time.time() - t0) / 60, 1)}
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    print("means", json.dumps({c: {k: round(v, 3) for k, v in m.items()} for c, m in means.items()}), flush=True)
    print("vs_plain_C", json.dumps({c: [round(d["C"]["diff"], 3)] + [round(x, 3) for x in d["C"]["ci95"]] for c, d in vs_plain.items()}), flush=True)
    print("vs_s6c1_C", json.dumps({c: [round(d["diff"], 3)] + [round(x, 3) for x in d["ci95"]] for c, d in vs_s6c1.items()}), flush=True)
    print("criteria", json.dumps(crit), "questions", json.dumps(qstat), "position", json.dumps(summary["position"]), flush=True)
    print("minutes", summary["minutes"], "cache", summary["cache_keys"], flush=True)


if __name__ == "__main__":
    main()
