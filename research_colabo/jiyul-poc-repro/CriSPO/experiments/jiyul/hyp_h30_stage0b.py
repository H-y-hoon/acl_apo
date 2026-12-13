# H30 stage 0b (design card jiyul-poc-repro/design_cards/H30.md, "0b단계 명세", fixed before results): does the
# length-controlled question signal rank summaries correctly on 300 fresh dialogues? No optimizer, no test data.
#   Dialogues: SAMSum validation minus dev 300 (hyp_h26.dev300) -> random.Random(31).sample(rest, 300).
#   Summaries (Llama :8002, T=0, new): start (guide_len20_copy), plain (config.INITIAL_PROMPT), ex5, H29a s14c0,
#     H29b s4c2; reference points generic (stage-0 sentence) and gold.
#   Question signal and nli: stage-0 code and prompts unchanged (hyp_h30_stage0.questions / answer / match, MiniCheck).
#   Length control: qa = a + b*log(words) fitted on the 5 Llama conditions only; residual means vs start with the
#     paired bootstrap 95% interval (main); pairs within +-3 words of start on the same dialogue, raw difference (aux).
#   Criteria: 1 gold > start (residual, lower > 0); 2 H29b < start (residual, upper < 0); 3 start > generic (raw).
#   ../.venv/bin/python -m experiments.jiyul.hyp_h30_stage0b [--debug]
import json
import math
import os
import random
import statistics
import sys
import time
from types import SimpleNamespace

from datasets import load_dataset
from openai import OpenAI

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_pilot as M
from experiments.jiyul.fewshot_baseline import OUT as FS_OUT, with_examples
from experiments.jiyul.hyp_common import HYP, paired_boot
from experiments.jiyul.hyp_h24 import run_cached
from experiments.jiyul.hyp_h26 import dev300
from experiments.jiyul.hyp_h30_stage0 import GENERIC, H29A, H29B, answer, idf_table, match, pearson, questions, rare_count
from experiments.jiyul.nli_minicheck import MiniCheck
from experiments.summarization.constants import ARTICLE_PLACEHOLDER

OUT = f"{HYP}/H30_stage0b"
LLAMA = ["start", "plain", "ex5", "h29a_s14c0", "h29b_s4c2"]
CONDS = LLAMA + ["generic", "gold"]
PAIR_WORDS = 3


def fresh300():
    ds = load_dataset("knkarthick/samsum")["validation"]
    _, dev_ids = dev300()
    rest = [i for i, r in enumerate(ds["id"]) if r not in set(dev_ids)]
    pick = random.Random(31).sample(rest, 300)
    return [SimpleNamespace(x=ds[i]["dialogue"], y=ds[i]["summary"]) for i in pick], [ds[i]["id"] for i in pick]


def prompts():
    def hist(d, st, j):
        return next(h["prompt"] for h in json.load(open(f"{d}/history.json")) if h["step"] == st and h["j"] == j)
    p0 = json.load(open(f"{M.OUT}/prompts.json"))["P0"]
    ex = [SimpleNamespace(**e) for e in json.load(open(f"{FS_OUT}/summary.json"))["examples"]]
    return {"start": json.load(open(f"{HYP}/H22_copy_words/prompts.json"))["guide_len20_copy"], "ex5": with_examples(p0, ex),
            "h29a_s14c0": hist(H29A, 14, 0), "h29b_s4c2": hist(H29B, 4, 2)}


def summaries(exs, ids, out):
    P = prompts()

    def msg(c, x):
        return C.INITIAL_PROMPT.replace(ARTICLE_PLACEHOLDER, x) if c == "plain" else f"{P[c]}\n\n{x}"  # as Loop.gen / stage 0
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)

    def gen(args):
        c, i = args
        r = task.chat.completions.create(model=C.TASK_MODEL, temperature=0, max_tokens=1024,
                                         messages=[{"role": "user", "content": msg(c, exs[i].x)}])
        return {"text": r.choices[0].message.content or ""}
    done = run_cached(f"{out}/generations.jsonl", {f"{c}|{ids[i]}": (c, i) for c in LLAMA for i in range(len(exs))}, gen, workers=32)
    json.dump(P, open(f"{out}/prompts.json", "w"), indent=1)
    S = {c: [M.extract(done[f"{c}|{ids[i]}"]["text"]) for i in range(len(exs))] for c in LLAMA}
    S["generic"] = [GENERIC] * len(exs)
    S["gold"] = [e.y for e in exs]
    return S


def qa_scores(ids, Q, S, out):  # stage-0 qa_scores over this stage's conditions
    def one(args):
        c, i = args
        qs = [Q[ids[i]]["qa"][j] for j in Q[ids[i]]["kept"]]
        if not qs:
            return {"qa": None}
        ok = match(qs, answer(f"\n<text>\n{S[c][i]}\n</text>\n", qs))
        return {"qa": sum(ok) / len(ok), "ok": ok}
    return run_cached(f"{out}/qa_scores.jsonl", {f"{c}|{ids[i]}": (c, i) for c in CONDS for i in range(len(ids))}, one, workers=64)


def lw(w):
    return math.log(max(w, 1))


def main():
    debug = "--debug" in sys.argv
    cdroot()
    out = OUT + ("_debug" if debug else "")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    exs, ids = fresh300()
    if debug:
        exs, ids = exs[:5], ids[:5]
    json.dump(ids, open(f"{out}/ids.json", "w"))
    S = summaries(exs, ids, out)
    Q = questions(exs, ids, out)
    qa = qa_scores(ids, Q, S, out)
    nli = MiniCheck()
    N = {c: [n["nli"] for n in nli.score([(e.x, S[c][i]) for i, e in enumerate(exs)])] for c in CONDS}
    idf = idf_table(exs)

    rows = {c: [{"i": i, "id": ids[i], "summary": S[c][i], "words": len(S[c][i].split()), "qa": qa[f"{c}|{ids[i]}"]["qa"],
                 "nli": N[c][i], "rare": rare_count(e.x, S[c][i], idf)} for i, e in enumerate(exs)] for c in CONDS}
    fit = [r for c in LLAMA for r in rows[c] if r["qa"] is not None]
    x, y = [lw(r["words"]) for r in fit], [r["qa"] for r in fit]
    mx, my = statistics.mean(x), statistics.mean(y)
    b = sum((u - mx) * (v - my) for u, v in zip(x, y)) / sum((u - mx) ** 2 for u in x)
    a = my - b * mx
    for c in CONDS:
        for r in rows[c]:
            r["resid"] = None if r["qa"] is None else r["qa"] - (a + b * lw(r["words"]))
    json.dump(rows, open(f"{out}/rows.json", "w"))

    def diff(c, key, base="start", idx=None):
        idx = [i for i in (idx if idx is not None else range(len(exs))) if rows[c][i][key] is not None and rows[base][i][key] is not None]
        if len(idx) < 2:
            return {"n": len(idx)}
        u, v = [rows[c][i][key] for i in idx], [rows[base][i][key] for i in idx]
        return {"diff": statistics.mean(u) - statistics.mean(v), "ci95": list(paired_boot(u, v)), "n": len(idx)}

    keys = ["qa", "resid", "nli", "words", "rare"]
    means = {c: {k: statistics.mean(v) if (v := [r[k] for r in rows[c] if r[k] is not None]) else None for k in keys} for c in CONDS}
    vs_start = {c: {k: diff(c, k) for k in ["qa", "resid", "nli", "words"]} for c in CONDS if c != "start"}
    pairs = {c: diff(c, "qa", idx=[i for i in range(len(exs)) if abs(rows[c][i]["words"] - rows["start"][i]["words"]) <= PAIR_WORDS])
             for c in CONDS if c != "start"}
    pooled = [r for c in LLAMA for r in rows[c] if r["resid"] is not None]
    crit = {"1_gold>start_resid": vs_start["gold"]["resid"]["ci95"][0] > 0,
            "2_h29b<start_resid": vs_start["h29b_s4c2"]["resid"]["ci95"][1] < 0,
            "3_start>generic_raw": diff("start", "qa", base="generic")["ci95"][0] > 0}
    summary = {"n_dialogues": len(exs), "fit": {"a": a, "b": b, "n": len(fit), "stage0_b": 0.109}, "means": means, "vs_start": vs_start,
               "pairs_within_3_words": pairs, "start-generic_raw": diff("start", "qa", base="generic"),
               "corr_resid_rare_llama5": {"n": len(pooled), "r": pearson([r["resid"] for r in pooled], [r["rare"] for r in pooled])},
               "questions": {"generated": sum(len(Q[i]["qa"]) for i in ids), "kept": sum(len(Q[i]["kept"]) for i in ids),
                             "dialogues_with_kept": sum(bool(Q[i]["kept"]) for i in ids)},
               "criteria": crit, "minutes": round((time.time() - t0) / 60, 1)}
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    print("fit", summary["fit"], flush=True)
    for c in CONDS:
        print(c, {k: round(v, 3) for k, v in means[c].items() if v is not None}, flush=True)
    print("criteria", json.dumps(crit), flush=True)


if __name__ == "__main__":
    main()
