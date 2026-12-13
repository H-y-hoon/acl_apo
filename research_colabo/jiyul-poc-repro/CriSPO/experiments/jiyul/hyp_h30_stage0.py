# H30 stage 0 (design card jiyul-poc-repro/design_cards/H30.md, "0단계 명세 2026-12-12"): do the label-free
# discrimination and question signals and the faithfulness signal rank existing dev-300 summaries correctly?
# No optimizer call, no test data.
#   Conditions (same dev 300 ids, hyp_h26.dev300): existing Llama summaries start_r1, H26 s9c0, H29a s14c0, H29b s4c2;
#     new Llama summaries plain (config.INITIAL_PROMPT, dialogue at the placeholder) and ex5 (P0 + 5 fixed gold
#     examples, as hyp_h26_stage4); reference points generic ("Two people talk about their plans.") and gold.
#   Discrimination: K candidates = the dialogue + K-1 distractors drawn once (random.Random(30)) from embedding ranks
#     5-50 among SAMSum train+validation dialogues (all-MiniLM-L6-v2 mean pooling, cos <= 0.8, identical texts
#     removed; bge-base-en-v1.5 was tried first: its neighbours at ranks 5-50 all had cos > 0.8, so the cap removed
#     them instead of near-duplicates); K=5 uses
#     the first 4 of the K=10 distractors; candidate order shuffled once per dialogue; speaker names -> A, B, C...
#     in the summary and every dialogue. Qwen (:8004, thinking off, T=0) answers one label 0..K-1; score = the
#     probability of the right label renormalised over the label tokens (top-20 logprobs of the first token), rank,
#     and acc. Embedding discriminator: cos(summary, candidate) rank among the same K.
#   Questions: Qwen writes 5 question-answer pairs from the dialogue (once per dialogue, shared). A question is kept
#     only if it is answered correctly from the dialogue and NOT from common knowledge (no context). Score = share of
#     kept questions whose summary-only answer matches the dialogue answer (Qwen match judge).
#   Faithfulness: MiniCheck nli; existing fabrication readings (H29_stage2 reader labels) where they exist.
#   ../.venv/bin/python -m experiments.jiyul.hyp_h30_stage0 [--debug]
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import threading
import time
import datetime
from types import SimpleNamespace

import torch
from datasets import load_dataset
from openai import OpenAI
from transformers import AutoModel, AutoTokenizer

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_pilot as M
from experiments.jiyul.fewshot_baseline import OUT as FS_OUT, with_examples
from experiments.jiyul.hyp_common import HYP, paired_boot
from experiments.jiyul.hyp_h12 import speakers
from experiments.jiyul.hyp_h24 import checklist_items, jsonl_cache, parse_json, run_cached, score
from experiments.jiyul.hyp_h26 import OUT as H26, dev300
from experiments.jiyul.nli_minicheck import MiniCheck
from experiments.summarization.constants import ARTICLE_PLACEHOLDER

OUT = f"{HYP}/H30_stage0"
H29A, H29B = f"{HYP}/H27_prereg_loop_traj_wide_qwen", f"{HYP}/H27_prereg_loop_wide_qwen"
EXISTING = {"start": (H26, "start_r1"), "h26_s9c0": (H26, "s9c0"), "h29a_s14c0": (H29A, "h29s14c0"), "h29b_s4c2": (H29B, "h29s4c2")}
GENERIC = "Two people talk about their plans."
LLAMA = ["start", "h26_s9c0", "h29a_s14c0", "h29b_s4c2", "plain", "ex5"]
CONDS = LLAMA + ["generic", "gold"]
KS, RANK_LO, RANK_HI, COS_MAX, NQ = (5, 10), 5, 50, 0.8, 5
EMB = "sentence-transformers/all-MiniLM-L6-v2"
QWEN_URL, QWEN = os.environ.get("QWEN_URL", "http://localhost:8004/v1"), "qwen3.8-27b"
qwen = OpenAI(base_url=QWEN_URL, api_key="EMPTY", timeout=1800, max_retries=10)
_lock = threading.Lock()

DISC = """Below is a summary of a conversation, followed by {k} candidate conversations labelled 0 to {last}. Speaker names are replaced by letters.

<summary>
{s}
</summary>

{cands}

Which conversation does the summary describe? Answer with the label only (one digit)."""

QGEN = """Read the conversation and write {n} short questions about it, each with a short answer taken from the conversation. Ask about what is specific to this conversation, not about general knowledge.

<conversation>
{d}
</conversation>

Return JSON only: {{"qa": [{{"q": "...", "a": "..."}}, ...]}}"""

ANSWER = """Answer each question using only the text below. If the text does not contain the answer, write "unknown".
{ctx}
Questions:
{qs}

Return JSON only: {{{keys}}}"""

MATCH = """For each question, does the given answer agree with the reference answer (same meaning; wording may differ)? "unknown" never agrees.

{rows}

Return JSON only: {{{keys}}}"""


def chat(content, max_tokens=800, **kw):
    t0 = time.time()
    r = qwen.chat.completions.create(model=QWEN, messages=[{"role": "user", "content": content}], temperature=0, max_tokens=max_tokens,
                                     extra_body={"chat_template_kwargs": {"enable_thinking": False}}, **kw)
    with _lock, open(f"{HYP}/qwen_usage.jsonl", "a") as f:
        f.write(json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds"), "script": "hyp_h30_stage0.py", "thinking": False,
                            "in": r.usage.prompt_tokens, "out": r.usage.completion_tokens, "sec": round(time.time() - t0, 2),
                            "finish": r.choices[0].finish_reason}) + "\n")
    return r.choices[0]


# ---------- data ----------
def mask(text, names):
    for n, l in sorted(names.items(), key=lambda x: -len(x[0])):
        text = re.sub(rf"(?<!\w){re.escape(n)}(?!\w)", l, text)
    return text


def letters(dialogue):
    sp = sorted(speakers(dialogue), key=dialogue.find)
    return {n: chr(65 + j) for j, n in enumerate(sp)}


def summaries(dev, ids, out, debug):
    S = {}
    for c, (d, key) in EXISTING.items():
        cache = {json.loads(l)["key"]: json.loads(l)["text"] for l in open(f"{d}/dev/generations.jsonl")}
        S[c] = [M.extract(cache[f"{key}|orig|{i}"]) for i in range(len(dev))]
    p0 = json.load(open(f"{M.OUT}/prompts.json"))["P0"]
    ex = [SimpleNamespace(**e) for e in json.load(open(f"{FS_OUT}/summary.json"))["examples"]]
    msgs = {"plain": lambda x: C.INITIAL_PROMPT.replace(ARTICLE_PLACEHOLDER, x), "ex5": lambda x: f"{with_examples(p0, ex)}\n\n{x}"}
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)

    def gen(args):
        c, i = args
        r = task.chat.completions.create(model=C.TASK_MODEL, temperature=0, max_tokens=1024,
                                         messages=[{"role": "user", "content": msgs[c](dev[i].x)}])
        return {"text": r.choices[0].message.content or ""}
    done = run_cached(f"{out}/generations.jsonl", {f"{c}|{ids[i]}": (c, i) for c in msgs for i in range(len(dev))}, gen, workers=32)
    for c in msgs:
        S[c] = [M.extract(done[f"{c}|{ids[i]}"]["text"]) for i in range(len(dev))]
    S["generic"] = [GENERIC] * len(dev)
    S["gold"] = [e.y for e in dev]
    return S


class Embedder:
    def __init__(self):
        self.tok, self.model = AutoTokenizer.from_pretrained(EMB), AutoModel.from_pretrained(EMB).to("cuda").eval()

    @torch.no_grad()
    def __call__(self, texts, bs=128):
        out = []
        for b in range(0, len(texts), bs):
            x = self.tok(texts[b:b + bs], return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
            h, a = self.model(**x).last_hidden_state, x["attention_mask"].unsqueeze(-1).float()
            out.append(torch.nn.functional.normalize((h * a).sum(1) / a.sum(1), dim=-1))  # mean pooling (model card)
        return torch.cat(out)


def distractors(dev, ids, emb, out):
    path = f"{out}/distractors.json"
    if os.path.exists(path):
        return json.load(open(path))
    pool = []
    for split in ["train", "validation"]:
        ds = load_dataset("knkarthick/samsum")[split]
        pool += [(r, d) for r, d in zip(ds["id"], ds["dialogue"]) if d and d.strip()]
    texts, seen = [], set()
    for r, d in pool:
        if d.strip() not in seen:
            seen.add(d.strip())
            texts.append((r, d))
    P = emb([d for _, d in texts])
    Q = emb([e.x for e in dev])
    sims = Q @ P.T
    rng, res = random.Random(30), {}
    for i, e in enumerate(dev):
        order = torch.argsort(sims[i], descending=True).tolist()
        cand = [j for j in order if texts[j][1].strip() != e.x.strip()][:RANK_HI]  # ranks 1..50 without the dialogue itself
        ok = [j for j in cand[RANK_LO - 1:] if sims[i, j] <= COS_MAX]
        pick = rng.sample(ok, max(KS) - 1)
        res[ids[i]] = {"distractors": [texts[j][1] for j in pick], "ids": [texts[j][0] for j in pick],
                       "cos": [round(float(sims[i, j]), 4) for j in pick], "eligible": len(ok)}
        res[ids[i]]["order"] = {str(k): rng.sample(range(k), k) for k in KS}  # position of each candidate (0 = the dialogue)
    json.dump(res, open(path, "w"), indent=1)
    return res


# ---------- discrimination ----------
def candidates(e, dis, k):
    raw = [e.x] + dis["distractors"][:k - 1]
    masked = [mask(d, letters(d)) for d in raw]
    order = dis["order"][str(k)]  # order[pos] = candidate index shown at label pos
    return [masked[j] for j in order], order.index(0)


def disc_qwen(dev, ids, D, S, out):
    jobs = {}
    for c in CONDS:
        for i, e in enumerate(dev):
            for k in KS:
                jobs[f"{c}|{k}|{ids[i]}"] = (c, i, k)

    def one(args):
        c, i, k = args
        e = dev[i]
        cands, right = candidates(e, D[ids[i]], k)
        body = "\n\n".join(f"<conversation label=\"{p}\">\n{d}\n</conversation>" for p, d in enumerate(cands))
        ch = chat(DISC.format(k=k, last=k - 1, s=mask(S[c][i], letters(e.x)), cands=body), max_tokens=1, logprobs=True, top_logprobs=20)
        lp = {t.token.strip(): t.logprob for t in ch.logprobs.content[0].top_logprobs}
        p = [math.exp(lp[str(j)]) if str(j) in lp else 0.0 for j in range(k)]
        z = sum(p) or 1.0
        p = [x / z for x in p]
        rank = 1 + sum(x > p[right] for x in p) + 0.5 * sum(x == p[right] for j, x in enumerate(p) if j != right)
        return {"prob": p[right], "rank": rank, "acc": float(rank == 1), "answer": ch.message.content}
    return run_cached(f"{out}/disc_qwen.jsonl", jobs, one, workers=64)


def disc_emb(dev, ids, D, S, emb):
    res, cv = {}, {}
    for k in KS:
        for i, e in enumerate(dev):
            cands, right = candidates(e, D[ids[i]], k)
            cv[(k, i)] = (emb(cands), right)
    for c in CONDS:
        sv = emb([mask(S[c][i], letters(e.x)) for i, e in enumerate(dev)])
        for k in KS:
            for i, e in enumerate(dev):
                P, right = cv[(k, i)]
                cs = (P @ sv[i]).tolist()
                rank = 1 + sum(x > cs[right] for x in cs)
                res[f"{c}|{k}|{ids[i]}"] = {"rank": rank, "acc": float(rank == 1), "rr": 1 / rank}
    return res


# ---------- questions ----------
def answer(ctx, qs):
    keys = ", ".join(f'"{j + 1}": "..."' for j in range(len(qs)))
    text = chat(ANSWER.format(ctx=ctx, qs="\n".join(f"{j + 1}. {q['q']}" for j, q in enumerate(qs)), keys=keys)).message.content
    a = parse_json(text) or {}
    return [str(a.get(str(j + 1), "unknown")) for j in range(len(qs))]


def match(qs, ans):
    rows = "\n\n".join(f"{j + 1}. Question: {q['q']}\nReference answer: {q['a']}\nGiven answer: {a}" for j, (q, a) in enumerate(zip(qs, ans)))
    v = parse_json(chat(MATCH.format(rows=rows, keys=", ".join(f'"{j + 1}": "yes|no"' for j in range(len(qs))))).message.content) or {}
    return [str(v.get(str(j + 1), "no")).lower().startswith("y") for j in range(len(qs))]


def questions(dev, ids, out):
    def one(i):
        d = dev[i].x
        qa = (parse_json(chat(QGEN.format(n=NQ, d=d)).message.content) or {}).get("qa") or []
        qa = [q for q in qa if isinstance(q, dict) and q.get("q") and q.get("a")][:NQ]
        if not qa:
            return {"qa": [], "kept": []}
        ok_d = match(qa, answer(f"\n<text>\n{d}\n</text>\n", qa))
        ok_0 = match(qa, answer("\n(no text is given; use general knowledge only)\n", qa))
        return {"qa": qa, "dialogue_ok": ok_d, "common_ok": ok_0, "kept": [j for j in range(len(qa)) if ok_d[j] and not ok_0[j]]}
    return run_cached(f"{out}/questions.jsonl", {ids[i]: i for i in range(len(dev))}, one, workers=64)


def qa_scores(dev, ids, Q, S, out):
    def one(args):
        c, i = args
        qs = [Q[ids[i]]["qa"][j] for j in Q[ids[i]]["kept"]]
        if not qs:
            return {"qa": None}
        ok = match(qs, answer(f"\n<text>\n{S[c][i]}\n</text>\n", qs))
        return {"qa": sum(ok) / len(ok), "ok": ok}
    return run_cached(f"{out}/qa_scores.jsonl", {f"{c}|{ids[i]}": (c, i) for c in CONDS for i in range(len(dev))}, one, workers=64)


# ---------- covariates ----------
def outcome_verdicts(dev, ids):
    """Outcome slot present/missing/wrong from existing checklist verdicts: Sonnet (H26 folder) and Qwen (H29 folders)."""
    items = {json.loads(l)["key"]: checklist_items(json.loads(l)["checklist"] or {}) for l in open(f"{H26}/dev/checklists.jsonl")}
    res = {}
    for judge, folder, conds in [("sonnet", H26, ["start", "h26_s9c0"]), ("qwen", H29A, ["start", "h29a_s14c0"]), ("qwen", H29B, ["h29b_s4c2"])]:
        ver = jsonl_cache(f"{folder}/dev/verdicts.jsonl")
        cache = {json.loads(l)["key"]: json.loads(l)["text"] for l in open(f"{folder}/dev/generations.jsonl")}
        for c in conds:
            key = EXISTING[c][1]
            for i in range(len(dev)):
                s = M.extract(cache[f"{key}|orig|{i}"])
                v = ver.get(hashlib.sha256(f"{ids[i]}|{s}".encode()).hexdigest()[:16])
                sc = score(items[ids[i]], v["verdict"]) if v else None
                if sc and sc["outcome"] is not None:
                    res[(judge, c, i)] = sc["outcome"]
    return res


def idf_table(dev):
    docs = list(load_dataset("knkarthick/samsum")["train"]["dialogue"]) + [e.x for e in dev]
    df = {}
    for d in docs:
        for w in set(re.findall(r"[a-z']+", (d or "").lower())):
            df[w] = df.get(w, 0) + 1
    return {w: math.log(len(docs) / n) for w, n in df.items()}


def rare_count(dialogue, summary, idf, top=10):
    names = {w.lower() for n in speakers(dialogue) for w in n.split()}
    dw = {w for w in re.findall(r"[a-z']+", dialogue.lower()) if w not in names and len(w) > 2}
    rare = set(sorted(dw, key=lambda w: -idf.get(w, 0))[:top])
    return len(rare & set(re.findall(r"[a-z']+", summary.lower())))


def name_count(dialogue, summary):
    return sum(bool(re.search(rf"(?<!\w){re.escape(n)}(?!\w)", summary)) for n in speakers(dialogue))


def pearson(x, y):
    mx, my = statistics.mean(x), statistics.mean(y)
    sx, sy = math.sqrt(sum((a - mx) ** 2 for a in x)), math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else None


def resid(y, x):
    mx, my = statistics.mean(x), statistics.mean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sxx if sxx else 0
    return [c - my - b * (a - mx) for a, c in zip(x, y)]


def corr(rows, sig, cov):
    r = [x for x in rows if x.get(sig) is not None and x.get(cov) is not None]
    if len(r) < 3:
        return None
    s, c, w = [x[sig] for x in r], [x[cov] for x in r], [x["words"] for x in r]
    return {"n": len(r), "r": pearson(s, c), "partial_words": pearson(resid(s, w), resid(c, w))}


def main():
    debug = "--debug" in sys.argv
    cdroot()
    out = OUT + ("_debug" if debug else "")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    dev, ids = dev300()
    if debug:
        dev, ids = dev[:5], ids[:5]
    S = summaries(dev, ids, out, debug)
    emb = Embedder()
    D = distractors(dev, ids, emb, out)
    dq = disc_qwen(dev, ids, D, S, out)
    de = disc_emb(dev, ids, D, S, emb)
    Q = questions(dev, ids, out)
    qa = qa_scores(dev, ids, Q, S, out)
    nli = MiniCheck()
    N = {c: [n["nli"] for n in nli.score([(e.x, S[c][i]) for i, e in enumerate(dev)])] for c in CONDS}
    ov, idf = outcome_verdicts(dev, ids), idf_table(dev)

    rows = {c: [] for c in CONDS}
    for c in CONDS:
        for i, e in enumerate(dev):
            r = {"i": i, "id": ids[i], "summary": S[c][i], "words": len(S[c][i].split()), "nli": N[c][i],
                 "qa": qa[f"{c}|{ids[i]}"]["qa"], "names": name_count(e.x, S[c][i]), "rare": rare_count(e.x, S[c][i], idf)}
            for k in KS:
                q = dq[f"{c}|{k}|{ids[i]}"]
                r |= {f"q{k}_prob": q["prob"], f"q{k}_acc": q["acc"], f"q{k}_rank": q["rank"],
                      f"e{k}_acc": de[f"{c}|{k}|{ids[i]}"]["acc"], f"e{k}_rr": de[f"{c}|{k}|{ids[i]}"]["rr"]}
            for judge in ["sonnet", "qwen"]:
                r[f"outcome_{judge}"] = ov.get((judge, c, i))
            rows[c].append(r)
    json.dump(rows, open(f"{out}/rows.json", "w"))

    keys = [f"q{k}_{m}" for k in KS for m in ["prob", "acc"]] + [f"e{k}_{m}" for k in KS for m in ["acc", "rr"]] + ["qa", "nli", "words", "names", "rare"]
    means = {c: {k: statistics.mean(v) if (v := [r[k] for r in rows[c] if r[k] is not None]) else None for k in keys} for c in CONDS}

    def diff(a, b, k):
        idx = [i for i in range(len(dev)) if rows[a][i][k] is not None and rows[b][i][k] is not None]
        x, y = [rows[a][i][k] for i in idx], [rows[b][i][k] for i in idx]
        return {"diff": statistics.mean(x) - statistics.mean(y), "ci95": list(paired_boot(x, y)), "n": len(idx)}
    vs_start = {c: {k: diff(c, "start", k) for k in keys} for c in CONDS if c != "start"}
    vs_generic = {"start": {k: diff("start", "generic", k) for k in keys}}

    pooled = [r for c in LLAMA for r in rows[c]]
    sigs = ["q5_prob", "q10_prob", "e5_rr", "e10_rr", "qa"]
    corrs = {s: {"names": corr(pooled, s, "names"), "rare": corr(pooled, s, "rare"),
                 "outcome_sonnet(start,s9c0)": corr(pooled, s, "outcome_sonnet"),
                 "outcome_qwen(start,h29a,h29b)": corr(pooled, s, "outcome_qwen")} for s in sigs}

    fab = {}
    sp = f"{HYP}/H29_stage2"
    if os.path.exists(f"{sp}/key.json") and not debug:
        key = json.load(open(f"{sp}/key.json"))
        names = {"start": "start", "h29a": "h29a_s14c0", "h29b": "h29b_s4c2"}
        for l in open(f"{sp}/reader_labels.jsonl"):
            x = json.loads(l)
            c = names.get(key[x["id"]]["cond"], key[x["id"]]["cond"])
            fab.setdefault(c, {}).setdefault(x["label"], 0)
            fab[c][x["label"]] += 1

    def ok(d):
        return d["ci95"][0] > 0
    crit = {}
    for s in sigs:
        crit[f"1_{s}"] = ok(diff("gold", "start", s)) and ok(diff("start", "generic", s))
        crit[f"2_{s}"] = ok(vs_start["ex5"][s])
    crit["3_nli_h29b<start"] = vs_start["h29b_s4c2"]["nli"]["ci95"][1] < 0
    usage = [json.loads(l) for l in open(f"{HYP}/qwen_usage.jsonl") if '"hyp_h30_stage0.py"' in l]
    summary = {"n_dialogues": len(dev), "means": means, "vs_start": vs_start, "vs_generic": vs_generic, "correlations": corrs,
               "fabrication_reader_H29_stage2": fab, "criteria": crit,
               "questions": {"generated": sum(len(Q[i]["qa"]) for i in ids), "kept": sum(len(Q[i]["kept"]) for i in ids),
                             "dialogues_with_kept": sum(bool(Q[i]["kept"]) for i in ids)},
               "distractors": {"eligible_min": min(D[i]["eligible"] for i in ids), "cos_mean": statistics.mean(c for i in ids for c in D[i]["cos"])},
               "embedder": EMB, "qwen_calls_total_in_log": len(usage), "qwen_tokens_in_log": sum(u["in"] + u["out"] for u in usage),
               "minutes": round((time.time() - t0) / 60, 1)}
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    for c in CONDS:
        print(c, {k: round(v, 3) for k, v in means[c].items() if v is not None}, flush=True)
    print("criteria", json.dumps(crit), flush=True)


if __name__ == "__main__":
    main()
