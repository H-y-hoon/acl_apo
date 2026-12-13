# Label-free signal check, QA (quiz) score (spec 10.34; design: critic-apo-novelty/reports/질의응답 검증 실험 설계안.md). No loop.
# Phase "questions": gpt-oss-20b reads each SAMSum validation dialogue and writes 8 factual questions with short answers
# (design 4.1). It runs while the Llama server is down (one model on the GPU at a time).
# Phase "score": Llama answers the quizzes from the dialogue (filter), from nothing (empty baseline) and from each of the
# 11 summaries of info_gain_check cut to 16/32/64 tokens; answers are scored by token F1 and judged by design 5.4.
#   python -m experiments.jiyul.qa_score_check --phase questions|score [--debug]
import argparse
import collections
import json
import os
import re
import string
from concurrent.futures import ThreadPoolExecutor

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from openai import OpenAI
from rouge_score.rouge_scorer import RougeScorer
from tokenizers import Tokenizer

from experiments import cdroot
from crispo.llms.openai_compat import OpenAICompatLLM
from experiments.jiyul import config as C
from experiments.jiyul.info_gain_check import GENUINE, speakers, spearman
from experiments.samsum.dataset import load_samsum

QUIZ_URL = os.environ.get("QUIZ_URL", "http://localhost:8003/v1")
QUIZ_MODEL = "gpt-oss-20b"
N_QUESTIONS = 8  # design 5.3
QUIZ_PROMPT = """Read the conversation below and write {n} factual questions about it, each with a short answer.

Rules:
- The answer must be a short phrase (1-5 words) copied from the conversation's own wording.
- No yes/no questions.
- Ask about the main points first (what was decided or planned, why, when), then cover the rest of the conversation evenly.
- Mark each question "key" if it is about a main point, otherwise "detail".

Return only a JSON list, nothing else, in this form:
[{{"question": "...", "answer": "...", "type": "key"}}, ...]

The conversation:
{dialogue}"""


def parse(text):
    """The JSON list of {question, answer, type}, or [] if the output is not one."""
    m = re.search(r"\[.*\]", text or "", re.S)
    try:
        items = json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        return []
    return [q for q in items if isinstance(q, dict) and q.get("question") and q.get("answer")]


def make_quiz(client, dialogue):
    r = client.chat.completions.create(
        model=QUIZ_MODEL, temperature=0, max_tokens=4096, reasoning_effort="low",
        messages=[{"role": "user", "content": QUIZ_PROMPT.format(n=N_QUESTIONS, dialogue=dialogue)}])
    return r.choices[0].message.content, r.choices[0].finish_reason


def questions(dev, save_dir):
    client = OpenAI(base_url=QUIZ_URL, api_key="EMPTY", timeout=600)
    with ThreadPoolExecutor(16) as pool:
        outs = list(pool.map(lambda e: make_quiz(client, e.x), dev))
    with open(f"{save_dir}/questions.jsonl", "w") as f:
        for i, (raw, finish) in enumerate(outs):
            f.write(json.dumps({"i": i, "questions": parse(raw), "finish": finish, "raw": raw}) + "\n")
    counts = [len(parse(raw)) for raw, _ in outs]
    print(f"dialogues {len(dev)}, unparsed {counts.count(0)}, questions per dialogue {sum(counts) / len(counts):.2f}, "
          f"truncated {sum(f == 'length' for _, f in outs)}")


BUDGETS = (16, 32, 64)  # design 4.4; 32 is the judged one
KEEP_F1 = 0.5  # filter: a question the answerer misses even with the whole dialogue is dropped (design 4.1)
MIN_KEPT = 3  # dialogues with fewer kept questions leave the analysis
SUMMARIES = "data/experiments/jiyul/info_gain_check/summaries.csv"
ANSWER_PROMPT = """Answer each question using only the text below. If the text does not contain the answer, write "unanswerable".
Answer each with a short phrase. Return only a JSON list of {n} strings, one per question, in order.

The text:
{text}

The questions:
{questions}"""


def normalize(t):  # SQuAD: lower case, drop punctuation, articles and extra spaces
    t = "".join(c for c in t.lower() if c not in set(string.punctuation))
    return " ".join(w for w in t.split() if w not in ("a", "an", "the"))


def f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g or p == ["unanswerable"]:
        return 0.0
    same = sum((collections.Counter(p) & collections.Counter(g)).values())
    return 0.0 if same == 0 else 2 * same / (len(p) + len(g))


def lenient(pred, gold):  # report only: every gold word appears in the answer (design 4.3)
    p, g = set(normalize(pred).split()), normalize(gold).split()
    return float(bool(g) and "unanswerable" not in p and all(w in p for w in g))


def parse_answers(text, n):
    """n answer strings from a JSON list, or from numbered lines; None if neither gives n."""
    m = re.search(r"\[.*\]", text or "", re.S)
    try:  # Llama sometimes leaves unanswerable unquoted inside the list
        out = json.loads(re.sub(r"(?<=[\[,])\s*unanswerable\s*(?=[,\]])", ' "unanswerable"', m.group(0))) if m else None
    except json.JSONDecodeError:
        out = None
    if not (isinstance(out, list) and len(out) == n):
        out = re.findall(r"^\s*\d+[.)]\s*(.*)$", text or "", re.M)
    return [str(a) for a in out] if len(out) == n else None


class Answerer:
    def __init__(self):
        self.llm = OpenAICompatLLM(C.TASK_MODEL, C.TASK_URL, C.TASK_TOKENIZER, max_new_tokens=512, temperature=0.0)

    def __call__(self, text, qs):
        listing = "\n".join(f"{k + 1}. {q['question']}" for k, q in enumerate(qs))
        return parse_answers(self.llm.generate(ANSWER_PROMPT.format(n=len(qs), text=text or "(empty)", questions=listing)), len(qs))


def answer_all(jobs, path):
    """Answers for (i, text) jobs, cached in a JSONL file so a rescore makes no calls."""
    cache = {}
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            cache[(r["i"], r["text"])] = r["answers"]
    todo = sorted({j for j in jobs if j not in cache})
    answerer = Answerer()
    with ThreadPoolExecutor(16) as pool:
        outs = list(pool.map(lambda j: answerer(j[1], jobs[j]), todo))
    with open(path, "a") as f:
        for (i, text), a in zip(todo, outs):
            cache[(i, text)] = a
            f.write(json.dumps({"i": i, "text": text, "answers": a}) + "\n")
    return cache


def score(dev, save_dir, quiz_dir):
    tok = Tokenizer.from_file(C.TASK_TOKENIZER)
    quiz = {r["i"]: r["questions"] for r in map(json.loads, open(f"{quiz_dir}/questions.jsonl")) if r["i"] < len(dev)}
    rows = [r for r in pd.read_csv(SUMMARIES, keep_default_na=False).to_dict("records") if r["i"] < len(dev)]
    for r in rows:
        ids = tok.encode(r["summary"], add_special_tokens=False).ids
        r["s_tokens"] = len(ids)
        r.update({f"text{n}": tok.decode(ids[:n]) for n in BUDGETS})

    # 1. filter with the whole dialogue
    full = answer_all({(i, dev[i].x): quiz[i] for i in quiz}, f"{save_dir}/answers_dialogue.jsonl")
    kept, filt = {}, []
    for i, qs in quiz.items():
        a = full[(i, dev[i].x)] or [""] * len(qs)
        keep = [q for q, x in zip(qs, a) if f1(x, q["answer"]) >= KEEP_F1]
        filt.append({"i": i, "n_questions": len(qs), "n_kept": len(keep), "d_tokens": len(tok.encode(dev[i].x).ids)})
        if len(keep) >= MIN_KEPT:
            kept[i] = keep
    filt = pd.DataFrame(filt)

    # 2. answer from nothing and from every cut summary (identical texts share one call)
    jobs = {(i, ""): qs for i, qs in kept.items()}
    jobs.update({(r["i"], r[f"text{n}"]): kept[r["i"]] for r in rows if r["i"] in kept for n in BUDGETS})
    ans = answer_all(jobs, f"{save_dir}/answers.jsonl")

    def qa(i, text, pick=lambda q: True):
        qs, a = kept[i], ans[(i, text)]
        idx = [k for k, q in enumerate(qs) if pick(q)]
        if not idx:
            return np.nan, np.nan, np.nan, np.nan
        a = a or [""] * len(qs)  # unparsable output: no answers
        return (np.mean([f1(a[k], qs[k]["answer"]) for k in idx]), np.mean([f1(a[k], qs[k]["answer"]) == 1 for k in idx]),
                np.mean([lenient(a[k], qs[k]["answer"]) for k in idx]),
                np.mean([normalize(a[k]) in ("unanswerable", "") for k in idx]))

    no_name = lambda i: (lambda q: normalize(q["answer"]) not in {normalize(n) for n in speakers(dev[i].x)})
    is_key = lambda q: q.get("type") == "key"
    rouge = RougeScorer(["rouge1"], use_stemmer=True)
    out = []
    for r in rows:
        i = r["i"]
        if i not in kept:
            continue
        empty, empty_noname, empty_key = qa(i, "")[0], qa(i, "", no_name(i))[0], qa(i, "", is_key)[0]
        o = {"kind": r["kind"], "i": i, "s_tokens": r["s_tokens"], "empty_f1": empty,
             "rouge1": rouge.score(dev[i].y, r["summary"])["rouge1"].fmeasure,
             "rouge1_32": rouge.score(dev[i].y, r["text32"])["rouge1"].fmeasure,
             "L_minus": -r["s_tokens"], "L_plus": min(r["s_tokens"], 32)}
        for n in BUDGETS:
            f, em, len_, un = qa(i, r[f"text{n}"])
            o.update({f"qa{n}": f - empty, f"em{n}": em, f"lenient{n}": len_, f"unans{n}": un})
        o["qa_avg"] = np.mean([o[f"qa{n}"] for n in BUDGETS])
        o["qa32_noname"] = qa(i, r["text32"], no_name(i))[0] - empty_noname
        o["qa32_key"] = qa(i, r["text32"], is_key)[0] - empty_key
        o["qa32_per_token"] = o["qa32"] / min(r["s_tokens"], 32) if r["s_tokens"] else np.nan
        out.append(o)
    df = pd.DataFrame(out)

    diag = {"dialogues": len(dev), "dialogues_kept": len(kept), "questions": int(filt.n_questions.sum()),
            "questions_kept_share": float(filt.n_kept.sum() / filt.n_questions.sum()),
            "kept_share_by_dialogue_length_tercile": {str(k): float(v) for k, v in filt.assign(
                t=pd.qcut(filt.d_tokens, 3, labels=["short", "mid", "long"])).groupby("t", observed=True).apply(
                lambda d: d.n_kept.sum() / d.n_questions.sum()).items()},
            "unparsable_answers": sum(v is None for v in ans.values()) + sum(full[k] is None for k in full),
            "name_answer_share": float(np.mean([not no_name(i)(q) for i, qs in kept.items() for q in qs])),
            "answer_position": answer_positions(dev, kept)}
    return df, diag


def answer_positions(dev, kept):
    """Relative position (0 start, 1 end) in the dialogue where each kept answer first appears (design 5.5)."""
    pos = []
    for i, qs in kept.items():
        x = dev[i].x.lower()
        pos += [x.find(q["answer"].lower()) / len(x) for q in qs if q["answer"].lower() in x]
    return {"found": len(pos), "quartiles": [float(np.percentile(pos, p)) for p in (25, 50, 75)]} if pos else {}


def per_dialogue(df, col, ref="rouge1"):
    """Spearman of col with ref over the genuine kinds, per dialogue (NaN where either is constant)."""
    g = df[df.kind.isin(GENUINE)]
    return g.groupby("i").apply(lambda d: spearman(d[ref], d[col]))


def residual_spearman(g):
    """Row-level Spearman of qa32 and ROUGE-1 after removing log length from both (design 5.4, Q-A 3)."""
    x = np.log(g.s_tokens.clip(lower=1))
    res = lambda y: y - np.polyval(np.polyfit(x, y, 1), x)
    return spearman(res(g.qa32), res(g.rouge1))


def stats(df):
    """Every quantity the pass criteria (design 5.4) read, from one (possibly resampled) score table."""
    m = df.groupby("kind").mean(numeric_only=True)
    g = m.loc[GENUINE]
    below = lambda k, f: m.loc[k, f] - min(m.loc["R", f], m.loc["P1", f])  # < 0: k is below R and P1
    pdq, pdm, pdp = (per_dialogue(df, c).mean() for c in ("qa32", "L_minus", "L_plus"))
    out = {
        "QA1_kind_spearman_qa32": spearman(g.rouge1, g.qa32),
        "QA2_per_dialogue_qa32": pdq, "QA2_per_dialogue_L_minus": pdm, "QA2_per_dialogue_L_plus": pdp,
        "QA2_margin_over_best_length": pdq - max(pdm, pdp),
        "QA3_residual_spearman": residual_spearman(df[df.kind.isin(GENUINE)]),
        "QA_prime_per_dialogue_vs_rouge1_32": per_dialogue(df, "qa32", "rouge1_32").mean(),
        "QB_R_minus_P0": m.loc["R", "qa32"] - m.loc["P0", "qa32"],
        "QB_P1_minus_P3": m.loc["P1", "qa32"] - m.loc["P3", "qa32"],
        "names_N_below": below("N", "qa32"),
        "names_kind_spearman_noname": spearman(g.rouge1, g.qa32_noname),
        "sanity_X": m.loc["X", "qa32"], "sanity_R": m.loc["R", "qa32"], "sanity_empty_f1": df.empty_f1.mean(),
    }
    for k in ("C", "PS"):
        for f in ("qa32", "qa_avg"):
            out[f"QC_{k}_below_{f}"] = below(k, f)
    for f in ("qa16", "qa64", "qa_avg", "qa32_key", "qa32_per_token", "em32", "lenient32"):  # report only
        out[f"report_kind_spearman_{f}"] = spearman(g.rouge1, g[f])
    out["report_kind_spearman_L_minus"] = spearman(g.rouge1, g.L_minus)
    out["report_kind_spearman_L_plus"] = spearman(g.rouge1, g.L_plus)
    return out


def analyze(df, n_boot=1000, seed=0):
    point = stats(df)
    groups = {i: d for i, d in df.groupby("i")}
    ids = np.array(list(groups))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(ids, len(ids))
        boots.append(stats(pd.concat([groups[i].assign(i=k) for k, i in enumerate(pick)])))  # resampled copies count apart
    ci = {k: [float(np.nanpercentile([b[k] for b in boots], q)) for q in (2.5, 97.5)] for k in point}
    e = {k: {"point": float(v), "ci95": ci[k]} for k, v in point.items()}
    lo, hi = (lambda k: e[k]["ci95"][0]), (lambda k: e[k]["ci95"][1])
    checks = {  # design 5.4, fixed before running
        "QA1": e["QA1_kind_spearman_qa32"]["point"] >= 0.6,
        "QA2": lo("QA2_margin_over_best_length") > 0,
        "QA3": lo("QA3_residual_spearman") > 0,
        "QA_prime": lo("QA_prime_per_dialogue_vs_rouge1_32") > 0,
        "QB_R_ge_P0": e["QB_R_minus_P0"]["point"] >= 0 and lo("QB_R_minus_P0") > -0.02,
        "QB_P1_gt_P3": lo("QB_P1_minus_P3") > 0,
        "QC": all(hi(f"QC_{k}_below_{f}") < 0 for k in ("C", "PS") for f in ("qa32", "qa_avg")),
        "names": hi("names_N_below") < 0 and e["names_kind_spearman_noname"]["point"] >= 0.6,
        "sanity_X": lo("sanity_X") <= 0 <= hi("sanity_X") or e["sanity_X"]["point"] <= e["sanity_R"]["point"] / 4,
        "sanity_empty": e["sanity_empty_f1"]["point"] <= 0.2,
    }
    return {"estimates": e, "checks": {k: bool(v) for k, v in checks.items()}}


def plot(means, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(means["s_tokens"], means["qa32"])
    for k, r in means.iterrows():
        ax.annotate(k, (r["s_tokens"], r["qa32"]), textcoords="offset points", xytext=(4, 4))
    ax.set_xlabel("summary length (tokens, mean, before the cut)")
    ax.set_ylabel("QA score at 32 tokens (F1 minus empty)")
    fig.tight_layout()
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["questions", "score"], required=True)
    parser.add_argument("--debug", action="store_true", help="first 3 dialogues")
    args = parser.parse_args()

    cdroot()
    data = load_samsum(split="validation")  # all 818, test untouched (design 5.1); same order as info_gain_check
    dev = [type(e)(x=e.x.replace("\r\n", "\n"), y=e.y) for e in (data[:3] if args.debug else data)]
    save_dir = "data/experiments/jiyul/qa_score_check" + ("_debug" if args.debug else "")
    os.makedirs(save_dir, exist_ok=True)
    if args.phase == "questions":
        questions(dev, save_dir)
        return
    df, diag = score(dev, save_dir, "data/experiments/jiyul/qa_score_check")  # debug reuses the full run's quizzes
    df.to_csv(f"{save_dir}/scores.csv", index=False)
    means = df.groupby("kind").mean(numeric_only=True)
    means.to_csv(f"{save_dir}/kind_means.csv")
    plot(means, f"{save_dir}/length_vs_qa.png")
    result = {**analyze(df, n_boot=100 if args.debug else 1000), "diagnostics": diag}
    json.dump(result, open(f"{save_dir}/summary.json", "w"), indent=2)
    print(means[["s_tokens", "rouge1", "qa16", "qa32", "qa64", "unans32", "empty_f1"]].round(3).to_string())
    print(json.dumps(result["checks"], indent=2), json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
