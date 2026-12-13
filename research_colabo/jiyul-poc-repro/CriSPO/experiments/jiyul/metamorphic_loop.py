# Label-free optimization loop, metamorphic relation signal vs judge signal (spec 10.46; runs only if the pilot of
# spec 10.43 passed, as the user approved on 2026-12-09). A small greedy loop, not the PoC loop:
#   each step Claude (Sonnet 4.6, adaptive thinking, T=1) writes K=3 candidates from the current prompt and label-free
#   feedback; each candidate is scored on 100 train dialogues with the arm's signal; the best replaces the current
#   prompt only if it scores higher (keep-current). 15 steps. Task model Llama-3.1-8B, T=0, SPO input format.
#   relation arm: min(A1, B1) of the pilot with the condition chosen from the pilot (see RELATION_COND).
#   judge arm:    mean PoC rubric judge score (Sonnet 4.6, T=0).
# Every accepted prompt is scored on test 500 with ROUGE-1 for the record; the arms are compared on the final prompt.
# Verdict (fixed before running): relation better if its final test ROUGE-1 >= judge final + 0.010; worse if
# <= judge final - 0.010; else tie (test noise 0.003).
#   ../.venv/bin/python -m experiments.jiyul.metamorphic_loop --signal relation|judge [--debug]
# v2 (spec 10.47, design doc 9.5): --cond b1v2_len. The first relation run accepted nothing: candidates asked for every
# fact, summaries grew to 70-120 words, and the binary A1 (a length proxy) fell. v2 fixes length and lets the relation
# pick content: score = B1 v2 reflected share (filtered dialogues 0), and a candidate whose mean train length leaves
# [0.8, 1.2] x the initial prompt's is rejected. A1 is dropped (near chance once length is matched).
# guard (spec 10.48, design doc 9.6): --signal guard. Relations as a guardrail, not an objective: the objective is the
# judge arm's mean judge score, but a candidate is rejected if, against the current prompt, it has more filtered
# summaries (now counted over all 100 dialogues), a B1 v2 failure share higher by > GUARD_B1, or an A1 content-change
# rate higher by > GUARD_A1 (about 2 standard errors each).
# judge + length (spec 10.49, design doc 9.7): --signal judge --len-gate. The judge arm with only the v2 length gate
# (mean train words within LEN_BAND x the initial prompt's, told to the optimizer), to separate length drift from
# content choice as the cause of the judge arm's ROUGE drop, and to give relation v2 a length-matched judge baseline.
# The first --len-gate run rejected all 45 candidates (54-112 words). --len-suffix (spec 10.50) appends a fixed
# length sentence to every candidate so the rule, not the optimizer, sets the length; out-of-band candidates are no
# longer judged (saves the judge calls).
# few-shot start (spec 10.52): --fewshot starts from P0 + the 5 fixed gold examples of spec 10.51 (test 0.449); the
# optimizer edits only the instruction, the examples are appended by rule. --signal rouge scores candidates by
# ROUGE-1 against the gold summaries of the same train 100 (a labeled upper reference, no judge calls).
# label budget (spec 10.53): --n-train n scores on the first n of the train 100 (e.g. rouge with 10 or 30 labels).
# H19 (design card jiyul-poc-repro/design_cards/H19.md): --init guide_len20 starts from the H18 prompt (P0 + SAMSum
# annotator guideline + "about 20 words"), --len-band lo hi replaces LEN_BAND for --len-gate, and --signal nli scores
# a candidate by the mean MiniCheck-Flan-T5 support probability of its summary sentences against the dialogue
# (nli_minicheck.py, no labels). Defaults are unchanged.
import argparse
from types import SimpleNamespace
import json
import os
import random
import re
import statistics
from concurrent.futures import ThreadPoolExecutor

import anthropic
from openai import OpenAI
from rouge_score.rouge_scorer import RougeScorer

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_b1v2 as B
from experiments.jiyul import metamorphic_pilot as M
from experiments.jiyul.hyp_common import usage_log
from experiments.jiyul.judge_metric import RubricJudgeMetric
from experiments.jiyul.run import load_samsum_train_dev_test

STEPS, K, N_TRAIN, N_EXAMPLES = 15, 3, 100, 5
GUARD_A1, GUARD_B1 = 0.05, 0.10  # guard tolerances
LEN_BAND = (0.8, 1.2)  # v2 length gate, relative to the initial prompt's mean train length
OUT = "data/experiments/jiyul/metamorphic_loop"

OPTIMIZER = """You are optimizing an instruction for a language model that summarizes chat dialogues. The model receives the instruction followed by a blank line and the dialogue. No reference summaries are available; the only feedback is the automatic evaluation below.

<current_instruction>
{prompt}
</current_instruction>

{history}<evaluation>
{feedback}
</evaluation>

Write {k} different improved instructions that address the problems shown in the evaluation. Each must ask for the summary inside <summary> tags. Answer in exactly this format:
{fmt}"""

RELATION_EXPLAIN = """The evaluation changes each dialogue slightly and checks whether the summary reacts correctly:
- Renaming check: the speakers' names are replaced. After mapping the names back, the summary should state the same facts. Score = share of renamings that kept the same facts.
- Fact-change check: one stated day, time or month is changed (e.g. Friday -> Sunday). The new summary should state the new value and not the old one. Score = share of dialogues where it did; a summary that mentions neither value counts as a failure.
Overall score = the lower of the two."""

RELATION_EXPLAIN_V2 = """The evaluation changes each dialogue slightly and checks whether the summary reacts correctly:
- Fact-change check: up to two stated facts (a number, day, time or month) are changed one at a time (e.g. 3 -> 5, Friday -> Sunday). The new summary should state the new value and not the old one. A summary that mentions neither value counts as a failure. Score = share of changes reflected.
- Length limit: the mean summary length must stay between {lo} and {hi} words. Instructions outside this range are rejected whatever their score, so decide which facts matter most instead of listing everything."""


def anth():
    ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")  # a key not scoped to a workspace must name one (as in anthropic_llm.py)
    client = anthropic.Anthropic(max_retries=10, timeout=900, default_headers={"anthropic-workspace-id": ws} if ws else None)
    create = client.messages.create

    def logged(*args, **kwargs):  # token usage for cost reporting (hypothesis loop, 2026-12-10)
        m = create(*args, **kwargs)
        usage_log(m)
        return m
    client.messages.create = logged
    return client


class Loop:
    def __init__(self, signal, cond, train, out):
        self.signal, self.cond, self.train, self.out = signal, cond, train, out
        self.task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
        self.claude = anth()
        self.judge_metric = RubricJudgeMetric(None, C.RUBRIC)
        if signal == "nli":
            from experiments.jiyul.nli_minicheck import MiniCheck
            self.nli = MiniCheck()
        self.rouge = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        rng = random.Random(42)
        self.dialogues = [e.x for e in train]
        self.refs = [e.y for e in train]
        self.wrap = lambda p: p  # --fewshot: appends the fixed examples to the instruction
        self.renames = [[M.rename_plan(d, rng) for _ in range(M.T_RENAME)] for d in self.dialogues]
        self.facts = [M.fact_plan(d) for d in self.dialogues]
        self.v2 = cond == "b1v2_len" or signal == "guard"  # B1 v2 perturbations are generated
        self.plans2 = [B.plans2(d) for d in self.dialogues] if self.v2 else None
        self.fewshot = False
        self.target = None  # v2: mean train words of the initial prompt, set by the first evaluate
        self.cache_path = f"{out}/generations.jsonl"
        self.cache = {}
        if os.path.exists(self.cache_path):
            for line in open(self.cache_path):
                r = json.loads(line)
                self.cache[r["key"]] = r["text"]

    def gen(self, items):
        """items: (key, prompt, dialogue); returns {key: extracted summary}, cached on disk."""
        todo = [x for x in items if x[0] not in self.cache]

        def one(x):
            r = self.task.chat.completions.create(model=C.TASK_MODEL, temperature=0, max_tokens=1024,
                                                  messages=[{"role": "user", "content": f"{x[1]}\n\n{x[2]}"}])
            return x[0], r.choices[0].message.content or ""
        with ThreadPoolExecutor(32) as pool, open(self.cache_path, "a") as f:
            for k, t in pool.map(one, todo):
                self.cache[k] = t
                f.write(json.dumps({"key": k, "text": t}) + "\n")
        return {x[0]: M.extract(self.cache[x[0]]) for x in items}

    def evaluate(self, pid, prompt):
        """Per-dialogue records and the arm's score for one prompt on the train dialogues."""
        items = []
        for i, d in enumerate(self.dialogues):
            items.append((f"{pid}|orig|{i}", self.wrap(prompt), d))
            if self.v2:
                items += [(f"{pid}|b2_{j}|{i}", prompt, B.apply2(d, pl)) for j, pl in enumerate(self.plans2[i])]
            if self.signal == "guard" or (self.signal == "relation" and not self.v2):
                items += [(f"{pid}|a1_{t}|{i}", prompt, M.apply_rename(d, pl)) for t, pl in enumerate(self.renames[i]) if pl]
            if self.signal == "relation" and not self.v2:
                if self.facts[i]:
                    items.append((f"{pid}|b1|{i}", prompt, M.apply_fact(d, self.facts[i])))
        S = self.gen(items)
        rows = []
        for i, d in enumerate(self.dialogues):
            s = S[f"{pid}|orig|{i}"]
            r = {"prompt": pid, "i": i, "summary": s, "words": len(s.split()),
                 "filter_fail": len(s.split()) < M.MIN_WORDS or (self.rouge.score(d, s)["rougeL"].precision if s else 0) >= M.COPY_PREC,
                 "budget_fail": len(s.split()) > M.LEN_BUDGET * len(d.split())}
            if self.v2:
                r["b2"] = [B.judge2(S[f"{pid}|b2_{j}|{i}"], pl) for j, pl in enumerate(self.plans2[i])]
                r["b2_new"] = [S[f"{pid}|b2_{j}|{i}"] for j in range(len(self.plans2[i]))]
            if self.signal == "guard" or (self.signal == "relation" and not self.v2):
                ch = [M.content_set(s) != M.content_set(M.back_map(S[f"{pid}|a1_{t}|{i}"], pl)) for t, pl in enumerate(self.renames[i]) if pl]
                if ch:
                    r["a1_change"] = statistics.mean(ch)
            if self.signal == "relation" and not self.v2:
                if self.facts[i]:
                    r["b1"] = M.judge_b1(S[f"{pid}|b1|{i}"], self.facts[i])
                    r["b1_new"] = S[f"{pid}|b1|{i}"]
            rows.append(r)
        if self.signal == "rouge":
            for r in rows:
                r["rouge"] = self.rouge.score(self.refs[r["i"]], r["summary"])["rouge1"].fmeasure
            rs = statistics.mean(r["rouge"] for r in rows)
            return rows, rs, {"rouge": rs, "words": statistics.mean(r["words"] for r in rows)}
        if self.signal == "guard":
            self.add_judge(pid, rows)
            js = statistics.mean(r["judge"] for r in rows)
            outs = [o for r in rows for o in r["b2"]]
            return rows, js, {"judge": js, "a1_change": statistics.mean(r["a1_change"] for r in rows if "a1_change" in r),
                              "b1_fail": statistics.mean(o != "reflected" for o in outs), "filter": sum(r["filter_fail"] for r in rows),
                              "words": statistics.mean(r["words"] for r in rows)}
        if self.v2:
            words = statistics.mean(r["words"] for r in rows)
            if self.target is None:
                self.target = words
            per = [0.0 if r["filter_fail"] else statistics.mean(o == "reflected" for o in r["b2"]) for r in rows if r["b2"]]
            b1 = statistics.mean(per)
            in_band = LEN_BAND[0] * self.target <= words <= LEN_BAND[1] * self.target
            return rows, (b1 if in_band else -1.0), {"b1v2": b1, "words": words, "in_band": in_band}
        if self.signal == "relation":
            sc = M.prompt_scores(rows, pid, filt=self.cond != "relation_only", budget=self.cond == "relation_filter_budget")
            return rows, sc["rel"], sc
        words = statistics.mean(r["words"] for r in rows)
        if self.target and not LEN_BAND[0] * self.target <= words <= LEN_BAND[1] * self.target:
            return rows, -1.0, {"judge": None, "words": words, "in_band": False}  # gated before judging
        if self.signal == "nli":
            for r, x in zip(rows, self.nli.score([(self.dialogues[r["i"]], r["summary"]) for r in rows])):
                r["nli"], r["sent_probs"], r["truncated"] = x["nli"], x["sent_probs"], x["truncated"]
            ns = statistics.mean(r["nli"] for r in rows)
            return rows, ns, {"nli": ns, "words": words, "truncated": sum(r["truncated"] for r in rows)}
        self.add_judge(pid, rows)
        js = statistics.mean(r["judge"] for r in rows)
        return rows, js, {"judge": js, "words": words}

    def add_judge(self, pid, rows):
        path = f"{self.out}/judge_calls.jsonl"
        done = {}
        if os.path.exists(path):
            for line in open(path):
                x = json.loads(line)
                done[(x["summary"], x["i"])] = x
        todo = [r for r in rows if (r["summary"], r["i"]) not in done]

        def one(r):
            m = self.claude.messages.create(model=C.META_MODEL, max_tokens=2000, extra_body={"temperature": 0},
                                            messages=[{"role": "user", "content": self.judge_metric.fill(r["summary"], self.dialogues[r["i"]])}])
            p = self.judge_metric.parse("".join(b.text for b in m.content if b.type == "text"))
            return {"summary": r["summary"], "i": r["i"], "score": p["score"], "comments": p["comments"]}
        with ThreadPoolExecutor(8) as pool, open(path, "a") as f:
            for x in pool.map(one, todo):
                done[(x["summary"], x["i"])] = x
                f.write(json.dumps(x) + "\n")
        for r in rows:
            x = done[(r["summary"], r["i"])]
            r["judge"], r["comments"] = x["score"] / 100, x["comments"]

    def feedback(self, rows, info):
        rng = random.Random(len(rows) + int(1000 * list(info.values())[0]))
        if self.cond == "b1v2_len":
            ch = [(r, j, o) for r in rows for j, o in enumerate(r["b2"])]
            lines = [RELATION_EXPLAIN_V2.format(lo=round(LEN_BAND[0] * self.target), hi=round(LEN_BAND[1] * self.target)), "",
                     f"Fact-change check score: {info['b1v2']:.2f}. Mean summary length: {info['words']:.0f} words. "
                     f"Outcomes: reflected {sum(o == 'reflected' for _, _, o in ch)}, still states the old value {sum(o == 'violated' for _, _, o in ch)}, mentions neither {sum(o == 'missing' for _, _, o in ch)} (of {len(ch)}).",
                     f"Summaries failing the basic rules (under {M.MIN_WORDS} words, or mostly copied from the dialogue): {sum(r['filter_fail'] for r in rows)} of {len(rows)}."]
            bad = [x for x in ch if x[2] != "reflected"]
            for r, j, o in rng.sample(bad, min(N_EXAMPLES, len(bad))):
                kind, old, new = self.plans2[r["i"]][j]
                show = (lambda v: M.DAYS[v].capitalize()) if kind == "day" else (lambda v: M.MONTHS[v].capitalize()) if kind == "month" else (lambda v: f"{v[0] or 12}:{v[1]:02d}") if kind == "time" else str
                lines += ["", f"Example (fact-change check failed: {o}). The {kind} {show(old)} was changed to {show(new)}.",
                          f"<dialogue>\n{B.apply2(self.dialogues[r['i']], self.plans2[r['i']][j])}\n</dialogue>", f"<summary>{r['b2_new'][j]}</summary>"]
            return "\n".join(lines)
        if self.signal == "relation":
            b1 = [r for r in rows if "b1" in r]
            lines = [RELATION_EXPLAIN, "",
                     f"Renaming check score: {info['a1']:.2f}. Fact-change check score: {info['b1']:.2f}. "
                     f"Fact-change outcomes: reflected {sum(r['b1'] == 'reflected' for r in b1)}, still states the old value {sum(r['b1'] == 'violated' for r in b1)}, mentions neither {sum(r['b1'] == 'missing' for r in b1)} (of {len(b1)}).",
                     f"Summaries failing the basic rules (under {M.MIN_WORDS} words, or mostly copied from the dialogue): {sum(r['filter_fail'] for r in rows)} of {len(rows)}."]
            if self.cond == "relation_filter_budget":
                lines.append(f"Summaries longer than {int(M.LEN_BUDGET * 100)}% of the dialogue's words (counted as failures): {sum(r['budget_fail'] for r in rows)} of {len(rows)}.")
            bad = [r for r in b1 if r["b1"] != "reflected"]
            for r in rng.sample(bad, min(N_EXAMPLES, len(bad))):
                kind, old, new = self.facts[r["i"]]
                show = (lambda v: M.DAYS[v].capitalize()) if kind == "day" else (lambda v: M.MONTHS[v].capitalize()) if kind == "month" else (lambda v: f"{v[0] or 12}:{v[1]:02d}")
                lines += ["", f"Example (fact-change check failed: {r['b1']}). The {kind} {show(old)} was changed to {show(new)}.",
                          f"<dialogue>\n{M.apply_fact(self.dialogues[r['i']], self.facts[r['i']])}\n</dialogue>", f"<summary>{r['b1_new']}</summary>"]
            return "\n".join(lines)
        note = ["After the instruction the model is shown 5 fixed example dialogues with their summaries; you edit only the instruction.", ""] if self.fewshot else []
        if self.signal == "rouge":
            lines = note + [f"Each summary was compared with a reference summary by word overlap (ROUGE-1 F, 0 to 1). Mean: {info['rouge']:.3f}. Mean length: {info['words']:.0f} words."]
            for r in sorted(rows, key=lambda r: r["rouge"])[:N_EXAMPLES]:
                lines += ["", f"Example (ROUGE-1 {r['rouge']:.2f}).", f"<dialogue>\n{self.dialogues[r['i']]}\n</dialogue>",
                          f"<summary>{r['summary']}</summary>", f"<reference>{self.refs[r['i']]}</reference>"]
            return "\n".join(lines)
        if self.signal == "nli":
            lines = note + [f"A fact-checking model checked each sentence of each summary against its dialogue and gave the probability that "
                            f"the dialogue supports it (0 to 1). A summary's score is the mean over its sentences. Mean score: {info['nli']:.3f}."]
        else:
            lines = note + [f"An evaluator rated each summary from 0 to 100 against its dialogue. Mean score: {100 * info['judge']:.1f}."]
        if self.signal in ("judge", "nli") and self.target:
            lines += ["", f"Length limit: the mean summary length must stay between {round(LEN_BAND[0] * self.target)} and {round(LEN_BAND[1] * self.target)} words "
                      f"(now {info['words']:.0f}). Instructions outside this range are rejected whatever their score."]
        if self.signal == "guard":
            lines += ["", "A new instruction is rejected, whatever its score, if compared with the current one it produces more broken summaries "
                      f"(under {M.MIN_WORDS} words or mostly copied; now {info['filter']} of {len(rows)}), reacts worse when a stated number, day, time or month "
                      f"in the dialogue is changed (summary should state the new value; failure share now {info['b1_fail']:.2f}), or changes its facts more "
                      f"when the speakers are renamed (share now {info['a1_change']:.2f})."]
        if self.signal == "nli":
            for r in sorted(rows, key=lambda r: r["nli"])[:N_EXAMPLES]:
                lines += ["", f"Example (score {r['nli']:.2f}).", f"<dialogue>\n{self.dialogues[r['i']]}\n</dialogue>",
                          f"<summary>{r['summary']}</summary>", "Support probability per sentence: " + ", ".join(f"{p:.2f}" for p in r["sent_probs"])]
            return "\n".join(lines)
        for r in sorted(rows, key=lambda r: r["judge"])[:N_EXAMPLES]:
            lines += ["", f"Example (score {100 * r['judge']:.0f}).", f"<dialogue>\n{self.dialogues[r['i']]}\n</dialogue>",
                      f"<summary>{r['summary']}</summary>", "Evaluator comments: " + "; ".join(f"{k}: {v}" for k, v in r["comments"].items())]
        return "\n".join(lines)

    def propose(self, prompt, fb, history=""):  # history: optional trajectory block ending in a blank line (hyp_h27 --trajectory)
        fmt = "\n".join(f"<instruction_{j + 1}>...</instruction_{j + 1}>" for j in range(K))
        m = self.claude.messages.create(model=C.META_MODEL, max_tokens=16000, thinking={"type": "adaptive"},
                                        extra_body={"temperature": C.META_TEMPERATURE},
                                        messages=[{"role": "user", "content": OPTIMIZER.format(prompt=prompt, history=history, feedback=fb, k=K, fmt=fmt)}])
        text = "".join(b.text for b in m.content if b.type == "text")
        found = [re.search(rf"<instruction_{j + 1}>(.*?)</instruction_{j + 1}>", text, re.DOTALL) for j in range(K)]
        return [m.group(1).strip() for m in found if m and m.group(1).strip()]


def test_score(task, prompt, test, cache_path):
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    if prompt in cache:
        return cache[prompt]
    rouge = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    def one(e):
        r = task.chat.completions.create(model=C.TASK_MODEL, temperature=0, max_tokens=1024,
                                         messages=[{"role": "user", "content": f"{prompt}\n\n{e.x}"}])
        return M.extract(r.choices[0].message.content or "")
    with ThreadPoolExecutor(32) as pool:
        preds = list(pool.map(one, test))
    s = [rouge.score(e.y, p) for e, p in zip(test, preds)]
    cache[prompt] = {"rouge1": statistics.mean(x["rouge1"].fmeasure for x in s), "rouge2": statistics.mean(x["rouge2"].fmeasure for x in s),
                     "words": statistics.mean(len(p.split()) for p in preds), "empty": sum(not p for p in preds)}
    json.dump(cache, open(cache_path, "w"), indent=1)
    return cache[prompt]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--signal", choices=["relation", "judge", "guard", "rouge", "nli", "checklist_outcome"], required=True,
                   help="checklist_outcome: H26 loop (dev 300 selection with gates), implemented in hyp_h26.py")
    p.add_argument("--init", default="P0", choices=["P0", "guide_len20"], help="starting prompt (H19: guide_len20 from hyp_h18)")
    p.add_argument("--len-band", type=float, nargs=2, default=None, help="with --len-gate: band relative to the initial length (default LEN_BAND)")
    p.add_argument("--cond", default=None, choices=[None, "relation_only", "relation_filter", "relation_filter_budget", "b1v2_len"], help="relation arm condition; default: read from the pilot summary (RELATION_COND rule)")
    p.add_argument("--len-gate", action="store_true", help="judge arm only: reject candidates outside LEN_BAND x initial length")
    p.add_argument("--len-suffix", action="store_true", help="with --len-gate: append a fixed length sentence to every candidate")
    p.add_argument("--fewshot", action="store_true", help="start from P0 + the 5 fixed gold examples of spec 10.51")
    p.add_argument("--n-train", type=int, default=N_TRAIN, help="score on the first n train dialogues")
    p.add_argument("--debug", action="store_true")
    a = p.parse_args()
    if a.signal == "checklist_outcome":
        from experiments.jiyul.hyp_h26 import run
        return run(a.debug)
    if a.len_band:
        global LEN_BAND
        LEN_BAND = tuple(a.len_band)
    cdroot()
    if a.signal == "relation" and not a.cond:
        # relation + rule filter, no length budget: the 40% budget fails most real summaries and would make the
        # relation arm a length signal (changed 2026-12-09 before the pilot finished, design doc 9.3)
        a.cond = "relation_filter"
    out = f"{OUT}/{a.signal}" + (f"_{a.cond}" if a.signal == "relation" else "") + ("_len" if a.len_gate else "") + ("_sfx" if a.len_suffix else "") + ("_fs" if a.fewshot else "") + (f"_n{a.n_train}" if a.n_train != N_TRAIN else "") + (f"_{a.init}" if a.init != "P0" else "") + (f"_band{a.len_band[0]:g}-{a.len_band[1]:g}" if a.len_band else "") + ("_debug" if a.debug else "")
    os.makedirs(out, exist_ok=True)
    train, _, test = load_samsum_train_dev_test(42)
    train = train[:a.n_train] if not a.debug else train[:5]
    test = test if not a.debug else test[:5]
    steps = STEPS if not a.debug else 1
    loop = Loop(a.signal, a.cond, train, out)
    current = json.load(open(f"{M.OUT}/prompts.json"))["P0"]
    if a.init == "guide_len20":
        from experiments.jiyul.hyp_h18 import OUT as H18_OUT
        current = json.load(open(f"{H18_OUT}/prompts.json"))["guide_len20"]
    if a.fewshot:
        from experiments.jiyul.fewshot_baseline import OUT as FS_OUT, with_examples
        ex = [SimpleNamespace(**e) for e in json.load(open(f"{FS_OUT}/summary.json"))["examples"]]
        loop.fewshot, loop.wrap = True, (lambda p: with_examples(p, ex))
    rows, score, info = loop.evaluate("s0c0", current)
    if a.len_gate:
        loop.target = info["words"]
    hist = [{"step": 0, "prompt": current, "score": score, "info": info, "accepted": True}]
    for step in range(1, steps + 1):
        cands = loop.propose(current, loop.feedback(rows, info))
        if a.len_suffix:
            sfx = f"Keep the summary to about {round(loop.target)} words."
            cands = [c if c.endswith(sfx) else f"{c}\n\n{sfx}" for c in cands]
        best = None
        for j, c in enumerate(cands):
            r, s, inf = loop.evaluate(f"s{step}c{j}", c)
            if a.signal == "guard":
                inf["guard_ok"] = (inf["filter"] <= info["filter"] and inf["b1_fail"] <= info["b1_fail"] + GUARD_B1
                                   and inf["a1_change"] <= info["a1_change"] + GUARD_A1)
                s = s if inf["guard_ok"] else -1.0
            if a.len_gate:
                inf["in_band"] = LEN_BAND[0] * loop.target <= inf["words"] <= LEN_BAND[1] * loop.target
                s = s if inf["in_band"] else -1.0
            hist.append({"step": step, "prompt": c, "score": s, "info": inf, "accepted": False})
            if best is None or s > best[1]:
                best = (c, s, inf, r, len(hist) - 1)
        if best and best[1] > score:
            current, score, info, rows = best[0], best[1], best[2], best[3]
            hist[best[4]]["accepted"] = True
        print(f"step {step}: {len(cands)} candidates, best {best[1] if best else float('nan'):.3f}, current {score:.3f}", flush=True)
        json.dump(hist, open(f"{out}/history.json", "w"), indent=1)
    tc = f"{out}/test_scores.json"
    for h in hist:
        if h["accepted"]:
            h["test"] = test_score(loop.task, loop.wrap(h["prompt"]), test, tc)
    json.dump(hist, open(f"{out}/history.json", "w"), indent=1)
    init, fin = hist[0], [h for h in hist if h["accepted"]][-1]
    res = {"signal": a.signal, "cond": a.cond, "accepted": sum(h["accepted"] for h in hist) - 1,
           "initial": {"train_signal": init["score"], "test": init["test"]}, "final": {"step": fin["step"], "train_signal": fin["score"], "test": fin["test"], "prompt": fin["prompt"]}}
    json.dump(res, open(f"{out}/summary.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
