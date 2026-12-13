# H30 stage 1 (design card jiyul-poc-repro/design_cards/H30.md, "1단계 명세: 루프", fixed before results): from the
# plain starting instruction (config.INITIAL_PROMPT), a label-free loop on the length-controlled question score with
# an NLI gate. Skeleton from hyp_h27 (15 steps x 3 candidates, trajectory, Qwen optimizer with thinking, Llama :8002);
# hyp_h27 itself is not changed. No reference summaries anywhere in the loop; no test data.
#   score   per summary Q = qa - 0.0827*log(words) (b fixed from stage 0b); qa, questions and prompts are stage 0's
#           (hyp_h30_stage0.questions / answer / match, Qwen thinking off, T=0); nli = MiniCheck.
#   gates   dev 300, paired bootstrap 95% (hyp_common.paired_boot):
#           select  Q(cand) - Q(current accepted): lower > 0
#           nli     upper < 0 vs current accepted, or upper < 0 vs plain -> rejected
#           words   mean words <= plain mean on dev 300
#           among passing candidates of a step the highest Q is accepted.
#   feedback  100 of train 200 drawn anew each step (random.Random(3000 + step)); the 8 lowest-qa summaries with the
#           questions they missed and the dialogue's answers, and the 4 lowest-nli summaries. The meta prompt names no
#           score formula, no target length and no content type (PoC structure: root-cause analysis -> 3 candidates).
#   report only  outcome-slot inclusion on dev 300 (H29 Qwen checklist judge: hyp_h24.VERDICT, H26 Sonnet checklists,
#           cache key sha256(id|summary)), rare words, speaker names, copy rate, candidate 3-gram overlap.
#   Cache keys: every generation / qa / nli key starts with "h30"; plain dev outputs are copied from H30_stage0.
#   --cap-from-ex5 (H32, design card H32.md; diagnostic, uses one number from gold): the words gate becomes
#           mean words <= L5 = mean word count of the 5 gold examples in the ex5 prompt (fewshot_baseline summary.json,
#           [21, 9, 24, 9, 5] -> 13.6); everything else as H30. Output H32_loop, cache prefix "h32"; plain dev
#           generations / qa / nli and the train and dev questions are copied from H30_loop.
#   --no-nli (H34, design card H34.md): no nli at all. MiniCheck is not loaded, rows have no nli field, the nli gate,
#           the 4 lowest-nli feedback block and the consistency numbers in the meta prompt / trajectory are dropped;
#           gates are select and words (<= plain mean). Output H34_loop, cache prefix "h34"; plain dev generations / qa
#           and the train and dev questions are copied from H30_loop.
#   --optimizer sonnet (H35, design card H35.md; needs --no-nli): only the optimizer call goes to
#           AnthropicLLM(C.META_MODEL, thinking=False, temperature=1.0), no prompt caching; a reply with fewer than K
#           parsed instructions is retried (up to MAX_RETRY times, retries logged). Claude tokens / USD in summary.json.
#           Output H35_loop_a0, cache prefix "h35a0"; with --fixed3 the optimizer prompt also gets one block, the 3 fixed
#           train examples (hyp/H35_fixed3/examples.json) as dialogue + reference summary, and the sentence NOREF becomes
#           "Apart from the 3 examples below, ..." (main's answer 12-13): output H35_loop_a3, "h35a3".
#   ../.venv/bin/python -m experiments.jiyul.hyp_h30 [--cap-from-ex5 | --no-nli [--optimizer sonnet [--fixed3]]] [--debug]
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import shutil
import time

from openai import OpenAI

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_pilot as M
from experiments.jiyul.fewshot_baseline import OUT as FS_OUT
from experiments.jiyul.hyp_common import HYP, PRICE, paired_boot
from experiments.jiyul.hyp_h24 import VERDICT, checklist_items, jsonl_cache, parse_json, run_cached, score
from experiments.jiyul.hyp_h26 import OUT as H26, dev300, samsum_ids
from experiments.jiyul.hyp_h29_overlap import overlap
from experiments.jiyul.hyp_h30_stage0 import OUT as S0, answer, idf_table, match, name_count, questions, rare_count
from experiments.jiyul.nli_minicheck import MiniCheck
from experiments.jiyul.qwen_backend import qwen_client
from experiments.jiyul.run import load_samsum_train_dev_test, tally
from crispo.llms.anthropic_llm import AnthropicLLM
from experiments.summarization.constants import ARTICLE_PLACEHOLDER

OUT = f"{HYP}/H30_loop"
CAP = "--cap-from-ex5" in sys.argv
NONLI = "--no-nli" in sys.argv
SONNET = "--optimizer" in sys.argv
FIXED3 = "--fixed3" in sys.argv
assert not (CAP and NONLI)
assert not SONNET or (sys.argv[sys.argv.index("--optimizer") + 1] == "sonnet" and NONLI)
assert not FIXED3 or SONNET
PFX = "h32" if CAP else ("h35a3" if FIXED3 else "h35a0") if SONNET else "h34" if NONLI else "h30"
H30_OUT, OUT = OUT, (f"{HYP}/H32_loop" if CAP else f"{HYP}/H35_loop_{PFX[3:]}" if SONNET else f"{HYP}/H34_loop" if NONLI else OUT)
MAX_RETRY = 3
NOREF = "No reference summaries are available; the only feedback is the automatic evaluation below."
FIXED3_HEAD = "Here are 3 example dialogues with reference summaries written by people for this dataset."
MET = ["Q", "qa", "words"] if NONLI else ["Q", "qa", "nli", "words"]
B_LEN, STEPS, K, N_FB, N_LOWQA, N_LOWNLI, SEED0 = 0.0827, 15, 3, 100, 8, 4, 3000
REASON = {"select": "question score not clearly higher than the current instruction",
          "nli": "summaries less consistent with the dialogues",
          "words": "summaries longer on average than with the starting instruction"}
if CAP:
    REASON["words"] = "summaries longer on average than the allowed length"
if NONLI:
    del REASON["nli"]

OPTIMIZER = """You are improving an instruction for a language model that summarizes chat dialogues. The model receives the instruction with the dialogue inserted where the instruction says {ph}; if the instruction does not contain {ph}, the dialogue follows the instruction after a blank line. No reference summaries are available; the only feedback is the automatic evaluation below.

<current_instruction>
{prompt}
</current_instruction>

Scores of the current instruction on 300 held-out dialogues: question score {Q:.3f}, share of questions answered {qa:.3f}, consistency with the dialogue {nli:.3f}, mean length {words:.1f} words.

{history}<evaluation>
For each dialogue, questions were written from the dialogue alone, each with the answer the dialogue gives. A summary is checked by answering these questions from the summary only.

{feedback}
</evaluation>

First analyze the root causes of the problems shown in the evaluation inside <analysis></analysis>. Then write {k} different improved instructions that address them. Each must ask for the summary inside <summary> tags. Answer in exactly this format:
<analysis>...</analysis>
{fmt}"""
if NONLI:
    OPTIMIZER = OPTIMIZER.replace(" consistency with the dialogue {nli:.3f},", "")
    assert "nli" not in OPTIMIZER


def message(prompt, x):
    return prompt.replace(ARTICLE_PLACEHOLDER, x) if ARTICLE_PLACEHOLDER in prompt else f"{prompt}\n\n{x}"


def lw(w):
    return math.log(max(w, 1))


class Split:
    """Llama summaries, question scores and nli for one split, all cached under keys starting with "h30"."""

    def __init__(self, exs, ids, out, nli):
        self.exs, self.ids, self.out, self.nli = exs, ids, out, nli
        os.makedirs(out, exist_ok=True)
        self.task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
        self.Q = questions(exs, ids, out)

    def summaries(self, pid, prompt, idx):
        def gen(i):
            r = self.task.chat.completions.create(model=C.TASK_MODEL, temperature=0, max_tokens=1024,
                                                  messages=[{"role": "user", "content": message(prompt, self.exs[i].x)}])
            return {"text": r.choices[0].message.content or ""}
        done = run_cached(f"{self.out}/generations.jsonl", {f"{pid}|{self.ids[i]}": i for i in idx}, gen, workers=32)
        return [M.extract(done[f"{pid}|{self.ids[i]}"]["text"]) for i in idx]

    def rows(self, pid, prompt, idx):
        assert pid.startswith(PFX)
        S = self.summaries(pid, prompt, idx)

        def qa_one(i_s):
            i, s = i_s
            qs = [self.Q[self.ids[i]]["qa"][j] for j in self.Q[self.ids[i]]["kept"]]
            if not qs:
                return {"qa": None}
            ok = match(qs, answer(f"\n<text>\n{s}\n</text>\n", qs))
            return {"qa": sum(ok) / len(ok), "ok": ok}
        qa = run_cached(f"{self.out}/qa_scores.jsonl", {f"{pid}|{self.ids[i]}": (i, s) for i, s in zip(idx, S)}, qa_one, workers=64)
        if NONLI:
            return [{"i": i, "summary": s, "qa": qa[k]["qa"], "ok": qa[k].get("ok"), "words": len(s.split()),
                     "Q": None if qa[k]["qa"] is None else qa[k]["qa"] - B_LEN * lw(len(s.split()))}
                    for i, s in zip(idx, S) for k in [f"{pid}|{self.ids[i]}"]]
        done = jsonl_cache(f"{self.out}/nli.jsonl")
        todo = [(i, s) for i, s in zip(idx, S) if f"{pid}|{self.ids[i]}" not in done]
        if todo:
            with open(f"{self.out}/nli.jsonl", "a") as f:
                for (i, s), n in zip(todo, self.nli.score([(self.exs[i].x, s) for i, s in todo])):
                    done[f"{pid}|{self.ids[i]}"] = {"key": f"{pid}|{self.ids[i]}", "nli": n["nli"]}
                    f.write(json.dumps(done[f"{pid}|{self.ids[i]}"]) + "\n")
        out = []
        for i, s in zip(idx, S):
            k = f"{pid}|{self.ids[i]}"
            q, w = qa[k]["qa"], len(s.split())
            out.append({"i": i, "summary": s, "qa": q, "ok": qa[k].get("ok"), "nli": done[k]["nli"], "words": w,
                        "Q": None if q is None else q - B_LEN * lw(w)})
        return out


def means(rows):
    return {k: statistics.mean(v) for k in MET if (v := [r[k] for r in rows if r[k] is not None])}


def diff(a, b, k):
    idx = [i for i in range(len(a)) if a[i][k] is not None and b[i][k] is not None]
    x, y = [a[i][k] for i in idx], [b[i][k] for i in idx]
    return {"diff": statistics.mean(x) - statistics.mean(y), "ci95": list(paired_boot(x, y)), "n": len(idx)}


def gates(rows, cur, plain, m, m_plain):
    d_cur = {k: diff(rows, cur, k) for k in MET}
    d_plain = {k: diff(rows, plain, k) for k in MET}
    failed = []
    if d_cur["Q"]["ci95"][0] <= 0:
        failed.append("select")
    if not NONLI and (d_cur["nli"]["ci95"][1] < 0 or d_plain["nli"]["ci95"][1] < 0):
        failed.append("nli")
    if m["words"] > (l5() if CAP else m_plain["words"]):
        failed.append("words")
    return failed, d_cur, d_plain


def feedback(tr, idx, rows):
    lines, low = [], sorted([r for r in rows if r["qa"] is not None], key=lambda r: (r["qa"], r["i"]))[:N_LOWQA]
    lines.append(f"Summaries that answered the fewest questions ({len(low)} of {len(idx)} sampled dialogues):")
    for r in low:
        i = r["i"]
        qs = [tr.Q[tr.ids[i]]["qa"][j] for j in tr.Q[tr.ids[i]]["kept"]]
        miss = [q for q, ok in zip(qs, r["ok"]) if not ok]
        lines += ["", f"<dialogue>\n{tr.exs[i].x}\n</dialogue>", f"<summary>{r['summary']}</summary>",
                  f"Answered {len(qs) - len(miss)} of {len(qs)} questions. Not answered from the summary:"]
        lines += [f"- {q['q']} (the dialogue's answer: {q['a']})" for q in miss]
    if NONLI:
        return "\n".join(lines)
    lowd = sorted(rows, key=lambda r: (r["nli"], r["i"]))[:N_LOWNLI]
    lines += ["", f"Summaries that may contain content not in the dialogue ({len(lowd)}):"]
    for r in lowd:
        lines += ["", f"<dialogue>\n{tr.exs[r['i']].x}\n</dialogue>", f"<summary>{r['summary']}</summary>"]
    return "\n".join(lines)


def trajectory_text(hist):
    lines = ["<history>", "Instructions tried so far, oldest first, each scored on the same 300 held-out dialogues. "
             "Learn from them: do not repeat changes that were rejected for the same reason."]
    for h in hist:
        m = h["metrics"]
        tag = "starting instruction" if h["step"] == 0 else f"step {h['step']} candidate {h['j'] + 1}"
        verdict = "accepted" if h["accepted"] else "rejected: " + "; ".join(REASON[g] for g in h["failed"])
        cons = "" if NONLI else f" consistency {m['nli']:.3f},"
        lines += ["", f"[{tag}] question score {m['Q']:.3f}, answered {m['qa']:.3f},{cons} {m['words']:.1f} words, {verdict}",
                  f"<instruction>\n{h['prompt']}\n</instruction>"]
    return "\n".join(lines + ["</history>", "", ""])


def fixed3_block():
    exs = json.load(open(f"{HYP}/H35_fixed3/examples.json"))["examples"]
    assert len(exs) == 3
    shots = "\n\n".join(f"<example>\n<dialogue>\n{e['x']}\n</dialogue>\n<reference_summary>{e['y']}</reference_summary>\n</example>" for e in exs)
    return f"{FIXED3_HEAD}\n\n{shots}\n\n"


def propose_sonnet(llm, content, log_path):
    for attempt in range(MAX_RETRY + 1):
        text = llm.generate(content)
        found = [re.search(rf"<instruction_{j + 1}>(.*?)</instruction_{j + 1}>", text, re.DOTALL) for j in range(K)]
        cands = [x.group(1).strip() for x in found if x and x.group(1).strip()]
        with open(log_path, "a") as f:
            f.write(json.dumps({"input": content, "output": text, "attempt": attempt, "n_parsed": len(cands), "usage": llm.records[-1]}) + "\n")
        if len(cands) == K:
            break
    return cands


def propose(client, prompt, m, history, fb, log_path):
    fmt = "\n".join(f"<instruction_{j + 1}>...</instruction_{j + 1}>" for j in range(K))
    content = OPTIMIZER.format(ph=ARTICLE_PLACEHOLDER, prompt=prompt, history=history, feedback=fb, k=K, fmt=fmt, **m)
    if FIXED3:
        content = content.replace("<current_instruction>", fixed3_block() + "<current_instruction>", 1)
        assert content.count(NOREF) == 1
        content = content.replace(NOREF, "Apart from the 3 examples below, no reference summaries are available; the only other feedback is the automatic evaluation below.")
    if SONNET:
        return propose_sonnet(client, content, log_path)
    r = client.messages.create(max_tokens=None, thinking={"type": "adaptive"}, messages=[{"role": "user", "content": content}])
    text = "".join(b.text for b in r.content if b.type == "text")
    with open(log_path, "a") as f:
        f.write(json.dumps({"input": content, "output": text, "stop": r.stop_reason, "usage": vars(r.usage)}) + "\n")
    found = [re.search(rf"<instruction_{j + 1}>(.*?)</instruction_{j + 1}>", text, re.DOTALL) for j in range(K)]
    return [x.group(1).strip() for x in found if x and x.group(1).strip()]


# ---------- report only ----------
def outcome_rate(dev, ids, S, out, client):
    """H29 Qwen checklist judge (hyp_h24.VERDICT, T=0, thinking off) on dev; outcome-slot inclusion per summary."""
    items = {json.loads(l)["key"]: checklist_items(json.loads(l)["checklist"] or {}) for l in open(f"{H26}/dev/checklists.jsonl")}
    jobs = {hashlib.sha256(f"{ids[i]}|{s}".encode()).hexdigest()[:16]: (i, s) for i, s in enumerate(S)}

    def one(args):
        i, s = args
        it = items[ids[i]]
        if not it:
            return {"verdict": None}
        r = client.messages.create(max_tokens=1000, extra_body={"temperature": 0}, messages=[{"role": "user", "content": VERDICT.format(
            d=dev[i].x, s=s, items="\n".join(f"{j + 1}. {t}" for j, (t, _) in enumerate(it)),
            keys=", ".join(f'"{j + 1}": "present|missing|wrong"' for j in range(len(it))))}])
        text = "".join(b.text for b in r.content if b.type == "text")
        v = parse_json(text)
        return {"verdict": v, "raw": None if v else text}
    done = run_cached(f"{out}/verdicts.jsonl", jobs, one, workers=64)
    res = []
    for k, (i, _) in jobs.items():
        sc = score(items[ids[i]], done[k]["verdict"])
        res.append(None if not sc else sc["outcome"])
    return res


def copy_rate(dialogue, summary):
    g = lambda t: {tuple(w[i:i + 3]) for w in [re.findall(r"\w+", t.lower())] for i in range(len(w) - 2)}
    s = g(summary)
    return len(s & g(dialogue)) / len(s) if s else None


def report_rows(dev, rows, outcome, idf):
    return [{k: r[k] for k in MET} | {"outcome": o,
             "rare": rare_count(dev[r["i"]].x, r["summary"], idf), "names": name_count(dev[r["i"]].x, r["summary"]),
             "copy": copy_rate(dev[r["i"]].x, r["summary"])} for r, o in zip(rows, outcome)]


def claude_cost(records, log_path):
    t = tally(records)
    pin, pout = PRICE[C.META_MODEL]
    retries = sum(json.loads(l)["attempt"] > 0 for l in open(log_path))
    return t | {"usd": round((t["prompt_tokens"] * pin + t["completion_tokens"] * pout) / 1e6, 3), "format_retries": retries}


def l5():
    w = [len(e["y"].split()) for e in json.load(open(f"{FS_OUT}/summary.json"))["examples"]]
    assert len(w) == 5
    return sum(w) / len(w)


def copy_h30(out):
    """H32 / H34: plain dev generations / qa (/ nli) under PFX keys and the train and dev questions, copied from H30_loop."""
    for sub in ["dev", "train"]:
        os.makedirs(f"{out}/{sub}", exist_ok=True)
        if not os.path.exists(f"{out}/{sub}/questions.jsonl"):
            shutil.copy(f"{H30_OUT}/{sub}/questions.jsonl", f"{out}/{sub}/questions.jsonl")
    for name in ["generations.jsonl", "qa_scores.jsonl"] + ([] if NONLI else ["nli.jsonl"]):
        dst = f"{out}/dev/{name}"
        if os.path.exists(dst):
            continue
        with open(dst, "w") as f:
            for l in open(f"{H30_OUT}/dev/{name}"):
                r = json.loads(l)
                if r["key"].startswith("h30plain|"):
                    f.write(json.dumps(r | {"key": f"{PFX}plain|" + r["key"].split("|")[1]}) + "\n")


def copy_plain(out, dev_ids):
    """Stage-0 plain dev outputs under h30 keys (generations, qa scores) and the stage-0 dev questions (keyed by id)."""
    os.makedirs(f"{out}/dev", exist_ok=True)
    for name in ["generations.jsonl", "qa_scores.jsonl"]:
        dst = f"{out}/dev/{name}"
        if os.path.exists(dst):
            continue
        with open(dst, "w") as f:
            for l in open(f"{S0}/{name}"):
                r = json.loads(l)
                c, rid = r["key"].split("|")
                if c == "plain" and rid in dev_ids:
                    f.write(json.dumps(r | {"key": f"{PFX}plain|{rid}"}) + "\n")
    if not os.path.exists(f"{out}/dev/questions.jsonl"):
        with open(f"{out}/dev/questions.jsonl", "w") as f:
            for l in open(f"{S0}/questions.jsonl"):
                if json.loads(l)["key"] in dev_ids:
                    f.write(l)


def main():
    debug = "--debug" in sys.argv
    cdroot()
    out = OUT + ("_debug" if debug else "")
    t0 = time.time()
    train, _, _ = load_samsum_train_dev_test(42)
    _, train_ids = samsum_ids("train", train)
    dev, dev_ids = dev300()
    ids = json.load(open(f"{H26}/ids.json"))
    assert dev_ids == ids["dev300_ids"] and train_ids == ids["train200_ids"]
    steps, n_fb = STEPS, N_FB
    if debug:
        train, train_ids, dev, dev_ids, steps, n_fb = train[:10], train_ids[:10], dev[:12], dev_ids[:12], 1, 5
    if CAP or NONLI:
        copy_h30(out)
    copy_plain(out, set(dev_ids))
    nli = None if NONLI else MiniCheck()
    client = qwen_client()
    opt = AnthropicLLM(C.META_MODEL, thinking=False, temperature=1.0) if SONNET else client
    tr, dv = Split(train, train_ids, f"{out}/train", nli), Split(dev, dev_ids, f"{out}/dev", nli)
    plain = C.INITIAL_PROMPT
    p_rows = dv.rows(f"{PFX}plain", plain, range(len(dev)))
    mp = means(p_rows)
    current, cur_rows, cur_m = plain, p_rows, mp
    hist = [{"step": 0, "j": 0, "pid": f"{PFX}plain", "prompt": plain, "metrics": mp, "failed": [], "accepted": True}]
    for step in range(1, steps + 1):
        idx = random.Random(SEED0 + step).sample(range(len(train)), min(n_fb, len(train)))
        cpid = f"{PFX}cur" + hashlib.sha256(current.encode()).hexdigest()[:12]
        fb = feedback(tr, idx, tr.rows(cpid, current, idx))
        cands = propose(opt, current, cur_m, trajectory_text(hist), fb, f"{out}/optimizer_calls.jsonl")
        best = None
        for j, c in enumerate(cands):
            pid = f"{PFX}s{step}c{j}"
            rows = dv.rows(pid, c, range(len(dev)))
            m = means(rows)
            failed, d_cur, d_plain = gates(rows, cur_rows, p_rows, m, mp)
            hist.append({"step": step, "j": j, "pid": pid, "prompt": c, "metrics": m, "vs_current": d_cur, "vs_plain": d_plain,
                         "failed": failed, "accepted": False})
            if not failed and (best is None or m["Q"] > best[1]):
                best = (c, m["Q"], len(hist) - 1, rows)
        if best:
            current, cur_rows, cur_m = best[0], best[3], means(best[3])
            hist[best[2]]["accepted"] = True
        print(f"step {step}: " + "; ".join(f"c{h['j']} Q={h['metrics']['Q']:.3f} dQ={h['vs_current']['Q']['diff']:+.3f}"
                                          f"{[round(x, 3) for x in h['vs_current']['Q']['ci95']]} nli={h['metrics'].get('nli', float('nan')):.3f} "
                                          f"w={h['metrics']['words']:.1f} failed={h['failed']}" for h in hist if h["step"] == step)
              + f" | n_cands={len(cands)} current Q {cur_m['Q']:.3f}", flush=True)
        json.dump(hist, open(f"{out}/history.json", "w"), indent=1)

    acc = [h for h in hist if h["accepted"]]
    idf = idf_table(dev)
    rep = {}
    for h in [acc[0]] + acc[1:]:
        rows = dv.rows(h["pid"], h["prompt"], range(len(dev)))
        o = outcome_rate(dev, dev_ids, [r["summary"] for r in rows], f"{out}/dev", client)
        rep[h["pid"]] = report_rows(dev, rows, o, idf)
    keys = MET + ["outcome", "rare", "names", "copy"]
    rmeans = {p: {k: statistics.mean(v) if (v := [r[k] for r in R if r[k] is not None]) else None for k in keys} for p, R in rep.items()}
    final = acc[-1]["pid"]
    vs_plain = {k: diff(rep[final], rep[f"{PFX}plain"], k) for k in keys} if final != f"{PFX}plain" else None
    gen_keys = [json.loads(l)["key"] for sub in ["dev", "train"] for l in open(f"{out}/{sub}/generations.jsonl")]
    summary = {"plain": mp, "steps": steps, "candidates": len(hist) - 1, "accepted": len(acc) - 1,
               "accepted_path": [{"step": h["step"], "j": h["j"], "pid": h["pid"], "metrics": h["metrics"]} for h in acc],
               "steps_without_candidates": [s for s in range(1, steps + 1) if not any(h["step"] == s for h in hist)],
               "gate_failures": {g: sum(g in h["failed"] for h in hist[1:]) for g in REASON},
               "final": {"pid": final, "prompt": acc[-1]["prompt"]}, "report_means": rmeans, "final_vs_plain": vs_plain,
               "overlap": overlap(hist) if len({h["step"] for h in hist[1:]}) > 1 else None,
               "cache_keys": {"generations": len(gen_keys), f"non_{PFX}": sum(not k.startswith(PFX) for k in gen_keys)},
               "words_cap": l5() if CAP else "plain mean",
               "claude": claude_cost(opt.records, f"{out}/optimizer_calls.jsonl") if SONNET else None,
               "minutes": round((time.time() - t0) / 60, 1)}
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    print("loop", json.dumps({k: summary[k] for k in ["candidates", "accepted", "gate_failures", "steps_without_candidates", "cache_keys", "minutes"]}), flush=True)


if __name__ == "__main__":
    main()
