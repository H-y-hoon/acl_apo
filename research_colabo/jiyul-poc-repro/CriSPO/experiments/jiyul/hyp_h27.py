# H27 (hypothesis ledger): outcome-selection loop with gates pre-registered on 2026-12-10 (before H26b results).
# Design card: jiyul-poc-repro/design_cards/H27.md. Reuses hyp_h26 (Scorer, measure, dev300) without changing it;
# the H26 caches (checklists, start dev outputs and verdicts) are copied once into the H27 folder and only read there.
#   loop   start guide_len20_copy (H22 verbatim); 15 steps x 3 candidates, Claude optimizer unchanged (Loop.propose).
#          Feedback: 100 of train 200 drawn anew each step (random.Random(2700 + step)); per summary only the outcome
#          slot as stated / missing / stated wrongly (checklist verdict "wrong"); no checklist text, no references.
#   gates  dev 300, paired bootstrap 95% over dialogues (hyp_common.paired_boot, 5,000 reps):
#          select  outcome(cand) - outcome(current accepted): lower bound > 0
#          vs start (r1): coverage lower > -0.02, speaker lower > -0.02, error upper < +0.03,
#                         mean words in [0.85, 1.15] x start, one-sentence share difference lower <= 0
#          judge and NLI differences are reported only. Among passing candidates of a step the highest outcome wins.
#   test   only if something was accepted: the last accepted prompt once on test 319 (hyp_h26b.test_eval: Sonnet
#          verdicts, Opus outcome re-judging, start/ex5 from H26_stage4), plus NLI differences.
#   --trajectory (2026-12-10, after H27): the optimizer also sees every earlier instruction with its dev scores and
#          the gates it failed (trajectory_text); output goes to H27_prereg_loop_traj. Default off = H27 as run.
#   --wide-gates (2026-12-10, after H27, F28): the fixed margins (-0.02, +0.03) were narrower than the between-prompt
#          half-widths (coverage 0.026, error 0.057), so coverage, speaker and error only fail when the difference
#          vs start is significant: coverage/speaker upper < 0, error lower > 0 (as H26b gates 2-3). Folder suffix _wide.
#   APO_BACKEND=qwen (H29, via experiments.jiyul.qwen_backend): folder suffix _qwen; copies only Sonnet checklists and
#          Llama summaries (H27) and Qwen dev verdicts (H29 stage 0), never Sonnet verdicts or judge calls.
#   ../.venv/bin/python -m experiments.jiyul.hyp_h27 [--debug] [--trajectory] [--wide-gates]
import hashlib
import json
import os
import random
import shutil
import statistics
import sys

from experiments import cdroot
from experiments.jiyul.hyp_common import HYP, paired_boot, record
from experiments.jiyul.hyp_h24 import CHECKLIST, ask, compare, parse_json
from experiments.jiyul.hyp_h26 import BAND, METRICS, N_FEEDBACK, OUT as H26, STEPS, Scorer, dev300, means, measure, samsum_ids
from experiments.jiyul.hyp_h26_stage4 import OUT as S4
from experiments.jiyul.hyp_h26b import test_eval
from experiments.jiyul.metamorphic_loop import anth
from experiments.jiyul.nli_minicheck import MiniCheck
from experiments.jiyul.run import load_samsum, load_samsum_train_dev_test

OUT = f"{HYP}/H27_prereg_loop"
SEED0 = 2700  # train resampling seed per step: random.Random(SEED0 + step); H26 used random.Random(step)
REASON = {"select": "did not state the outcome clearly more often than the current instruction",
          "coverage": "dropped other key information", "speaker": "named the speakers less often",
          "error": "stated more things wrongly than the starting instruction (e.g. invented decisions or agreements)",
          "words": "mean length outside the allowed range", "one_sent": "wrote one-sentence summaries more often than the starting instruction"}
LABEL = {"present": "stated", "missing": "missing", "wrong": "stated wrongly (not what the dialogue says)"}


def diffs(c, s):
    d = {}
    for k in METRICS:
        idx = [i for i in range(len(s)) if c[i][k] is not None and s[i][k] is not None]
        a, b = [c[i][k] for i in idx], [s[i][k] for i in idx]
        d[k] = {"diff": statistics.mean(a) - statistics.mean(b), "ci95": list(paired_boot(a, b)), "n": len(idx)}
    return d


def gates(m, ms, d_start, d_cur, wide=False):
    failed = []
    if d_cur["outcome"]["ci95"][0] <= 0:
        failed.append("select")
    if (d_start["coverage"]["ci95"][1] < 0) if wide else (d_start["coverage"]["ci95"][0] <= -0.02):
        failed.append("coverage")
    if (d_start["speaker"]["ci95"][1] < 0) if wide else (d_start["speaker"]["ci95"][0] <= -0.02):
        failed.append("speaker")
    if (d_start["error"]["ci95"][0] > 0) if wide else (d_start["error"]["ci95"][1] >= 0.03):
        failed.append("error")
    if not (BAND[0] * ms["words"] <= m["words"] <= BAND[1] * ms["words"]):
        failed.append("words")
    if d_start["one_sent"]["ci95"][0] > 0:
        failed.append("one_sent")
    return failed


def feedback(sc, idx, S, ver, lo, hi):
    shown = [(i, s, v["verdicts"][-1]) for i, s, v in zip(idx, S, ver) if v.get("outcome") is not None]
    n = {k: sum(o == k for _, _, o in shown) for k in LABEL}
    lines = ["Each summary was checked for one thing: whether it states how the conversation ended or what was decided (the outcome). "
             f"Dialogues with no outcome are left out. Of {len(shown)} summaries, the outcome is stated in {n['present']}, "
             f"missing in {n['missing']}, and stated wrongly in {n['wrong']}.",
             "",
             "A new instruction is accepted only if its summaries state the outcome more often without stating it wrongly more often, "
             f"while the mean summary length stays between {lo} and {hi} words and the summaries keep naming the speakers and the other key information."]
    for i, s, o in shown:
        lines += ["", f"<dialogue>\n{sc.exs[i].x}\n</dialogue>", f"<summary>{s}</summary>", f"Outcome: {LABEL.get(o, 'missing')}"]
    return "\n".join(lines)


def trajectory_text(hist):
    """Every instruction tried so far with its dev-300 scores and the gates it failed (--trajectory)."""
    lines = ["<history>", "Instructions tried so far, oldest first, each scored on 300 separate dialogues. "
             "'Outcome' = share of summaries that state the outcome; 'wrong' = share of summaries that state at least one thing wrongly. "
             "Learn from them: do not repeat changes that were rejected for the same reason."]
    for h in hist:
        m = h["metrics"]
        tag = "starting instruction" if h["step"] == 0 else f"step {h['step']} candidate {h['j'] + 1}"
        verdict = "accepted" if h["accepted"] else "rejected: " + "; ".join(REASON[g] for g in h["failed"])
        lines += ["", f"[{tag}] outcome {m['outcome']:.2f}, wrong {m['error']:.2f}, {m['words']:.1f} words, {verdict}",
                  f"<instruction>\n{h['prompt']}\n</instruction>"]
    return "\n".join(lines + ["</history>", "", ""])


def copy_caches_qwen(out):
    """H29 (APO_BACKEND=qwen): Sonnet checklists and Llama summaries from H27, Qwen dev verdicts from H29 stage 0.
    Sonnet verdicts and judge calls are never copied."""
    src = {"checklists.jsonl": OUT, "generations.jsonl": OUT, "verdicts.jsonl": f"{HYP}/H29_stage0_qwen"}
    for sub in ["dev", "train"]:
        os.makedirs(f"{out}/{sub}", exist_ok=True)
        for f, d in src.items():
            if os.path.exists(f"{d}/{sub}/{f}") and not os.path.exists(f"{out}/{sub}/{f}"):
                shutil.copy(f"{d}/{sub}/{f}", f"{out}/{sub}/{f}")


def copy_caches(out):
    for sub in ["dev", "train"]:
        os.makedirs(f"{out}/{sub}", exist_ok=True)
        for f in os.listdir(f"{H26}/{sub}"):
            if not os.path.exists(f"{out}/{sub}/{f}"):
                shutil.copy(f"{H26}/{sub}/{f}", f"{out}/{sub}/{f}")


def test_nli(out, prompt_rows, debug):
    """NLI of start / ex5 / final on test 319 and the paired differences (with length correction)."""
    full = load_samsum("test")
    idx = json.load(open(f"{HYP}/H26_stage0/test319_full_index.json"))
    s4 = S4 + ("_debug" if debug else "")
    res = {"start": json.load(open(f"{s4}/test319_start.json")), "ex5": json.load(open(f"{s4}/test319_ex5.json")), "final": prompt_rows}
    test = [full[j] for j in idx][:len(prompt_rows)]
    nli = MiniCheck()
    R = {k: [{"nli": n["nli"], "words": x["words"]} for n, x in zip(nli.score([(e.x, x["pred"]) for e, x in zip(test, v)]), v)] for k, v in res.items()}
    return {"conditions": {k: statistics.mean(r["nli"] for r in v) for k, v in R.items()},
            "final-start": compare(R["final"], R["start"], ["nli"]), "final-ex5": compare(R["final"], R["ex5"], ["nli"])}


def main():
    debug, traj, wide = "--debug" in sys.argv, "--trajectory" in sys.argv, "--wide-gates" in sys.argv
    qwen = os.environ.get("APO_BACKEND") == "qwen"  # H29: run through experiments.jiyul.qwen_backend
    tag = ("_traj" if traj else "") + ("_wide" if wide else "") + ("_qwen" if qwen else "")
    cdroot()
    out = OUT + tag + ("_debug" if debug else "")
    (copy_caches_qwen if qwen else copy_caches)(out)
    train, _, _ = load_samsum_train_dev_test(42)
    _, train_ids = samsum_ids("train", train)
    dev, dev_ids = dev300()
    ids = json.load(open(f"{H26}/ids.json"))
    assert dev_ids == ids["dev300_ids"] and train_ids == ids["train200_ids"]
    start_prompt = json.load(open(f"{HYP}/H22_copy_words/prompts.json"))["guide_len20_copy"]
    assert start_prompt == json.load(open(f"{H26}/history.json"))[0]["prompt"]
    if debug:
        train, train_ids, dev, dev_ids = train[:10], train_ids[:10], dev[:12], dev_ids[:12]
    n_fb, steps = (5, 1) if debug else (N_FEEDBACK, STEPS)

    claude = anth()

    def make_cl(d):  # only for debug-cache misses; the full run reads the copied H26 checklists
        text = ask(claude, CHECKLIST.format(d=d))
        cl = parse_json(text)
        return {"checklist": cl, "raw": None if cl else text}
    tr = Scorer(train, train_ids, f"{out}/train", make_cl)
    dv = Scorer(dev, dev_ids, f"{out}/dev", make_cl)
    nli = MiniCheck()

    s_rows = measure(dv, "start_r1", start_prompt, nli)
    ms = means(s_rows)
    lo, hi = round(BAND[0] * ms["words"]), round(BAND[1] * ms["words"])
    current, cur_rows = start_prompt, s_rows
    hist = [{"step": 0, "j": 0, "prompt": start_prompt, "metrics": ms, "failed": [], "accepted": True}]
    for step in range(1, steps + 1):
        idx = random.Random(SEED0 + step).sample(range(len(train)), min(n_fb, len(train)))
        pid = hashlib.sha256(current.encode()).hexdigest()[:12]
        S = tr.summaries(pid, current, idx)
        fb = feedback(tr, idx, S, tr.verdicts(idx, S), lo, hi)
        cands = tr.loop.propose(current, fb, trajectory_text(hist) if traj else "")
        best = None
        for j, c in enumerate(cands):
            rows = measure(dv, f"{'h29s' if qwen else 'h27s'}{step}c{j}", c, nli)  # h29s: copied H27 generations hold h27s keys (Sonnet-loop candidates)
            m = means(rows)
            d_start, d_cur = diffs(rows, s_rows), diffs(rows, cur_rows)
            failed = gates(m, ms, d_start, d_cur, wide)
            hist.append({"step": step, "j": j, "prompt": c, "metrics": m, "vs_start": d_start, "vs_current": d_cur,
                         "failed": failed, "accepted": False})
            if not failed and (best is None or m["outcome"] > best[1]):
                best = (c, m["outcome"], len(hist) - 1, rows)
        if best:
            current, cur_rows = best[0], best[3]
            hist[best[2]]["accepted"] = True
        print(f"step {step}: " + "; ".join(f"c{h['j']} out={h['metrics']['outcome']:.3f} dcur={h['vs_current']['outcome']['diff']:+.3f}"
                                          f"{[round(x, 3) for x in h['vs_current']['outcome']['ci95']]} w={h['metrics']['words']:.1f} failed={h['failed']}"
                                          for h in hist if h["step"] == step) + f" | current {means(cur_rows)['outcome']:.3f}", flush=True)
        json.dump(hist, open(f"{out}/history.json", "w"), indent=1)
    acc = [h for h in hist if h["accepted"]]
    summary = {"start_r1": ms, "band_words": [lo, hi], "train_seed": f"random.Random({SEED0} + step)", "candidates": len(hist) - 1,
               "accepted": len(acc) - 1, "accepted_at": [f"s{h['step']}c{h['j']}" for h in acc[1:]],
               "gate_failures": {g: sum(g in h["failed"] for h in hist[1:]) for g in ["select", "coverage", "speaker", "error", "words", "one_sent"]},
               "final": {"step": acc[-1]["step"], "j": acc[-1]["j"], "prompt": acc[-1]["prompt"], "metrics": acc[-1]["metrics"],
                         "vs_start": acc[-1].get("vs_start")}}
    print("loop", json.dumps({k: v for k, v in summary.items() if k != "final"}), flush=True)
    if (len(acc) > 1 or debug) and not qwen:  # debug exercises the test path; H29 (qwen) leaves test 319 to the main session (card stage 2)
        summary["test"] = test_eval(out, current, debug)
        summary["test"]["nli"] = test_nli(out, json.load(open(f"{out}/test319_sel.json")), debug)
        print("test", json.dumps(summary["test"]), flush=True)
        if not debug:
            t = summary["test"]
            ci = {f"{k}_{p}": v["ci95"] for p in ["sel-start", "sel-ex5"] for k, v in t[p].items()}
            ci |= {f"{k}_len_adj_{p}": v["len_adj"][1] for p in ["sel-start", "sel-ex5"] for k, v in t[p].items() if "len_adj" in v}
            record("H27" + tag, f"final_s{acc[-1]['step']}c{acc[-1]['j']}", "test319",
                   t["conditions"]["sel"] | {"outcome_opus": t["opus_outcome"]["conditions"]["sel"], "nli": t["nli"]["conditions"]["final"]},
                   ci, note="pre-registered gates loop; test 319 one prompt")
    if not debug:
        record("H27" + tag, "loop", "dev300", {"accepted": len(acc) - 1, "candidates": len(hist) - 1} | {f"final_{k}": v for k, v in acc[-1]["metrics"].items()},
               {f"{k}_final-start": v["ci95"] for k, v in (acc[-1].get("vs_start") or {}).items()}, note="pre-registered gates; dev only")
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
