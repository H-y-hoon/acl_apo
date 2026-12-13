# H26 stage 4 (experiment session 1): one final evaluation on test 319 (SAMSum test dialogues not in test 500).
# Prompts: start guide_len20_copy (H22, verbatim), H26 final (last accepted prompt of the loop), ex5 (P0 + the 5
# fixed gold examples, same prompt as noise_floor P0_ex5). Llama 8B, T=0.
# Checklist metrics with the frozen stage-0 test 319 checklists (H24 verdict prompt, Sonnet 4.6, T=0): outcome
# inclusion, coverage, error; plus speaker inclusion, words, one-sentence share, Density, discuss share, ROUGE-1.
# Differences final - start and final - ex5: paired bootstrap 95% and length-corrected intercept (hyp_h21.ols_boot).
# Second judge (stage 0 passed): the outcome slot is re-judged with claude-opus-5-5 exactly as hyp_h26_stage0
# (no temperature, max_tokens 16000); agreement and kappa with Sonnet are reported.
# Design card: jiyul-poc-repro/design_cards/H26.md
#   ../.venv/bin/python -m experiments.jiyul.hyp_h26_stage4 [--debug]
import json
import os
import statistics
import sys
from types import SimpleNamespace

import nltk
from openai import OpenAI

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_pilot as M
from experiments.jiyul.fewshot_baseline import OUT as FS_OUT, with_examples
from experiments.jiyul.hyp_common import HYP, record
from experiments.jiyul.hyp_h12 import speakers
from experiments.jiyul.hyp_h13 import run_test
from experiments.jiyul.hyp_h16 import DISCUSS
from experiments.jiyul.hyp_h19 import density
from experiments.jiyul.hyp_h24 import VERDICT, ask, checklist_items, compare, parse_json, run_cached, score
from experiments.jiyul.hyp_h26 import OUT as LOOP_OUT
from experiments.jiyul.hyp_h26_stage0 import OPUS, OPUS_PRICE, OUT as S0, kappa
from experiments.jiyul.metamorphic_loop import anth
from experiments.jiyul.run import load_samsum

OUT = f"{HYP}/H26_stage4"
KEYS = ["outcome", "coverage", "error", "speaker", "one_sent", "density", "discuss", "rouge1"]


def main():
    debug = "--debug" in sys.argv
    cdroot()
    out = OUT + ("_debug" if debug else "")
    os.makedirs(out, exist_ok=True)
    full = load_samsum("test")
    cl = [json.loads(l) for l in open(f"{S0}/checklists_test319.jsonl")]
    cl.sort(key=lambda r: r["full_test_index"])
    assert [r["full_test_index"] for r in cl] == json.load(open(f"{S0}/test319_full_index.json"))
    assert all(full[r["full_test_index"]].x == r["x"] for r in cl)
    if debug:
        cl = cl[:8]
    test = [full[r["full_test_index"]] for r in cl]
    items = [checklist_items(r["checklist"] or {}) for r in cl]

    hist = json.load(open(f"{LOOP_OUT}{'_debug' if debug else ''}/history.json"))
    acc = [h for h in hist if h["accepted"]]
    ex = [SimpleNamespace(**e) for e in json.load(open(f"{FS_OUT}/summary.json"))["examples"]]
    p0 = json.load(open(f"{M.OUT}/prompts.json"))["P0"]
    prompts = {"start": hist[0]["prompt"], "final": acc[-1]["prompt"], "ex5": with_examples(p0, ex)}
    assert prompts["start"] == json.load(open(f"{HYP}/H22_copy_words/prompts.json"))["guide_len20_copy"]
    json.dump(prompts | {"final_step": acc[-1]["step"], "accepted": len(acc) - 1}, open(f"{out}/prompts.json", "w"), indent=1)
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
    res = {k: run_test(task, p, test, f"{out}/test319_{k}.json") for k, p in prompts.items()}
    if acc[-1]["step"] == 0:  # no candidate accepted: the final prompt is the start prompt (same outputs)
        res["final"] = res["start"]

    claude = anth()

    def sonnet(args):
        i, s = args
        it = items[i]
        if not it:
            return {"verdict": None}
        text = ask(claude, VERDICT.format(d=test[i].x, s=s, items="\n".join(f"{j + 1}. {t}" for j, (t, _) in enumerate(it)),
                                          keys=", ".join(f'"{j + 1}": "present|missing|wrong"' for j in range(len(it)))))
        v = parse_json(text)
        return {"verdict": v, "raw": None if v else text}

    def opus(args):  # as hyp_h26_stage0.verdict
        i, s = args
        it = items[i]
        if not it:
            return {"verdict": None}
        m = claude.messages.create(model=OPUS, max_tokens=16000, messages=[{"role": "user", "content": VERDICT.format(
            d=test[i].x, s=s, items="\n".join(f"{j + 1}. {t}" for j, (t, _) in enumerate(it)),
            keys=", ".join(f'"{j + 1}": "present|missing|wrong"' for j in range(len(it))))}])
        text = "".join(b.text for b in m.content if b.type == "text")
        v = parse_json(text)
        return {"verdict": v, "raw": None if v else text, "in": m.usage.input_tokens, "out": m.usage.output_tokens, "stop": m.stop_reason}
    jobs = {f"{k}|{i}": (i, res[k][i]["pred"]) for k in res for i in range(len(test))}
    son = run_cached(f"{out}/verdicts_sonnet.jsonl", jobs, sonnet, workers=16)
    # Opus only where there is an outcome item
    opus_jobs = {k: v for k, v in jobs.items() if any(o for _, o in items[v[0]])}
    op = run_cached(f"{out}/verdicts_opus.jsonl", opus_jobs, opus, workers=16)

    def rows(name, store):
        r = []
        for i, (e, x) in enumerate(zip(test, res[name])):
            sc = score(items[i], (store.get(f"{name}|{i}") or {}).get("verdict")) or {}
            sp, s = speakers(e.x), x["pred"]
            r.append({"outcome": sc.get("outcome"), "coverage": sc.get("coverage"), "error": sc.get("error"),
                      "speaker": (sum(y.lower() in s.lower() for y in sp) / len(sp)) if sp else None, "words": x["words"],
                      "one_sent": float(len(nltk.sent_tokenize(s)) == 1), "density": density(e.x, s),
                      "discuss": float(bool(DISCUSS.search(s))), "rouge1": x["rouge1"]})
        return r
    R = {k: rows(k, son) for k in res}
    RO = {k: rows(k, op) for k in res}
    summary = {"n": len(test), "final_step": acc[-1]["step"], "accepted": len(acc) - 1,
               "conditions": {k: {key: (statistics.mean(v) if (v := [x[key] for x in R[k] if x[key] is not None]) else None) for key in KEYS + ["words"]} for k in res},
               "final-start": compare(R["final"], R["start"], KEYS + ["words"]),
               "final-ex5": compare(R["final"], R["ex5"], KEYS + ["words"])}
    # second judge on the outcome slot
    a, b = [], []
    for k in res:
        for i in range(len(test)):
            oj = [j for j, (_, o) in enumerate(items[i]) if o]
            vs, vo = (son.get(f"{k}|{i}") or {}).get("verdict"), (op.get(f"{k}|{i}") or {}).get("verdict")
            if oj and vs and vo:
                a.append(str(vs.get(str(oj[0] + 1), "missing")).lower())
                b.append(str(vo.get(str(oj[0] + 1), "missing")).lower())
    k3, p3 = kappa(a, b)
    k2, p2 = kappa([x == "present" for x in a], [x == "present" for x in b])
    summary["opus_outcome"] = {"n": len(a), "agree_3way": p3, "kappa_3way": k3, "agree_present": p2, "kappa_present": k2,
                               "conditions": {k: statistics.mean(v) if (v := [x["outcome"] for x in RO[k] if x["outcome"] is not None]) else None for k in res},
                               "final-start": compare(RO["final"], RO["start"], ["outcome"]), "final-ex5": compare(RO["final"], RO["ex5"], ["outcome"]),
                               "unparsed": sum(x["verdict"] is None for x in op.values()),
                               "usd": sum(x.get("in", 0) * OPUS_PRICE[0] + x.get("out", 0) * OPUS_PRICE[1] for x in op.values()) / 1e6}
    summary["sonnet_unparsed"] = sum(x["verdict"] is None for x in son.values() if x)
    summary["trajectory"] = [{"step": h["step"], "j": h["j"], "accepted": h["accepted"], "failed": h["failed"], "metrics": h["metrics"]} for h in hist]
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "trajectory"}), flush=True)
    if not debug:
        for k in res:
            ci = {}
            if k == "final":
                for pair in ["final-start", "final-ex5"]:
                    ci |= {f"{key}_{pair}": v["ci95"] for key, v in summary[pair].items()}
                    ci |= {f"{key}_len_adj_{pair}": v["len_adj"][1] for key, v in summary[pair].items() if "len_adj" in v}
            record("H26", f"stage4_{k}", "test319", summary["conditions"][k] | {"outcome_opus": summary["opus_outcome"]["conditions"][k]}, ci,
                   note=f"final step {acc[-1]['step']}, accepted {len(acc) - 1}; checklist verdicts Sonnet 4.6, outcome also Opus 5.5")


if __name__ == "__main__":
    main()
