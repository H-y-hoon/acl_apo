# H35 stage 0 (design card jiyul-poc-repro/design_cards/H35.md, "고정 정답 3개", "0단계", fixed before results).
#   pool     SAMSum train split, dialogue <= fewshot_baseline.MAX_EX_WORDS words, id not in the loops' train 200 /
#            dev 300 / the fresh val300 / SAMSum test.
#   fixed3   random.Random(35).sample(pool, 3) -> hyp/H35_fixed3/examples.json (every later condition reads it).
#   similar3 per val300 dialogue, the 3 pool dialogues with the highest cosine similarity of BERT embeddings
#            (bert-base-uncased, mean of the last hidden layer over tokens, max 512 tokens) -> H35_fixed3/similar3.json.
#            Reference only; the embedding model is used for this baseline only.
#   attach   examples are shown as in fewshot_baseline.with_examples; when the prompt holds the dialogue placeholder,
#            the same block (header, examples, "Now summarize this dialogue:") goes right before the placeholder.
#   eval     val300 (H30 stage 0b ids), Llama :8002 T=0, hyp_h30.message, ROUGE-1/2/L F and words:
#            plain + fixed3, plain + similar3; paired bootstrap 95% against plain (rows from H32_eval). No Claude calls.
#   ../.venv/bin/python -m experiments.jiyul.hyp_h35_stage0 [--debug]
import json
import os
import random
import statistics
import sys
import time
from types import SimpleNamespace

from datasets import load_dataset
from openai import OpenAI
from rouge_score.rouge_scorer import RougeScorer

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_pilot as M
from experiments.jiyul.fewshot_baseline import MAX_EX_WORDS, with_examples
from experiments.jiyul.hyp_common import HYP, paired_boot
from experiments.jiyul.hyp_h24 import run_cached
from experiments.jiyul.hyp_h26 import OUT as H26, dev300
from experiments.jiyul.hyp_h30 import message
from experiments.jiyul.hyp_h30_stage0b import OUT as S0B, fresh300
from experiments.jiyul.hyp_h32_eval import OUT as EVAL
from experiments.summarization.constants import ARTICLE_PLACEHOLDER

FIX = f"{HYP}/H35_fixed3"
OUT = f"{HYP}/H35_stage0"
KEYS = ["rouge1", "rouge2", "rougeL", "words"]
EMB = "bert-base-uncased"


def attach(prompt, examples):
    if ARTICLE_PLACEHOLDER not in prompt:
        return with_examples(prompt, examples)
    block = with_examples("", examples).lstrip("\n")
    return prompt.replace(ARTICLE_PLACEHOLDER, f"{block}\n\n{ARTICLE_PLACEHOLDER}")


def pool():
    ds = load_dataset("knkarthick/samsum")
    ids = json.load(open(f"{H26}/ids.json"))
    excl = set(ids["train200_ids"]) | set(dev300()[1]) | set(json.load(open(f"{S0B}/ids.json"))) | set(ds["test"]["id"])
    tr = ds["train"]
    return [{"id": r["id"], "x": r["dialogue"], "y": r["summary"]} for r in tr
            if r["id"] not in excl and r["dialogue"] and len(r["dialogue"].split()) <= MAX_EX_WORDS]


def fixed3():
    return [SimpleNamespace(**e) for e in json.load(open(f"{FIX}/examples.json"))["examples"]]


def similar3():
    """{val300 id: [3 pool examples]} as SimpleNamespace(id, x, y)."""
    s = json.load(open(f"{FIX}/similar3.json"))
    by = {e["id"]: e for e in s["pool"]}
    return {k: [SimpleNamespace(**by[i]) for i in v] for k, v in s["similar"].items()}


def embed(texts):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok, model = AutoTokenizer.from_pretrained(EMB), AutoModel.from_pretrained(EMB).cuda().eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(texts), 128):
            t = tok(texts[b:b + 128], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            h = model(**t).last_hidden_state
            m = t["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1)
            out.append(torch.nn.functional.normalize(e, dim=-1).cpu())
    return torch.cat(out)


def build():
    os.makedirs(FIX, exist_ok=True)
    P = pool()
    if not os.path.exists(f"{FIX}/examples.json"):
        ex = random.Random(35).sample(P, 3)
        json.dump({"pool_size": len(P), "seed": 35, "examples": ex}, open(f"{FIX}/examples.json", "w"), indent=1)
    if not os.path.exists(f"{FIX}/similar3.json"):
        val, vids = fresh300()
        E_pool, E_val = embed([e["x"] for e in P]), embed([e.x for e in val])
        top = (E_val @ E_pool.T).topk(3, dim=1).indices.tolist()
        sim = {v: [P[j]["id"] for j in t] for v, t in zip(vids, top)}
        used = {i for t in sim.values() for i in t}
        json.dump({"model": EMB, "pool_size": len(P), "similar": sim, "pool": [e for e in P if e["id"] in used]},
                  open(f"{FIX}/similar3.json", "w"))


def generate(out, pid_prompts, exs, ids, workers=32):
    """pid_prompts: {pid: [prompt per example]}; returns {pid: [summary per example]}."""
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)

    def gen(args):
        p, i = args
        r = task.chat.completions.create(model=C.TASK_MODEL, temperature=0, max_tokens=1024,
                                         messages=[{"role": "user", "content": message(p, exs[i].x)}])
        return {"text": r.choices[0].message.content or ""}
    jobs = {f"{pid}|{ids[i]}": (ps[i], i) for pid, ps in pid_prompts.items() for i in range(len(exs))}
    done = run_cached(f"{out}/generations.jsonl", jobs, gen, workers=workers)
    return {pid: [M.extract(done[f"{pid}|{i}"]["text"]) for i in ids] for pid in pid_prompts}


def score_rows(exs, ids, S):
    sc = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rows = []
    for e, i, s in zip(exs, ids, S):
        g = sc.score(e.y, s)
        rows.append({"id": i, "summary": s, "rouge1": g["rouge1"].fmeasure, "rouge2": g["rouge2"].fmeasure,
                     "rougeL": g["rougeL"].fmeasure, "words": len(s.split())})
    return rows


def compare(rows, a_list, b_list):
    means = {c: {k: statistics.mean(r[k] for r in R) for k in KEYS} for c, R in rows.items()}

    def diff(a, b, k):
        x, y = [r[k] for r in rows[a]], [r[k] for r in rows[b]]
        return {"diff": statistics.mean(x) - statistics.mean(y), "ci95": list(paired_boot(x, y))}
    pairs = {f"{a}-{b}": {k: diff(a, b, k) for k in KEYS} for a in a_list for b in b_list if a != b}
    return means, pairs


def main():
    debug = "--debug" in sys.argv
    cdroot()
    build()
    out = OUT + ("_debug" if debug else "")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    exs, ids = fresh300()
    assert ids == json.load(open(f"{S0B}/ids.json"))
    if debug:
        exs, ids = exs[:6], ids[:6]
    f3, s3 = fixed3(), similar3()
    P = {"plain_fixed3": [attach(C.INITIAL_PROMPT, f3)] * len(exs),
         "plain_sim3": [attach(C.INITIAL_PROMPT, s3[i]) for i in ids]}
    json.dump({"plain_fixed3": P["plain_fixed3"][0], "plain_sim3_first": P["plain_sim3"][0]}, open(f"{out}/prompts.json", "w"), indent=1)
    S = generate(out, {f"h35s0_{c}": ps for c, ps in P.items()}, exs, ids)
    rows = {c: score_rows(exs, ids, S[f"h35s0_{c}"]) for c in P}
    json.dump(rows, open(f"{out}/rows.json", "w"))
    old = json.load(open(f"{EVAL}/rows.json"))
    rows["plain"] = old["plain"][:len(exs)]
    assert all(r["id"] == i for r, i in zip(rows["plain"], ids))
    means, pairs = compare(rows, list(P), ["plain"])
    summary = {"n": len(exs), "means": means, "pairs": pairs, "minutes": round((time.time() - t0) / 60, 1)}
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    print("means", json.dumps({c: {k: round(v, 4) for k, v in m.items()} for c, m in means.items()}), flush=True)
    for p, d in pairs.items():
        print(p, json.dumps({k: [round(v["diff"], 4)] + [round(x, 4) for x in v["ci95"]] for k, v in d.items()}), flush=True)


if __name__ == "__main__":
    main()
