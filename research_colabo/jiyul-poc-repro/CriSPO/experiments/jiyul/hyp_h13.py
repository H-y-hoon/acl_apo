# H13 (hypothesis ledger): do the 5 gold examples help through their style (spec 10.51)?
# Keeps the same 5 example dialogues and rewrites only their summaries, keeping facts and length:
#   formal    - formal written register (Long et al. 2024 style control)
#   narrative - "X and Y discuss ..." description of the conversation, the 8B's own default style
# Each variant is scored on test 500 against the gold-example baseline with a paired bootstrap.
# Claude Sonnet 4.6 rewrites 10 summaries; the 8B does the rest. Design card: jiyul-poc-repro/design_cards/H13.md
import json
import os
import random
import statistics
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from openai import OpenAI
from rouge_score.rouge_scorer import RougeScorer

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul import metamorphic_pilot as M
from experiments.jiyul.fewshot_baseline import OUT as FS_OUT, with_examples
from experiments.jiyul.metamorphic_loop import anth
from experiments.jiyul.run import load_samsum_train_dev_test

OUT = "data/experiments/jiyul/hyp/H13_example_style"
STYLES = {
    "formal": "Rewrite the summary in a formal, written register (complete formal sentences, no contractions or casual words). "
              "Keep exactly the same facts and about the same number of words.",
    "narrative": "Rewrite the summary as a description of the conversation, in the form \"<speakers> discuss/talk about ...\" "
                 "(describe what the speakers talk about rather than stating the outcome directly). "
                 "Keep exactly the same facts and about the same number of words.",
}


def rewrite(claude, style, dialogue, summary, exact=False):
    n = len(summary.split())
    rule = f" Use exactly {n} words (at most {n + 1})." if exact else ""
    m = claude.messages.create(model=C.META_MODEL, max_tokens=1000, extra_body={"temperature": 0}, messages=[{"role": "user", "content":
        f"<dialogue>\n{dialogue}\n</dialogue>\n\n<summary>{summary}</summary>\n\n{STYLES[style]}{rule} "
        "Answer with the rewritten summary only, inside <summary> tags."}])
    return M.extract("".join(b.text for b in m.content if b.type == "text"))


def run_test(task, prompt, test, path):
    if os.path.exists(path):
        return json.load(open(path))

    def one(e):
        r = task.chat.completions.create(model=C.TASK_MODEL, temperature=0, max_tokens=1024,
                                         messages=[{"role": "user", "content": f"{prompt}\n\n{e.x}"}])
        return M.extract(r.choices[0].message.content or "")
    with ThreadPoolExecutor(32) as pool:
        preds = list(pool.map(one, test))
    scorer = RougeScorer(["rouge1"], use_stemmer=True)
    rows = [{"pred": p, "rouge1": scorer.score(e.y, p)["rouge1"].fmeasure, "words": len(p.split())} for e, p in zip(test, preds)]
    json.dump(rows, open(path, "w"), indent=1)
    return rows


def paired_boot(a, b, reps=5000):
    rng = random.Random(42)
    n = len(a)
    d = sorted(statistics.mean(a[i] - b[i] for i in [rng.randrange(n) for _ in range(n)]) for _ in range(reps))
    return d[int(0.025 * reps)], d[int(0.975 * reps)]


def main():
    cdroot()
    os.makedirs(OUT, exist_ok=True)
    _, _, test = load_samsum_train_dev_test(42)
    p0 = json.load(open(f"{M.OUT}/prompts.json"))["P0"]
    ex = json.load(open(f"{FS_OUT}/summary.json"))["examples"]
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
    variants = {"gold": ex}
    rw_path = f"{OUT}/rewrites.json"
    if os.path.exists(rw_path):
        variants.update(json.load(open(rw_path)))
    else:
        claude = anth()
        for s in STYLES:
            variants[s] = [{"x": e["x"], "y": rewrite(claude, s, e["x"], e["y"])} for e in ex]
        json.dump({s: variants[s] for s in STYLES}, open(rw_path, "w"), indent=1)
    # length-exact rewrites (added 2026-12-10: the first rewrites were 22% and 51% longer than the gold examples)
    rw2 = f"{OUT}/rewrites_len.json"
    if not os.path.exists(rw2):
        claude = anth()
        json.dump({f"{s}_len": [{"x": e["x"], "y": rewrite(claude, s, e["x"], e["y"], exact=True)} for e in ex] for s in STYLES},
                  open(rw2, "w"), indent=1)
    variants.update(json.load(open(rw2)))
    res = {}
    for name, exs in variants.items():
        prompt = with_examples(p0, [SimpleNamespace(**e) for e in exs])
        res[name] = run_test(task, prompt, test, f"{OUT}/test_{name}.json")
    gold = [r["rouge1"] for r in res["gold"]]
    summary = {}
    for name, rows in res.items():
        r1 = [r["rouge1"] for r in rows]
        summary[name] = {"rouge1": statistics.mean(r1), "words": statistics.mean(r["words"] for r in rows),
                         "example_words": statistics.mean(len(e["y"].split()) for e in variants[name]),
                         "diff_vs_gold": statistics.mean(r1) - statistics.mean(gold),
                         "diff_ci95": paired_boot(r1, gold) if name != "gold" else None}
        print(name, summary[name], flush=True)
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
