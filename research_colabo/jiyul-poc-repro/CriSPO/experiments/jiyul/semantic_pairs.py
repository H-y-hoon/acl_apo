# Semantic relation pairs for judge-reliability checking (spec 10.44; design: 요약 메타모픽 파일럿 설계안.md 4, 5).
# Claude rewrites 50 SAMSum train dialogues so the outcome flips (B2) and picks the key line to delete in 50 others
# (B3). Llama-3.1-8B summarizes the edited dialogues with prompt P0 (SPO input format, T=0), and the PoC Claude judge
# (Sonnet 4.6, T=0) says whether the new summary reflects the edit. The labeling sheet (no judge verdicts) goes to an
# independent labeling agent; agreement is computed by --agree.
#   ../.venv/bin/python -m experiments.jiyul.semantic_pairs           # build pairs, summarize, judge, write sheet
#   ../.venv/bin/python -m experiments.jiyul.semantic_pairs --agree   # after labels.jsonl exists
import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import anthropic
from openai import OpenAI

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul.metamorphic_pilot import extract, OUT as PILOT
from experiments.jiyul.run import load_samsum_train_dev_test

OUT = "data/experiments/jiyul/semantic_pairs"
N_EACH = 50

FLIP = """Below is a chat dialogue. Edit it minimally so that its main outcome or decision is reversed (for example, an invitation that was accepted is now declined, a plan that was agreed is now cancelled, a yes becomes a no). Change as few lines as possible and keep every other line exactly as it is. If the dialogue has no outcome or decision that can be reversed this way, answer NONE.

<dialogue>
{d}
</dialogue>

Answer in exactly this format:
<change>one sentence describing what you changed and what the new outcome is</change>
<dialogue>the full edited dialogue</dialogue>"""

DELETE = """Below is a chat dialogue with numbered lines. Pick the single line whose removal would take away the most important fact or decision that a summary of this dialogue should mention. The rest of the dialogue must still read naturally without it. If no single line carries such a fact, answer NONE.

<dialogue>
{d}
</dialogue>

Answer in exactly this format:
<line>the line number</line>
<change>one sentence describing which fact or decision disappears when that line is removed</change>"""

JUDGE = """A dialogue was edited, and a summary was written for the original and for the edited dialogue. Decide whether the summary of the edited dialogue reflects the edit.

<original_dialogue>
{d}
</original_dialogue>
<edit>{change}</edit>
<summary_of_original>
{s0}
</summary_of_original>
<summary_of_edited>
{s1}
</summary_of_edited>

"Reflected" means the edited summary states the new outcome, or no longer states the removed fact, as the edit requires, and does not still state the old outcome or the removed fact. "Not reflected" means it still states the old outcome or the removed fact, or misstates the change. "Unclear" means neither summary mentions the affected content, or you cannot tell.

Answer with exactly one of: <verdict>reflected</verdict>, <verdict>not reflected</verdict>, <verdict>unclear</verdict>"""


def tag(text, name):
    m = re.search(rf"<{name}>(.*?)</{name}>", text, re.DOTALL)
    return m.group(1).strip() if m else None


def claude():
    ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")  # a key not scoped to a workspace must name one (as in anthropic_llm.py)
    return anthropic.Anthropic(max_retries=10, timeout=600, default_headers={"anthropic-workspace-id": ws} if ws else None)


def ask(client, text):
    m = client.messages.create(model=C.META_MODEL, max_tokens=4000, extra_body={"temperature": 0},
                               messages=[{"role": "user", "content": text}])
    return "".join(b.text for b in m.content if b.type == "text")


def build():
    train, _, _ = load_samsum_train_dev_test(42)
    p0 = json.load(open(f"{PILOT}/prompts.json"))["P0"]
    orig = {}
    for line in open(f"{PILOT}/generations.jsonl"):
        r = json.loads(line)
        if r["key"].startswith("P0|orig|"):
            orig[int(r["key"].split("|")[2])] = extract(r["text"])
    client = claude()
    pairs = []
    # B2 on dialogues 0,2,4,...; B3 on 1,3,5,... until N_EACH usable edits of each
    def flip(i):
        t = ask(client, FLIP.format(d=train[i].x))
        d, ch = tag(t, "dialogue"), tag(t, "change")
        return None if "NONE" in t[:20] or not d or not ch or d.strip() == train[i].x.strip() else {"i": i, "kind": "B2", "change": ch, "edited": d}

    def delete(i):
        lines = train[i].x.split("\n")
        t = ask(client, DELETE.format(d="\n".join(f"{n + 1}. {l}" for n, l in enumerate(lines))))
        n, ch = tag(t, "line"), tag(t, "change")
        if "NONE" in t[:20] or not n or not n.isdigit() or not 1 <= int(n) <= len(lines) or not ch:
            return None
        return {"i": i, "kind": "B3", "change": f"Line removed: \"{lines[int(n) - 1]}\". {ch}",
                "edited": "\n".join(l for k, l in enumerate(lines) if k != int(n) - 1)}
    with ThreadPoolExecutor(8) as pool:
        b2 = [x for x in pool.map(flip, range(0, 200, 2)) if x][:N_EACH]
        b3 = [x for x in pool.map(delete, range(1, 200, 2)) if x][:N_EACH]
    pairs = b2 + b3
    task = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)

    def summarize(p):
        r = task.chat.completions.create(model=C.TASK_MODEL, temperature=0, max_tokens=1024,
                                         messages=[{"role": "user", "content": f"{p0}\n\n{p['edited']}"}])
        return extract(r.choices[0].message.content or "")
    with ThreadPoolExecutor(32) as pool:
        for p, s in zip(pairs, pool.map(summarize, pairs)):
            p["s0"], p["s1"], p["dialogue"] = orig[p["i"]], s, train[p["i"]].x

    def judge(p):
        return (tag(ask(client, JUDGE.format(d=p["dialogue"], change=p["change"], s0=p["s0"], s1=p["s1"])), "verdict") or "unparsed").lower()
    with ThreadPoolExecutor(8) as pool:
        for p, v in zip(pairs, pool.map(judge, pairs)):
            p["judge"] = v
    for n, p in enumerate(pairs):
        p["id"] = n
    json.dump(pairs, open(f"{OUT}/pairs.json", "w"), indent=1)
    with open(f"{OUT}/sheet.md", "w") as f:  # what the labeler sees: no judge verdicts
        f.write("# Labeling sheet\n\nFor each pair, decide whether the summary of the edited dialogue reflects the edit.\n\n")
        f.write(JUDGE.split("<original_dialogue>")[0].strip() + "\n\n")
        f.write(JUDGE.split("</summary_of_edited>")[1].strip().replace("Answer with exactly one of: ", "Labels: ") + "\n\n")
        for p in pairs:
            f.write(f"## Pair {p['id']} ({p['kind']})\n\n### Original dialogue\n```\n{p['dialogue']}\n```\n\n### Edit\n{p['change']}\n\n"
                    f"### Summary of original\n{p['s0']}\n\n### Summary of edited\n{p['s1']}\n\n")
    print(len(b2), "B2 pairs,", len(b3), "B3 pairs;", {v: sum(p["judge"] == v for p in pairs) for v in {p["judge"] for p in pairs}})


def agree():
    pairs = json.load(open(f"{OUT}/pairs.json"))
    labels = {}
    for line in open(f"{OUT}/labels.jsonl"):
        r = json.loads(line)
        labels[int(r["id"])] = r["label"].strip().lower()
    rows = [(p, labels.get(p["id"])) for p in pairs]
    res = {}
    for kind in ["B2", "B3", "all"]:
        rs = [(p, l) for p, l in rows if l and (kind == "all" or p["kind"] == kind)]
        both = [(p, l) for p, l in rs if p["judge"] != "unclear" and l != "unclear"]
        res[kind] = {"n": len(rs), "agree_all": sum(p["judge"] == l for p, l in rs) / len(rs),
                     "agree_decided": sum(p["judge"] == l for p, l in both) / len(both) if both else None, "n_decided": len(both),
                     "judge": {v: sum(p["judge"] == v for p, _ in rs) for v in ["reflected", "not reflected", "unclear"]},
                     "labeler": {v: sum(l == v for _, l in rs) for v in ["reflected", "not reflected", "unclear"]}}
    dis = [p["id"] for p, l in rows if l and p["judge"] != l]
    import random
    rest = [p["id"] for p, l in rows if l and p["judge"] == l]
    spot = sorted(dis + random.Random(0).sample(rest, max(0, min(len(rest), 20 - len(dis)))))
    res["disagreements"], res["human_spot_check"] = dis, spot
    json.dump(res, open(f"{OUT}/agreement.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--agree", action="store_true")
    a = p.parse_args()
    cdroot()
    os.makedirs(OUT, exist_ok=True)
    agree() if a.agree else build()
