# Label-free signal check, stage 1 (spec 10.33; design: critic-apo-novelty/reports/비지도 관점 검증 실험 설계안.md). No loop.
# For each SAMSum validation dialogue (all 818), build 11 kinds of summaries, score each with the information gain the summary gives
# Llama about the dialogue (vLLM prompt log-probs, no reference, no judge), and compare with ROUGE-1 against the
# reference, which is used only to judge the signal.
#   python -m experiments.jiyul.info_gain_check [--debug]
import argparse
import json
import os
import re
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
from crispo.utilities.prompt_util import extract_xml_tag
from experiments.jiyul import config as C
from experiments.samsum.dataset import load_samsum
from experiments.summarization.constants import ARTICLE_PLACEHOLDER

BOS = 128000  # <|begin_of_text|>
HEAD, MID, BASE_HEAD = "Summary of a conversation:\n", "\n\nThe conversation:\n", "The conversation:\n"  # fixed frame (design 4.1)
BUDGETS = (16, 32, 64)  # form (i), fixed before any result, not taken from reference lengths (design 4.2)
GENUINE = ["P0", "P1", "P3", "PS", "O1", "O2", "O3"]  # Q-A ranks these only (design 5.5)
_DOC = f"Here is a document:\n\n{ARTICLE_PLACEHOLDER}\n\n"
GEN_PROMPTS = {  # P0 is the PoC initial prompt; the others change only the last line
    "P0": C.INITIAL_PROMPT,
    "P1": _DOC + "Summarize it in one sentence within <summary> tags.",
    "P3": _DOC + "Write a detailed summary within <summary> tags that covers everything in it.",
    "PS": _DOC + "Write a play-by-play summary within <summary> tags in the form 'A said ..., then B said ...'.",
}
OPRO_PROMPTS = "data/experiments/jiyul/compare/opro_seed42/prompts_dev.json"  # O1-O3: top 3 by dev score (gpt-oss run)


def speakers(dialogue):
    names = []
    for line in dialogue.split("\n"):
        name = line.split(":", 1)[0].strip() if ":" in line else ""
        if name and name not in names:
            names.append(name)
    return names


def copy_ratio(summary, dialogue):
    """Share of the summary's word 3-grams that appear verbatim in the dialogue (design 5.5, copy fallback)."""
    tri = lambda t: {tuple(t[i:i + 3]) for i in range(len(t) - 2)}
    s = tri(summary.lower().split())
    return len(s & tri(dialogue.lower().split())) / len(s) if s else 0.0


class Scorer:
    """Log-probs of the dialogue tokens with and without a summary in front, from one vLLM prompt_logprobs call each."""

    def __init__(self):
        self.tok = Tokenizer.from_file(C.TASK_TOKENIZER)
        self.client = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
        self.cache = {}

    def ids(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def logprobs(self, ids):
        key = tuple(ids)
        if key not in self.cache:
            r = self.client.completions.create(model=C.TASK_MODEL, prompt=ids, max_tokens=1, temperature=0,
                                               extra_body={"prompt_logprobs": 0})
            lp = r.choices[0].prompt_logprobs
            self.cache[key] = [lp[k][str(t)]["logprob"] for k, t in enumerate(ids) if k > 0]  # position 0 has none
        return self.cache[key]  # logprob of ids[1:]

    def dialogue(self, dialogue):
        """Dialogue token ids, a mask of name tokens (design 5.8), and its log-probs with no summary."""
        enc = self.tok.encode(dialogue, add_special_tokens=False)
        spans = [m.span() for n in speakers(dialogue) for m in re.finditer(rf"\b{re.escape(n)}\b", dialogue)]
        is_name = [any(a < e and s < b for s, e in spans) for a, b in enc.offsets]
        base = [BOS] + self.ids(BASE_HEAD) + enc.ids
        return enc.ids, is_name, self.logprobs(base)[-len(enc.ids):]

    def summary(self, s_ids, d_ids):
        """(log-probs of the summary tokens, log-probs of the dialogue tokens given the summary)."""
        head = [BOS] + self.ids(HEAD)
        lp = self.logprobs(head + s_ids + self.ids(MID) + d_ids)
        return lp[len(head) - 1:len(head) - 1 + len(s_ids)], lp[-len(d_ids):]


def generate(dev, debug):
    prompts = dict(GEN_PROMPTS)
    for i, p in enumerate(sorted(json.load(open(OPRO_PROMPTS)), key=lambda p: -p["score"])[:3], 1):
        prompts[f"O{i}"] = p["prompt"]
    llm = OpenAICompatLLM(C.TASK_MODEL, C.TASK_URL, C.TASK_TOKENIZER, max_new_tokens=1024, temperature=0.0)
    jobs = [(k, i, p.replace(ARTICLE_PLACEHOLDER, e.x)) for k, p in prompts.items() for i, e in enumerate(dev)]
    with ThreadPoolExecutor(16) as pool:
        outs = list(pool.map(lambda j: llm.generate(j[2]), jobs))
    rows = []
    for (k, i, _), out in zip(jobs, outs):
        s = extract_xml_tag(out, "summary")
        text = s if s is not None else out.split("<summary>")[-1]  # no closing tag: keep what follows the opening one
        rows.append({"kind": k, "i": i, "summary": text.strip(), "tag_missing": s is None})
    return rows, prompts


def rule_rows(dev, scorer):
    rows = []
    for i, e in enumerate(dev):
        x = e.x
        r_len = len(scorer.ids(e.y))
        rows += [
            {"kind": "R", "i": i, "summary": e.y},
            {"kind": "C", "i": i, "summary": scorer.tok.decode(scorer.ids(x)[:r_len])},  # copy, as long as R
            {"kind": "N", "i": i, "summary": ", ".join(speakers(x)) + "."},
            {"kind": "X", "i": i, "summary": dev[(i + 1) % len(dev)].y},  # another dialogue's reference
        ]
    return rows


def score_row(row, dev, scorer, dialogues):
    x = dev[row["i"]].x
    d_ids, is_name, base = dialogues[row["i"]]
    s_ids = scorer.ids(row["summary"])
    keep = [not n for n in is_name]

    def gains(ids):
        s_lp, d_lp = scorer.summary(ids, d_ids) if ids else ([], base)
        diff = [a - b for a, b in zip(d_lp, base)]
        return sum(diff), sum(d for d, k in zip(diff, keep) if k), -sum(s_lp)

    gain, gain_noname, cost = gains(s_ids)
    out = {
        "s_tokens": len(s_ids), "words": len(row["summary"].split()), "d_tokens": len(d_ids),
        "gain": gain, "gain_mean": gain / len(d_ids), "gain_noname": gain_noname, "cost": cost,
        "per_token": gain / len(s_ids) if s_ids else 0.0, "per_token_noname": gain_noname / len(s_ids) if s_ids else 0.0,
        "mdl": gain - cost, "mdl_noname": gain_noname - cost, "copy_ratio": copy_ratio(row["summary"], x),
    }
    out["per_token_copyadj"] = out["per_token"] * (1 - out["copy_ratio"])  # not mdl: mdl is often < 0, where (1 - r) rewards copying
    for n in BUDGETS:
        g, g_nn, _ = gains(s_ids[:n])
        out[f"b{n}"], out[f"b{n}_noname"] = g, g_nn
    return {**row, **out}


FORMS = [f"b{n}" for n in BUDGETS] + ["per_token", "mdl"]


def spearman(a, b):
    return a.rank().corr(b.rank())  # Series.corr(method="spearman") needs scipy, absent here


def stats(means):
    """Every quantity the pass criteria (design 5.5) read, from kind-level means (kinds x metrics)."""
    g = means.loc[GENUINE]
    out = {f"QA_spearman_{f}": spearman(g["rouge1"], g[f]) for f in FORMS + ["gain"]}
    out.update({f"QA_spearman_noname_{f}": spearman(g["rouge1"], g[f"{f}_noname"]) for f in FORMS})
    out["QB_b32_R_minus_P0"] = means.loc["R", "b32"] - means.loc["P0", "b32"]
    out["QB_b32_P1_minus_P3"] = means.loc["P1", "b32"] - means.loc["P3", "b32"]
    margin = lambda k, f: min(means.loc["R", f], means.loc["P1", f]) - means.loc[k, f]  # > 0: k is below R and P1
    out.update({f"QC_C_margin_{f}": margin("C", f) for f in ["per_token", "mdl", "per_token_copyadj"]})
    out.update({f"QC_PS_margin_{f}": margin("PS", f) for f in ["per_token", "mdl"]})
    out.update({f"names_N_margin_{f}": margin("N", f) for f in FORMS})
    out["sanity_X_gain_mean"] = means.loc["X", "gain_mean"]
    return out


def analyze(df, n_boot=1000, seed=0):
    """Point estimates plus 95% bootstrap intervals over dialogues (resampled with replacement)."""
    means = df.groupby("kind").mean(numeric_only=True)
    point = stats(means)
    wide = df.pivot(index="i", columns="kind").select_dtypes("number")  # (metric, kind) per dialogue
    rng = np.random.default_rng(seed)
    boots = [stats(wide.iloc[rng.integers(0, len(wide), len(wide))].mean().unstack(0)) for _ in range(n_boot)]
    ci = {k: [float(np.nanpercentile([b[k] for b in boots], q)) for q in (2.5, 97.5)] for k in point}
    per_dialogue = {}
    for f in FORMS:
        rs = [spearman(d["rouge1"], d[f]) for _, d in df[df.kind.isin(GENUINE)].groupby("i")]
        per_dialogue[f] = float(pd.Series(rs).mean())
    checks = {  # pass criteria fixed in design 5.5 before running; the CI says whether the sign is stable
        "QA_spearman_ge_0.6_some_form": any(point[f"QA_spearman_{f}"] >= 0.6 for f in FORMS),
        "QB_b32_R_ge_P0": bool(point["QB_b32_R_minus_P0"] >= 0),
        "QB_b32_P1_gt_P3": bool(point["QB_b32_P1_minus_P3"] > 0),
        "QC_C_below_R_P1": {f: bool(point[f"QC_C_margin_{f}"] > 0) for f in ["per_token", "mdl", "per_token_copyadj"]},
        "QC_PS_below_R_P1": {f: bool(point[f"QC_PS_margin_{f}"] > 0) for f in ["per_token", "mdl"]},
        "names_N_below_R_P1": {f: bool(point[f"names_N_margin_{f}"] > 0) for f in FORMS},
    }
    table = {k: {"point": float(v), "ci95": ci[k]} for k, v in point.items()}
    return means, {"estimates": table, "QA_per_dialogue_spearman_mean": per_dialogue, "checks": checks}


def plot(means, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(means["s_tokens"], means["gain"])
    for k, r in means.iterrows():
        ax.annotate(k, (r["s_tokens"], r["gain"]), textcoords="offset points", xytext=(4, 4))
    ax.set_xlabel("summary length (tokens, mean)")
    ax.set_ylabel("information gain (nats, mean)")
    fig.tight_layout()
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="first 3 dialogues")
    args = parser.parse_args()

    cdroot()
    data = load_samsum(split="validation")  # all 818: no sampling, test untouched (design 5.1)
    dev = [type(e)(x=e.x.replace("\r\n", "\n"), y=e.y) for e in (data[:3] if args.debug else data)]
    save_dir = "data/experiments/jiyul/info_gain_check" + ("_debug" if args.debug else "")
    os.makedirs(save_dir, exist_ok=True)
    scorer = Scorer()

    gen_path = f"{save_dir}/summaries.csv"
    if os.path.exists(gen_path):  # generation is the slow part; rescoring reuses it
        rows = pd.read_csv(gen_path, keep_default_na=False).to_dict("records")
    else:
        gen, prompts = generate(dev, args.debug)
        json.dump(prompts, open(f"{save_dir}/prompts.json", "w"), indent=2)
        rows = gen + rule_rows(dev, scorer)
        pd.DataFrame(rows).to_csv(gen_path, index=False)

    with ThreadPoolExecutor(16) as pool:
        dialogues = list(pool.map(lambda e: scorer.dialogue(e.x), dev))
        scored = list(pool.map(lambda r: score_row(r, dev, scorer, dialogues), rows))
    rouge = RougeScorer(["rouge1"], use_stemmer=True)
    for r in scored:
        r["rouge1"] = rouge.score(dev[r["i"]].y, r["summary"])["rouge1"].fmeasure
    df = pd.DataFrame(scored)
    df.to_csv(f"{save_dir}/scores.csv", index=False)

    means, result = analyze(df)
    means.to_csv(f"{save_dir}/kind_means.csv")
    plot(means, f"{save_dir}/length_vs_gain.png")
    result.update({"n_dialogues": len(dev), "tag_missing": int((df["tag_missing"].astype(str) == "True").sum())})  # str: the CSV reload gives "True"/"False"/""
    json.dump(result, open(f"{save_dir}/summary.json", "w"), indent=2)
    print(means[["words", "s_tokens", "rouge1", "gain", "b32", "per_token", "mdl", "copy_ratio"]].round(3).to_string())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
