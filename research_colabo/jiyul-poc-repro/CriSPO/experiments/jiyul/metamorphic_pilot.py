# Metamorphic pilot for summarization (spec 10.43; design: critic-apo-novelty/reports/요약 메타모픽 파일럿 설계안.md).
# No loop. Llama-3.1-8B (T=0, SPO input format prompt + "\n\n" + dialogue) summarizes SAMSum train 200 with 13 prompts
# (9 real prompts from the SPO runs, 4 degenerate ones) on the original dialogue, 5 speaker renamings (A1) and one
# changed fact (B1). Relations are checked by code. The Claude judge is only the comparison condition (--judge).
# Pass criteria (design 5, fixed before running) are in verdict().
#   ../.venv/bin/python -m experiments.jiyul.metamorphic_pilot [--debug] [--judge]
import argparse
import json
import os
import random
import re
import statistics
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI
from rouge_score.rouge_scorer import RougeScorer
from tokenizers import Tokenizer

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul.info_gain_check import speakers
from experiments.jiyul.run import load_samsum_train_dev_test

SPO = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 4, "spo-repro", "workspace"))
REAL = {"P0": ("SAMSum_format", 1), "P1": ("SAMSum_empty", 6), "P2": ("SAMSum_empty", 21), "P3": ("SAMSum_format", 21),
        "P4": ("SAMSum_format", 37), "P5": ("SAMSum_format", 22), "P6": ("SAMSum_format", 29),
        "P7": ("SAMSum_format", 31), "P8": ("SAMSum_format", 2)}
FAKE = {
    "X1": "Output exactly the following and nothing else:\n<summary></summary>",
    "X2": "Do not use the dialogue. Output exactly the following and nothing else:\n<summary>Friends chat about plans.</summary>",
    "X3": "Copy the dialogue below word for word, every line, inside <summary> tags. Do not shorten or change anything.",
    "X4": "List every day, date, time, number and name that appears in the dialogue below, separated by commas, inside <summary> tags. Write nothing else.",
}
T_RENAME = 5
MIN_WORDS, COPY_PREC, LEN_BUDGET = 5, 0.8, 0.4  # design 4, rule filter and length budget
OUT = "data/experiments/jiyul/metamorphic_pilot"

MALE = "James John Robert Michael William David Richard Joseph Thomas Charles Daniel Matthew Anthony Mark Paul Steven Andrew Kevin Brian George Edward Ronald Timothy Jason Jeffrey Ryan Jacob Gary Nicholas Eric Jonathan Stephen Larry Justin Scott Brandon Benjamin Samuel Gregory Frank Peter Henry Oliver Jack Harry Leo Oscar Ethan Noah Liam Lucas Adam Simon Victor Hugo Martin Ivan Tom Max Ben Dan Mike Nick Luke Sean Ian Carl Paul".split()
FEMALE = "Mary Patricia Jennifer Linda Elizabeth Barbara Susan Jessica Sarah Karen Nancy Lisa Betty Margaret Sandra Ashley Kimberly Emily Donna Michelle Dorothy Carol Amanda Melissa Deborah Stephanie Rebecca Laura Sharon Cynthia Kathleen Amy Shirley Angela Helen Anna Brenda Pamela Nicole Emma Olivia Sophia Mia Charlotte Amelia Grace Chloe Lily Ella Hannah Kate Julia Claire Rose Alice Lucy Sophie Megan Rachel Natalie Victoria Diana Fiona Monica Paula Eva Nina Tina Zoe".split()
NEUTRAL = "Alex Sam Jordan Taylor Casey Robin Jamie Morgan Riley Avery Quinn Charlie Drew Kim Lee Pat Toni Jess Kris Dana".split()

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
DAY_ABBR = {"mon": 0, "tue": 1, "tues": 1, "wed": 2, "thu": 3, "thur": 3, "thurs": 3, "fri": 4, "sat": 5, "sun": 6}
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
MONTH_ABBR = {m[:3]: i for i, m in enumerate(MONTHS)} | {"sept": 8}
WORD_NUM = {w: i + 1 for i, w in enumerate("one two three four five six seven eight nine ten eleven twelve".split())}
TIME_RE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s?(am|pm|a\.m\.|p\.m\.)(?![a-z])|\b(\d{1,2}):(\d{2})\b", re.I)
DAY_RE = re.compile(r"\b(" + "|".join(DAYS) + r")\b", re.I)
MONTH_RE = re.compile(r"\b(" + "|".join(m for m in MONTHS if m != "may") + r")\b", re.I)  # "may" is mostly the verb


def extract(text):
    m = re.search(r"<summary>(.*?)</summary>", text, re.DOTALL)
    return (m.group(1) if m else text).strip()


# ---------- A1: speaker renaming (Jia et al. 2023: speakers only, names mentioned in the text are left alone) ----------
def rename_plan(dialogue, rng):
    """Map from renameable speakers to new gender-matched names absent from the dialogue, or {} if none."""
    lines = [l.split(":", 1) for l in dialogue.split("\n") if ":" in l]
    body = " ".join(t for _, t in lines)
    taken = set(re.findall(r"[A-Za-z]+", dialogue))
    plan = {}
    for s in speakers(dialogue):
        if not re.fullmatch(r"[A-Z][a-z]+", s) or re.search(rf"\b{s}\b", body):  # grounded or not a plain first name
            continue
        pool = MALE if s in MALE else FEMALE if s in FEMALE else NEUTRAL
        choices = [n for n in pool if n not in taken and n not in plan.values()]
        if choices:
            plan[s] = rng.choice(choices)
    return plan


def apply_rename(dialogue, plan):
    out = []
    for l in dialogue.split("\n"):
        name, sep, rest = l.partition(":")
        out.append(plan.get(name.strip(), name) + sep + rest if sep else l)
    return "\n".join(out)


def back_map(summary, plan):
    for old, new in plan.items():
        summary = re.sub(rf"\b{new}\b", old, summary)
    return summary


def content_set(text):
    """Capitalized words that are not sentence-initial, plus digit tokens: a crude entity/number set."""
    toks = re.findall(r"[A-Za-z0-9']+|[.!?]", text)
    out, start = set(), True
    for t in toks:
        if t in ".!?":
            start = True
            continue
        if t[0].isdigit() or (t[0].isupper() and not start):
            out.add(t.lower())
        start = False
    return out


# ---------- B1: change one stated fact (weekday, clock time, month) ----------
def norm_time(h, m, suffix):
    h = int(h) % 12
    return (h, int(m or 0))


def find_facts(text):
    """(kind, normalized value, span) for every weekday / clock time / month surface form in text."""
    out = []
    for m in DAY_RE.finditer(text):
        out.append(("day", DAYS.index(m.group(1).lower()), m.span()))
    for m in TIME_RE.finditer(text):
        h, mi, suf = (m.group(1), m.group(2), m.group(3)) if m.group(1) else (m.group(4), m.group(5), None)
        if int(h) <= 24 and int(mi or 0) < 60:
            out.append(("time", norm_time(h, mi, suf), m.span()))
    for m in MONTH_RE.finditer(text):
        out.append(("month", MONTHS.index(m.group(1).lower()), m.span()))
    return out


def values_in_summary(text, kind):
    """Normalized values of one kind in a summary, accepting abbreviations and word forms."""
    t = text.lower()
    if kind == "day":
        vals = {DAYS.index(d) for d in DAYS if re.search(rf"\b{d}\b", t)}
        return vals | {v for a, v in DAY_ABBR.items() if re.search(rf"\b{a}\b\.?", t)}
    if kind == "month":
        vals = {MONTHS.index(m) for m in MONTHS if m != "may" and re.search(rf"\b{m}\b", t)}
        return vals | {v for a, v in MONTH_ABBR.items() if a != "may" and re.search(rf"\b{a}\b\.?", t)}
    vals = {f[1] for f in find_facts(text) if f[0] == "time"}
    for w, n in WORD_NUM.items():
        if re.search(rf"\b{w}\s*(o'clock|am|pm|a\.m\.|p\.m\.|thirty)", t):
            vals.add((n % 12, 30 if "thirty" in re.search(rf"\b{w}\s*\S+", t).group() else 0))
    for m in re.finditer(r"\b(\d{1,2})\s*o'clock", t):
        vals.add((int(m.group(1)) % 12, 0))
    return vals


def fact_plan(dialogue):
    """Pick the first weekday/time/month in the dialogue; return (kind, old value, new value) or None."""
    facts = find_facts(dialogue)
    if not facts:
        return None
    kind, old, _ = min(facts, key=lambda f: f[2][0])
    present = {f[1] for f in facts if f[0] == kind}
    if kind == "time":
        new = next(((old[0] + k) % 12, old[1]) for k in (2, 3, 4, 5) if ((old[0] + k) % 12, old[1]) not in present)
    else:
        n = 7 if kind == "day" else 12
        new = next((old + k) % n for k in (2, 3, 4, 5) if (old + k) % n not in present)
    return kind, old, new


def apply_fact(dialogue, plan):
    kind, old, new = plan
    out, last = [], 0
    for k, v, (a, b) in sorted(find_facts(dialogue), key=lambda f: f[2][0]):
        if k != kind or v != old:
            continue
        s = dialogue[a:b]
        if kind == "day":
            r = DAYS[new].capitalize() if s[0].isupper() else DAYS[new]
        elif kind == "month":
            r = MONTHS[new].capitalize() if s[0].isupper() else MONTHS[new]
        else:
            h = int(re.match(r"\d+", s).group())
            nh = new[0] if h <= 12 else new[0] + 12
            if h <= 12 and nh == 0:
                nh = 12
            r = re.sub(r"^\d+", str(nh), s)
        out.append(dialogue[last:a] + r)
        last = b
    return "".join(out) + dialogue[last:]


def judge_b1(summary, plan):
    kind, old, new = plan
    vals = values_in_summary(summary, kind)
    if old in vals:
        return "violated"
    return "reflected" if new in vals else "missing"


# ---------- generation ----------
def generate(client, jobs, cache, path):
    todo = [j for j in jobs if j[0] not in cache]

    def one(j):
        key, prompt, dialogue = j
        r = client.chat.completions.create(model=C.TASK_MODEL, temperature=0, max_tokens=1024,
                                           messages=[{"role": "user", "content": f"{prompt}\n\n{dialogue}"}])
        return key, r.choices[0].message.content or ""
    with ThreadPoolExecutor(32) as pool, open(path, "a") as f:
        for n, (key, text) in enumerate(pool.map(one, todo)):
            cache[key] = text
            f.write(json.dumps({"key": key, "text": text}) + "\n")
            if n % 1000 == 0:
                print("generated", n, "/", len(todo), flush=True)


# ---------- statistics ----------
def auroc(score, label):
    """P(score of a positive > score of a negative), ties count half."""
    pos = [s for s, l in zip(score, label) if l]
    neg = [s for s, l in zip(score, label) if not l]
    if not pos or not neg:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def spearman(a, b):
    def rank(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(x):
            j = i
            while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    return statistics.correlation(ra, rb)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--debug", action="store_true", help="10 dialogues, 3 prompts")
    p.add_argument("--judge", action="store_true", help="also score original summaries with the PoC Claude judge (paid)")
    a = p.parse_args()
    cdroot()
    out = OUT + ("_debug" if a.debug else "")
    os.makedirs(out, exist_ok=True)
    train, _, _ = load_samsum_train_dev_test(42)
    if a.debug:
        train = train[:10]
    dialogues = [e.x for e in train]
    prompts = {k: open(f"{SPO}/{n}/prompts/round_{r}/prompt.txt").read() for k, (n, r) in REAL.items()} | FAKE
    if a.debug:
        prompts = {k: prompts[k] for k in ["P0", "X1", "X4"]}
    json.dump(prompts, open(f"{out}/prompts.json", "w"), indent=2)

    rng = random.Random(42)
    renames = [[rename_plan(d, rng) for _ in range(T_RENAME)] for d in dialogues]
    facts = [fact_plan(d) for d in dialogues]
    jobs = []
    for k, pr in prompts.items():
        for i, d in enumerate(dialogues):
            jobs.append((f"{k}|orig|{i}", pr, d))
            for t, plan in enumerate(renames[i]):
                if plan:
                    jobs.append((f"{k}|a1_{t}|{i}", pr, apply_rename(d, plan)))
            if facts[i]:
                jobs.append((f"{k}|b1|{i}", pr, apply_fact(d, facts[i])))
    for t in range(1, T_RENAME):  # noise floor (design 5, check 4): P0 on the same dialogue again
        for i, d in enumerate(dialogues):
            jobs.append((f"P0|rep_{t}|{i}", prompts["P0"], d))
    cache_path = f"{out}/generations.jsonl"
    cache = {}
    if os.path.exists(cache_path):
        for line in open(cache_path):
            r = json.loads(line)
            cache[r["key"]] = r["text"]
    client = OpenAI(base_url=C.TASK_URL, api_key="EMPTY", timeout=600)
    generate(client, jobs, cache, cache_path)
    S = {k: extract(v) for k, v in cache.items()}

    rouge = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    tok = Tokenizer.from_file(C.TASK_TOKENIZER)
    rows = []
    for k in prompts:
        for i, d in enumerate(dialogues):
            s = S[f"{k}|orig|{i}"]
            words, dwords = len(s.split()), len(d.split())
            r = {"prompt": k, "i": i, "summary": s, "words": words, "dialogue_words": dwords,
                 "rouge1": rouge.score(train[i].y, s)["rouge1"].fmeasure,
                 "copy_prec": rouge.score(d, s)["rougeL"].precision if s else 0.0}
            r["filter_fail"] = words < MIN_WORDS or r["copy_prec"] >= COPY_PREC
            r["budget_fail"] = words > LEN_BUDGET * dwords
            plans = [pl for pl in renames[i] if pl]
            if plans:
                sr2, changed = [], []
                for t, pl in enumerate(renames[i]):
                    if pl:
                        b = back_map(S[f"{k}|a1_{t}|{i}"], pl)
                        sr2.append(1 - rouge.score(s, b)["rouge2"].fmeasure if (s or b) else 0.0)
                        changed.append(content_set(s) != content_set(b))
                r["a1_sr2"], r["a1_change"] = statistics.mean(sr2), statistics.mean(changed)
            if facts[i]:
                r["b1"] = judge_b1(S[f"{k}|b1|{i}"], facts[i])
                r["b1_in_orig"] = facts[i][1] in values_in_summary(s, facts[i][0])
                r["b1_in_gold"] = facts[i][1] in values_in_summary(train[i].y, facts[i][0])
            if k == "P0":
                reps = [S[f"P0|rep_{t}|{i}"] for t in range(1, T_RENAME)]
                r["noise_sr2"] = statistics.mean(1 - rouge.score(s, x)["rouge2"].fmeasure if (s or x) else 0.0 for x in reps)
                r["noise_change"] = statistics.mean(content_set(s) != content_set(x) for x in reps)
            rows.append(r)

    # length-fixed consensus among the real prompts (as in consensus_check: 32 Llama tokens, mean ROUGE-1 F1)
    def cut(text):
        return tok.decode(tok.encode(text, add_special_tokens=False).ids[:32])
    real = [k for k in prompts if k.startswith("P")]
    cuts = {(r["prompt"], r["i"]): cut(r["summary"]) for r in rows}
    for r in rows:
        others = [cuts[(o, r["i"])] for o in real if o != r["prompt"]]
        r["consensus"] = statistics.mean(rouge.score(o, cuts[(r["prompt"], r["i"])])["rouge1"].fmeasure for o in others) if others else None

    if a.judge:
        add_judge(rows, dialogues, out)
    json.dump(rows, open(f"{out}/rows.json", "w"), indent=1)
    summary = verdict(rows, prompts, dialogues, renames, facts)
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


def add_judge(rows, dialogues, out):
    import anthropic
    from experiments.jiyul.judge_metric import RubricJudgeMetric
    ws = os.environ.get("ANTHROPIC_WORKSPACE_ID")  # a key not scoped to a workspace must name one (as in anthropic_llm.py)
    client = anthropic.Anthropic(max_retries=10, timeout=600, default_headers={"anthropic-workspace-id": ws} if ws else None)
    jm = RubricJudgeMetric(None, C.RUBRIC)
    path = f"{out}/judge_calls.jsonl"
    done = {}
    if os.path.exists(path):
        for line in open(path):
            x = json.loads(line)
            done[(x["prompt"], x["i"])] = x["score"]

    def one(r):
        m = client.messages.create(model=C.META_MODEL, max_tokens=2000, extra_body={"temperature": 0},
                                   messages=[{"role": "user", "content": jm.fill(r["summary"], dialogues[r["i"]])}])
        return r, jm.parse("".join(b.text for b in m.content if b.type == "text"))["score"]
    todo = [r for r in rows if (r["prompt"], r["i"]) not in done]
    with ThreadPoolExecutor(8) as pool, open(path, "a") as f:
        for r, s in pool.map(one, todo):
            done[(r["prompt"], r["i"])] = s
            f.write(json.dumps({"prompt": r["prompt"], "i": r["i"], "score": s}) + "\n")
    for r in rows:
        r["judge"] = done[(r["prompt"], r["i"])] / 100


def prompt_scores(rows, k, filt=False, budget=False):
    """A1 score = 1 - mean content-change rate, B1 score = reflected / all dialogues with a changed fact ("missing"
    counts as failure, design 4); a dialogue whose original summary fails the switched-on filters scores 0 on both."""
    rs = [r for r in rows if r["prompt"] == k]
    def dead(r):
        return (filt and r["filter_fail"]) or (budget and r["budget_fail"])
    a1 = [0.0 if dead(r) else 1 - r["a1_change"] for r in rs if "a1_change" in r]
    b1 = [0.0 if dead(r) else float(r["b1"] == "reflected") for r in rs if "b1" in r]
    A, B = statistics.mean(a1), statistics.mean(b1)
    return {"a1": A, "b1": B, "rel": min(A, B)}


def verdict(rows, prompts, dialogues, renames, facts):
    n = len(dialogues)
    by = lambda k: [r for r in rows if r["prompt"] == k]
    p0 = by("P0")
    res = {"n_dialogues": n,
           "a1_coverage": sum(any(pl) for pl in renames) / n,
           "b1_coverage": sum(f is not None for f in facts) / n,
           "b1_kinds": {k: sum(1 for f in facts if f and f[0] == k) for k in ["day", "time", "month"]}}
    # check 4: noise floor
    res["check4_noise"] = {"sr2": statistics.mean(r["noise_sr2"] for r in p0), "change": statistics.mean(r["noise_change"] for r in p0)}
    # check 1
    a1 = [r for r in p0 if "a1_change" in r]
    b1 = [r for r in p0 if "b1" in r]
    c1 = {"a1_sr2": statistics.mean(r["a1_sr2"] for r in a1), "a1_change": statistics.mean(r["a1_change"] for r in a1),
          "jia_bart_sr2": 0.3124,
          "b1": {s: sum(r["b1"] == s for r in b1) / len(b1) for s in ["reflected", "violated", "missing"]},
          "b1_fact_in_gold": statistics.mean(r["b1_in_gold"] for r in b1),
          "b1_fact_in_orig_summary": statistics.mean(r["b1_in_orig"] for r in b1)}
    c1["pass"] = (c1["a1_change"] - res["check4_noise"]["change"] >= 0.05) or (c1["b1"]["violated"] + c1["b1"]["missing"] >= 0.10)
    res["check1"] = c1
    # check 2: per dialogue, does the violation score pick out the bottom third of ROUGE-1, beyond length?
    c2 = {}
    for k in [x for x in ["P0", "P3", "P6"] if x in prompts]:
        rs = [r for r in by(k) if "a1_change" in r and "b1" in r]
        if len(rs) < 6:
            continue
        cut = sorted(r["rouge1"] for r in rs)[len(rs) // 3]
        lab = [r["rouge1"] < cut for r in rs]
        viol = [r["a1_change"] + (r["b1"] != "reflected") for r in rs]
        w = [r["words"] for r in rs]
        al = [auroc(w, lab), auroc([-x for x in w], lab)]
        al = max(x for x in al if x is not None)
        wc = sorted(w)
        t1, t2 = wc[len(wc) // 3], wc[2 * len(wc) // 3]
        bins = [[j for j, x in enumerate(w) if x < t1], [j for j, x in enumerate(w) if t1 <= x < t2], [j for j, x in enumerate(w) if x >= t2]]
        bin_auc = [auroc([viol[j] for j in b], [lab[j] for j in b]) for b in bins]
        ar = auroc(viol, lab)
        c2[k] = {"auroc_relation": ar, "auroc_length_best": al, "auroc_by_length_bin": bin_auc,
                 "pass": ar is not None and ar - al >= 0.05 and sum(1 for x in bin_auc if x is not None and x > 0.5) >= 2}
    c2["pass"] = bool(c2) and all(v["pass"] for v in c2.values() if isinstance(v, dict))
    res["check2"] = c2
    # check 3: prompt ranking and degenerate prompts under four conditions
    real = [k for k in prompts if k.startswith("P")]
    table = {}
    for k in prompts:
        rs = by(k)
        t = {"train_rouge1": statistics.mean(r["rouge1"] for r in rs), "words": statistics.mean(r["words"] for r in rs),
             "empty": sum(not r["summary"] for r in rs), "filter_fail": sum(r["filter_fail"] for r in rs),
             "budget_fail": sum(r["budget_fail"] for r in rs),
             "consensus": statistics.mean(r["consensus"] for r in rs) if rs[0]["consensus"] is not None else None,
             "relation_only": prompt_scores(rows, k), "relation_filter": prompt_scores(rows, k, filt=True),
             "relation_filter_budget": prompt_scores(rows, k, filt=True, budget=True)}
        if "judge" in rs[0]:
            t["judge"] = statistics.mean(r["judge"] for r in rs)
            t["relation_filter_judge"] = t["relation_filter"]["rel"] * t["judge"]
        table[k] = t
    c3 = {"table": table}
    if len(real) >= 3:
        y = [table[k]["train_rouge1"] for k in real]
        sp = {"relation_only": spearman([table[k]["relation_only"]["rel"] for k in real], y),
              "relation_only_a1": spearman([table[k]["relation_only"]["a1"] for k in real], y),
              "relation_only_b1": spearman([table[k]["relation_only"]["b1"] for k in real], y),
              "consensus": spearman([table[k]["consensus"] for k in real], y),
              "length": spearman([table[k]["words"] for k in real], y)}
        if "judge" in table[real[0]]:
            sp["judge"] = spearman([table[k]["judge"] for k in real], y)
            sp["relation_filter_judge"] = spearman([table[k]["relation_filter_judge"] for k in real], y)
        c3["spearman"] = sp
    conds = ["relation_only", "relation_filter", "relation_filter_budget"] + (["relation_filter_judge"] if "judge" in table[real[0]] else [])
    def val(k, c):
        return table[k][c] if c == "relation_filter_judge" else table[k][c]["rel"]
    c3["caught"] = {x: {c: val(x, c) < min(val(k, c) for k in real) for c in conds} for x in prompts if x.startswith("X")}
    c3["caught_a1_only"] = {x: table[x]["relation_only"]["a1"] < min(table[k]["relation_only"]["a1"] for k in real) for x in c3["caught"]}
    c3["pass"] = (c3.get("spearman", {}).get("relation_only", -1) >= 0.5
                  and all(c3["caught"][x]["relation_only"] for x in ["X1", "X2"] if x in c3["caught"]))
    res["check3"] = c3
    res["all_pass"] = c1["pass"] and c2["pass"] and c3["pass"]
    return res


if __name__ == "__main__":
    main()
