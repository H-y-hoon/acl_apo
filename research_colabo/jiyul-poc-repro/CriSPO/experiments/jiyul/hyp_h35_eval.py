# H35 stage 2 (design card jiyul-poc-repro/design_cards/H35.md, "2단계: 평가", fixed before results). No test data.
#   final prompts  A0 / A3: hyp/H35_loop_a0|a3/summary.json final; B OPRO / C CriSPO: compare_sonnet46_llama8b/
#                  {opro,crispo}_15steps_seed42_sonnet_nothink/summary.json final_prompt.
#   conditions     each final prompt as instruction only and + fixed 3 (H35_fixed3/examples.json); OPRO / CriSPO also
#                  + similar 3 (H35_fixed3/similar3.json, reference). Examples attached as hyp_h35_stage0.attach.
#                  References: plain (H32_eval rows), plain + fixed 3 / + similar 3 (H35_stage0 rows).
#   metrics        val300 (H30 stage 0b ids), Llama :8002 T=0, ROUGE-1/2/L F and words; paired bootstrap 95%.
#   main pairs     a3 - opro, a3 - crispo, and a3 - (the higher of opro / crispo in mean R-1); secondary a3_f3 - opro_f3,
#                  a3_f3 - crispo_f3; also a3 - a0, a3 - plain, a0 - plain.
#   reading        CriSPO final on dev 300 (hyp_h26.dev300) -> H35_eval/dev/generations.jsonl, key "h35c_final|<id>",
#                  for a hyp_h33_sample-style blinded sample (plain = H30_loop h30plain, A3 final = H35_loop_a3 dev).
#   ../.venv/bin/python -m experiments.jiyul.hyp_h35_eval [--debug]
import json
import os
import sys
import time

from experiments import cdroot
from experiments.jiyul import config as C
from experiments.jiyul.hyp_common import HYP
from experiments.jiyul.hyp_h26 import dev300
from experiments.jiyul.hyp_h30_stage0b import OUT as S0B, fresh300
from experiments.jiyul.hyp_h32_eval import OUT as EVAL
from experiments.jiyul.hyp_h35_stage0 import OUT as ST0, attach, compare, fixed3, generate, score_rows, similar3

OUT = f"{HYP}/H35_eval"
CMP = "data/experiments/jiyul/compare_sonnet46_llama8b"


def finals(debug):
    d = "_debug" if debug else ""
    P = {a: json.load(open(f"{HYP}/H35_loop_{a}{d}/summary.json"))["final"]["prompt"] for a in ["a0", "a3"]}
    steps = 1 if debug else 15
    for m in ["opro", "crispo"]:
        P[m] = json.load(open(f"{CMP}/{m}_{steps}steps_seed42{d}_sonnet_nothink/summary.json"))["final_prompt"]
    return P


def main():
    debug = "--debug" in sys.argv
    cdroot()
    out = OUT + ("_debug" if debug else "")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    exs, ids = fresh300()
    assert ids == json.load(open(f"{S0B}/ids.json"))
    if debug:
        exs, ids = exs[:6], ids[:6]
    F, f3, s3 = finals(debug), fixed3(), similar3()
    P = {}
    for c, p in F.items():
        P[c], P[f"{c}_f3"] = [p] * len(exs), [attach(p, f3)] * len(exs)
        if c in ["opro", "crispo"]:
            P[f"{c}_s3"] = [attach(p, s3[i]) for i in ids]
    json.dump({"finals": F, "first_prompt": {c: ps[0] for c, ps in P.items()}}, open(f"{out}/prompts.json", "w"), indent=1)
    S = generate(out, {f"h35e_{c}": ps for c, ps in P.items()}, exs, ids)
    rows = {c: score_rows(exs, ids, S[f"h35e_{c}"]) for c in P}
    json.dump(rows, open(f"{out}/rows.json", "w"))
    rows["plain"] = json.load(open(f"{EVAL}/rows.json"))["plain"][:len(exs)]
    st0 = json.load(open(f"{ST0}{'_debug' if debug else ''}/rows.json"))
    rows["plain_fixed3"], rows["plain_sim3"] = st0["plain_fixed3"][:len(exs)], st0["plain_sim3"][:len(exs)]
    assert all(r["id"] == i for R in rows.values() for r, i in zip(R, ids))

    _, pairs = compare(rows, ["a3"], ["opro", "crispo", "a0", "plain"])
    _, p2 = compare(rows, ["a3_f3"], ["opro_f3", "crispo_f3", "plain_fixed3"])
    _, p3 = compare(rows, ["a0"], ["plain"])
    means = compare(rows, list(rows), [])[0]
    best = max(["opro", "crispo"], key=lambda c: means[c]["rouge1"])
    pairs |= p2 | p3
    summary = {"n": len(exs), "finals": F, "means": means, "pairs": pairs, "main": {"best_of_opro_crispo": best,
               "a3_minus_best_rouge1": pairs[f"a3-{best}"]["rouge1"], "noninferior_margin": -0.02,
               "lower_gt_margin": pairs[f"a3-{best}"]["rouge1"]["ci95"][0] > -0.02},
               "max_words": {c: max(r["words"] for r in R) for c, R in rows.items()}}

    dev, dev_ids = dev300()
    if debug:
        dev, dev_ids = dev[:6], dev_ids[:6]
    os.makedirs(f"{out}/dev", exist_ok=True)
    generate(f"{out}/dev", {"h35c_final": [F["crispo"]] * len(dev)}, dev, dev_ids)
    summary["minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
    print("means", json.dumps({c: {k: round(v, 4) for k, v in m.items()} for c, m in means.items()}), flush=True)
    for p, d in pairs.items():
        print(p, json.dumps({k: [round(v["diff"], 4)] + [round(x, 4) for x in v["ci95"]] for k, v in d.items()}), flush=True)
    print("main", json.dumps(summary["main"]), "minutes", summary["minutes"], flush=True)


if __name__ == "__main__":
    main()
