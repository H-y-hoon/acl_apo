"""H33: unblind and tally the fabrication reading (design_cards/H33.md).
Run from CriSPO/: ../.venv/bin/python -m experiments.jiyul.hyp_h33_tally
"""
import collections, json, statistics

from experiments.jiyul.hyp_h33_sample import N_READERS, OUT, PIDS

TYPES = ["fabricated", "misattributed", "overstated", "other_error"]


def main():
    key = {k["code"]: k for k in json.load(open(f"{OUT}/key.json"))}
    out = {}
    for r in range(N_READERS):
        for l in open(f"{OUT}/reader{r}_out.jsonl"):
            d = json.loads(l)
            out[d["code"]] = d["errors"]
    assert set(out) == set(key), set(key) ^ set(out)
    res, nli_by = {}, {True: [], False: []}
    for pid in PIDS:
        codes = [c for c in key if key[c]["pid"] == pid]
        types = collections.Counter(e["type"] for c in codes for e in out[c])
        bad = sum(bool(out[c]) for c in codes)
        res[pid] = {"n": len(codes), "err_rate": bad / len(codes), "fab_rate": sum(any(e["type"] == "fabricated" for e in out[c]) for c in codes) / len(codes),
                    "types": {t: types[t] for t in TYPES}, "nli": statistics.mean(key[c]["nli"] for c in codes)}
        for c in codes:
            nli_by[bool(out[c])].append(key[c]["nli"])
    res["nli_mean_err_vs_clean"] = [statistics.mean(nli_by[True]), statistics.mean(nli_by[False]), len(nli_by[True]), len(nli_by[False])]
    json.dump(res, open(f"{OUT}/tally.json", "w"), indent=1)
    for pid in PIDS:
        r = res[pid]
        print(f"{pid:10s} err {r['err_rate']:.3f} fab {r['fab_rate']:.3f} nli {r['nli']:.3f} {r['types']}")
    print("nli mean (with error / clean, n):", res["nli_mean_err_vs_clean"])


if __name__ == "__main__":
    main()
