# BERTScore helper for hyp_h21 (runs in .venv-vllm, which has torch; bert-score lives in jiyul-poc-repro/.bertscore_pkgs).
# Same setting as bertscore_current.py: roberta-large (package default for English), F1, rescaled with the baseline.
#   python hyp_h21_bertscore.py IN.json OUT.json    IN: {cond: {"cands": [...], "refs": [...]}}  OUT: {cond: [f1, ...]}
import json
import sys

from bert_score import BERTScorer

data = json.load(open(sys.argv[1]))
scorer = BERTScorer(lang="en", rescale_with_baseline=True)
out = {k: scorer.score(v["cands"], v["refs"])[2].tolist() for k, v in data.items()}
json.dump(out, open(sys.argv[2], "w"))
