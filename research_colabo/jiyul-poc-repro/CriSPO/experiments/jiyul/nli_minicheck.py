# Label-free NLI signal for the H19 loop arm (design card jiyul-poc-repro/design_cards/H19.md).
# MiniCheck-Flan-T5-Large (Tang et al. 2024), re-implemented after the official inference code
# (github.com/Liyan06/MiniCheck, minicheck/inference.py, read 2026-12-10) instead of installing the package:
#   document split into sentences (nltk, newline-aware), packed into chunks of <= 500 words; input
#   "predict: " + chunk + </s> + claim, max 2048 tokens; one decoder step from token 0; P(supported) =
#   softmax over the logits of token ids [3, 209] -> index 1; a claim's score is the max over chunks.
# Here each summary sentence is a claim and the summary score is the mean over its sentences (empty summary: 0).
import nltk
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

CKPT, CHUNK_WORDS, MAX_LEN, BATCH = "lytang/MiniCheck-Flan-T5-Large", 500, 2048, 32


def sents_with_newlines(text):
    out = []
    for block in text.split("\n"):
        out += nltk.sent_tokenize(block)
        out.append("\n")
    return out[:-1]


def chunks(doc):
    cur, n = [], 0
    for s in sents_with_newlines(doc) or [""]:
        w = len(s.split())
        if n + w > CHUNK_WORDS:
            yield " ".join(cur)
            cur, n = [s], w
        else:
            cur.append(s)
            n += w
    if cur:
        yield " ".join(cur)


class MiniCheck:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(CKPT)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(CKPT).cuda().eval()
        self.cache = {}

    def _probs(self, texts):
        out = []
        for b in range(0, len(texts), BATCH):
            x = self.tok(texts[b:b + BATCH], return_tensors="pt", padding=True, truncation=True, max_length=MAX_LEN).to("cuda")
            with torch.no_grad():
                lg = self.model(**x, decoder_input_ids=torch.zeros((x["input_ids"].size(0), 1), dtype=torch.long, device="cuda")).logits.squeeze(1)
            out += torch.softmax(lg[:, [3, 209]].float(), -1)[:, 1].tolist()
        return out

    def score(self, pairs):
        """pairs: [(dialogue, summary)] -> [{"nli": mean sentence prob, "sent_probs": [...], "chunks": n, "truncated": bool}]"""
        todo = [p for p in dict.fromkeys(pairs) if p not in self.cache]
        texts, index = [], []
        for k, (doc, summ) in enumerate(todo):
            cs = [c.replace(" \n ", "\n").strip() for c in chunks(doc)]
            cs = [c for c in cs if c] or [""]
            claims = nltk.sent_tokenize(summ)
            for si, cl in enumerate(claims):
                for c in cs:
                    texts.append("predict: " + c + self.tok.eos_token + cl)
                    index.append((k, si))
            self.cache[(doc, summ)] = {"sent_probs": [0.0] * len(claims), "chunks": len(cs),
                                       "truncated": any(len(self.tok(c).input_ids) > MAX_LEN - 64 for c in cs)}
        for (k, si), p in zip(index, self._probs(texts)):
            sp = self.cache[todo[k]]["sent_probs"]
            sp[si] = max(sp[si], p)
        for p in todo:
            sp = self.cache[p]["sent_probs"]
            self.cache[p]["nli"] = sum(sp) / len(sp) if sp else 0.0
        return [self.cache[p] for p in pairs]
