"""Facts about the Dec-2026 data quoted in the write-up, counted from the raw files.

Output: artifacts/dec2026/results/data_facts.txt      python3 scripts/dec2026/data_facts.py
"""
import re, gzip, collections
import numpy as np, pandas as pd
from common import load, OUT, ROOT
from src.preprocessing.tokenizers import tok_cpu, tok_comma_pipe

X, y, Xt, yt, tr, te = load()
out = []; w = out.append
w(f"train: {len(X)} loci, {len(set(y))} classes; test: {len(Xt)} loci, {len(set(yt))} classes")
w("train class counts: " + ", ".join(f"{k} {v}" for k, v in pd.Series(y).value_counts().sort_index().items()))
w("test class counts : " + ", ".join(f"{k} {v}" for k, v in pd.Series(yt).value_counts().sort_index().items()))

def twins(S, tok):
    keys = [tuple(sorted(tok(s))) for s in S]; c = collections.Counter(keys)
    with_twin = sum(c[k] > 1 for k in keys); surplus = len(keys) - len(c)
    return with_twin, surplus, len(c)
a, b, u = twins(X, tok_cpu)   # the deployed model's tokenizer
w(f"training set under tok_cpu: {a} of {len(X)} rows ({a/len(X):.1%}) have an identical twin; "
  f"{u} distinct loci; {b} surplus copies ({b/len(X):.1%})")

L = lambda S: max(len(tok_comma_pipe(s)) for s in S)
G = lambda S: max(len(s.split(",")) for s in S)
w(f"longest locus: train {L(X)} tokens / {G(X)} genes; test {L(Xt)} tokens / {G(Xt)} genes (deep input length = {max(L(X), L(Xt))})")

# the corpus records each transporter by its TC family, so labelled loci are compared in that form
corpus_form = lambda t: ".".join(t.split(".")[:3]) if re.match(r"^\d+\.[A-Z]\.\d+", t) else t
with gzip.open(ROOT / "data/unsupervised_corpus.txt.gz", "rt") as f:
    corpus = set(l.strip() for l in f)
for nm, split in [("genes split on ',' and '|'", r"[,|]")]:
    key = lambda s: " ".join(corpus_form(t) for t in re.split(split, s) if t)
    n = sum(key(s) in corpus for s in Xt)
    w(f"test loci found as the same gene list in the unsupervised corpus ({nm}, in the corpus's own form): {n} of {len(Xt)}")
    n = sum(key(s) in corpus for s in X)
    w(f"train loci found as the same gene list in the unsupervised corpus (same rule): {n} of {len(X)}")
txt = "\n".join(out); (OUT / "data_facts.txt").write_text(txt + "\n"); print(txt)
