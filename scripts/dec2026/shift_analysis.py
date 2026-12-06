"""How different is the independent test set from the training set? Descriptive only (no model selection).

Output: artifacts/dec2026/results/s7_shift_analysis.txt (p08 quotes it)
    python3 scripts/dec2026/shift_analysis.py
"""
import re, collections, json, sys, warnings
warnings.filterwarnings("ignore")   # spurious matmul overflow warnings from the logistic regression
import numpy as np, pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
from common import load, OUT


class _Tee:   # print to the console and to the results file
    def __init__(self, *s): self.s = s
    def write(self, x): [f.write(x) for f in self.s]
    def flush(self): [f.flush() for f in self.s]


sys.stdout = _Tee(sys.__stdout__, open(OUT / "s7_shift_analysis.txt", "w"))
from src.preprocessing.tokenizers import tok_cpu

X, y, Xt, yt, tr, te = load()
tok = tok_cpu   # the deployed model's tokenizer (full-depth TC IDs, subfamily index kept)
CAZ = re.compile(r"^(GH|PL|CE|CBM|AA)\d+$"); TC = re.compile(r"^\d+\.[A-Z]\.\d+")
out = {}

# 1. class mix
cm = pd.DataFrame({"train_n": pd.Series(y).value_counts(), "test_n": pd.Series(yt).value_counts()}).fillna(0).astype(int)
cm["train_%"] = (100 * cm.train_n / cm.train_n.sum()).round(1); cm["test_%"] = (100 * cm.test_n / cm.test_n.sum()).round(1)
print("== 1. class mix ==\n", cm.sort_values("test_n", ascending=False).to_string())

# 2. locus composition
def comp(S):
    rows = []
    for s in S:
        genes = s.split(","); toks = tok(s)
        rows.append({"genes": len(genes), "null_frac": np.mean([g == "null" for g in genes]),
                     "cazymes": sum(bool(CAZ.match(t)) for t in toks), "transporters": sum(bool(TC.match(t)) for t in toks),
                     "multidomain_genes": sum("|" in g for g in genes)})
    return pd.DataFrame(rows)
ct, cs = comp(X), comp(Xt)
print("\n== 2. locus composition (median [IQR]) ==")
for c in ct:
    q = lambda d: f"{d[c].median():.2f} [{d[c].quantile(.25):.2f}-{d[c].quantile(.75):.2f}] mean {d[c].mean():.2f}"
    print(f"  {c:18s} train {q(ct)}   |  test {q(cs)}")

# 3. vocabulary
cv = CountVectorizer(tokenizer=tok, lowercase=False, token_pattern=None, binary=True).fit(list(X) + list(Xt))
A, B = cv.transform(X), cv.transform(Xt); voc = np.array(cv.get_feature_names_out())
pa, pb = np.asarray(A.mean(0)).ravel(), np.asarray(B.mean(0)).ravel()
in_tr = pa > 0
print(f"\n== 3. vocabulary ==\n  distinct tokens: train {in_tr.sum()}, test {(pb>0).sum()}, test tokens never seen in train: {((pb>0)&~in_tr).sum()}")
print(f"  share of test loci containing >=1 unseen token: {np.mean(np.asarray(B[:, ~in_tr].sum(1)).ravel() > 0):.3f}")
print(f"  Jensen-Shannon divergence of token-presence profiles: {jensenshannon(pa/pa.sum(), pb/pb.sum())**2:.3f} (0 = identical, 1 = disjoint)")
d = pd.DataFrame({"token": voc, "train_%loci": 100*pa, "test_%loci": 100*pb}); d["diff"] = d["test_%loci"] - d["train_%loci"]
print("  most OVER-represented in test:\n", d.sort_values("diff", ascending=False).head(10).round(1).to_string(index=False))
print("  most UNDER-represented in test:\n", d.sort_values("diff").head(10).round(1).to_string(index=False))

# 4. nearest neighbour similarity (Jaccard on token sets)
def jac(M1, M2):
    inter = (M1 @ M2.T).toarray(); s1 = np.asarray(M1.sum(1)); s2 = np.asarray(M2.sum(1)).T
    return inter / (s1 + s2 - inter + 1e-9)
Jtt = jac(A, A); np.fill_diagonal(Jtt, -1)
Jst = jac(B, A)
nn_tr = Jtt.max(1); nn_te = Jst.max(1)
same_tr = np.array([Jtt[i, y == y[i]].max() for i in range(len(y))])
nn_lab = y[Jst.argmax(1)]
print("\n== 4. nearest training neighbour (Jaccard on token sets) ==")
print(f"  train->other train loci: median max-sim {np.median(nn_tr):.3f}; share with an identical neighbour {np.mean(nn_tr>=0.999):.3f}")
print(f"  test ->train loci      : median max-sim {np.median(nn_te):.3f}; share with an identical neighbour {np.mean(nn_te>=0.999):.3f}")
for th in [0.5, 0.7, 0.9]:
    print(f"  share with nearest-neighbour similarity >= {th}: train {np.mean(nn_tr>=th):.3f}  test {np.mean(nn_te>=th):.3f}")
print(f"  test: nearest training locus has the SAME label: {np.mean(nn_lab==yt):.3f}")
bins = pd.cut(nn_te, [0, .3, .5, .7, .9, 1.01])
print("  test label agreement with nearest train locus, by similarity bin:\n",
      pd.DataFrame({"bin": bins, "agree": nn_lab == yt}).groupby("bin", observed=True).agree.agg(["size", "mean"]).round(3).to_string())

# 5. adversarial validation: can a classifier tell train from test?
Z = cv.transform(list(X) + list(Xt)); src = np.r_[np.zeros(len(X)), np.ones(len(Xt))]
p = cross_val_predict(LogisticRegression(C=1, max_iter=5000, class_weight="balanced"), Z, src,
                      cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
print(f"\n== 5. adversarial validation ==\n  ROC-AUC train-vs-test: {roc_auc_score(src, p):.3f} (0.5 = indistinguishable, 1.0 = fully separable)")

# 6. redundancy in test
bag = pd.Series([tuple(sorted(tok(s))) for s in Xt]); vc = bag.value_counts()
print(f"\n== 6. redundancy ==\n  test: {len(vc)} distinct gene sets among {len(Xt)} loci; the 10 most repeated cover {vc.head(10).sum()} loci; "
      f"loci whose gene set repeats: {(bag.map(vc)>1).mean():.3f}")
print(f"  test catalogs: " + ", ".join(f"{k} {v}" for k, v in te.cgc_name.str.extract(r'^([A-Za-z]+)')[0].value_counts().head(6).items()))

# 7. tokens that exist only in training (annotation-format differences)
ecami = lambda S: np.mean([bool(re.search(r"_e\d+", s)) for s in S])
print(f"\n== 7. format-only tokens ==\n  loci with eCAMI-style subfamily tags (e.g. GH28_e25): train {ecami(X):.3f}, test {ecami(Xt):.3f}")

# 8. test loci whose exact gene set (token multiset, deployed tokenizer) occurs in train
trkey = collections.defaultdict(list)
for s, lab in zip(X, y): trkey[tuple(sorted(tok(s)))].append(lab)
hit = [(trkey[k], l) for k, l in zip(bag, yt) if k in trkey]
same = np.mean([collections.Counter(ls).most_common(1)[0][0] == l for ls, l in hit]) if hit else float("nan")
print(f"\n== 8. exact matches ==\n  test loci whose exact gene set occurs in train: {len(hit)}; same label: {same:.3f}")
