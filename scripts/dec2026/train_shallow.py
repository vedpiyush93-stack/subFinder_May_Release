"""The paper's 10 shallow configs on the Dec-2026 data, written in the May-2026 artifact layout so
scripts/dec2026/paper_pipeline/run_all.sh can rebuild every table and figure from them.

  artifacts/dec2026/predictions/<config>/r<seed>_f<fold>/{probs_test.npz, probs_train.npz, meta.json}
  artifacts/dec2026/independent_test/<config>.npz      (fit on all 1,069 -> 3,203 test CGCs)

Splits: src.splits.rskf_splits (5x5 RSKF, seeds 42-46) exactly as the paper. TC at full depth
(the paper's own tokenizers; cpuV2 keeps its 3-level tok_cpu_v2 by definition). Model seed 42.
Resumable: a fold with meta.json is skipped.
"""
import re, json, time, sys
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from common import load, metrics, ART
sys.path.insert(0, str(Path(__file__).resolve().parent / 'paper_pipeline'))
from cfg import make_pipe   # the bag configs' builder (CountVectorizer -> OvR forest)
from src.splits import rskf_splits
from src.embeddings.loader import load_word_vectors, load_doc2vec
from sklearn.multiclass import OneVsRestClassifier
from sklearn.ensemble import ExtraTreesClassifier
from imblearn.ensemble import BalancedRandomForestClassifier

X, y, Xt, yt, _, _ = load()
ET = dict(clf="ET", n=500, mf="log2", cw="balanced", msl=1, ovr=True)
BAG = {"cpuV2__ET500_log2": dict(tok="cpu_v2", vec="count", **ET),
       "cpu__ET500_log2": dict(tok="cpu", vec="count", **ET),
       "cv__BRF100": dict(tok="comma_pipe", vec="count", clf="BRF", n=100, ovr=True)}
EMB = {"ftCbow_MM__ET500_sqrt": ("fasttext_cbow", "meanmax", "ET500_sqrt"),
       "ftCbow__BRF100": ("fasttext_cbow", "mean", "BRF100"), "ftSg__BRF100": ("fasttext_sg", "mean", "BRF100"),
       "w2vCbow__BRF100": ("word2vec_cbow", "mean", "BRF100"), "w2vSg__BRF100": ("word2vec_sg", "mean", "BRF100"),
       "d2vDm__BRF100": ("doc2vec_dm", "doc", "BRF100"), "d2vDbow__BRF100": ("doc2vec_dbow", "doc", "BRF100")}

def toks(s):  # the paper's tok_comma_pipe, TC at full depth
    return [t for t in re.split(r"[,|]", str(s)) if t]

def featurize(arch, pool):
    if pool == "doc":
        m = load_doc2vec(arch)
        def one(s):
            m.random = np.random.RandomState(42); return m.infer_vector(toks(s))
    else:
        wv = load_word_vectors(arch); d = wv.vector_size
        def one(s):
            V = []
            for t in toks(s):
                try: V.append(wv[t])
                except (KeyError, AttributeError): V.append(np.zeros(d, np.float32))
            V = np.stack(V) if V else np.zeros((1, d), np.float32)
            return np.concatenate([V.mean(0), V.max(0)]) if pool == "meanmax" else V.mean(0)
    return np.array([one(s) for s in X], np.float32), np.array([one(s) for s in Xt], np.float32)

def emb_clf(name, seed=42):
    if name == "BRF100":
        return OneVsRestClassifier(BalancedRandomForestClassifier(100, sampling_strategy="auto", replacement=False, bootstrap=True,
                                                                  class_weight="balanced", random_state=seed, n_jobs=1))
    return OneVsRestClassifier(ExtraTreesClassifier(500, max_features="sqrt", class_weight="balanced", bootstrap=False,
                                                    random_state=seed, n_jobs=1))

# Features go to disk once; workers memory-map them. (Shipping the arrays inside every task's
# pickled closure starved the workers: the parent spent its time serialising ~60 MB per task.)
FDIR = ART / "feat_cache"; FDIR.mkdir(parents=True, exist_ok=True)
t0 = time.time()
for cfg, (arch, pool, _) in EMB.items():
    f = FDIR / f"{arch}_{pool}_tcfull.npz"
    if not f.exists():
        F, Ft = featurize(arch, pool); np.savez(f, F=F, Ft=Ft)
print(f"[p3] embedding features ready in {time.time()-t0:.0f}s", flush=True)
_FE = {}
def _fe(arch, pool):
    k = (arch, pool)
    if k not in _FE:
        z = np.load(FDIR / f"{arch}_{pool}_tcfull.npz"); _FE[k] = (z["F"], z["Ft"])
    return _FE[k]

def model(cfg):
    return make_pipe(cfg) if cfg in BAG else emb_clf(EMB[cfg][2])
def feats(cfg, idx=None, test=False):
    if cfg in BAG: return (Xt if test else X if idx is None else X[idx])
    F, Ft = _fe(*EMB[cfg][:2]); return Ft if test else (F if idx is None else F[idx])
def classes_of(m):
    return m.classes_ if hasattr(m, "classes_") else m.named_steps["clf"].classes_

def run_fold(cfg, seed, fold, tr, te):
    od = ART / "predictions" / cfg / f"r{seed}_f{fold}"
    if (od / "meta.json").exists(): return cfg, json.load(open(od / "meta.json"))["test_acc"]
    t = time.time(); m = model(cfg).fit(feats(cfg, tr), y[tr]); wall = time.time() - t
    cl = np.array(classes_of(m), dtype=object); Pte = m.predict_proba(feats(cfg, te)); Ptr = m.predict_proba(feats(cfg, tr))
    od.mkdir(parents=True, exist_ok=True)
    np.savez(od / "probs_test.npz", probs=Pte.astype(np.float32), classes=cl, idx=te)
    np.savez(od / "probs_train.npz", probs=Ptr.astype(np.float32), classes=cl, idx=tr)
    acc = float((cl[Pte.argmax(1)] == y[te]).mean())
    json.dump({"shorthand": cfg, "seed": seed, "fold": fold, "test_acc": acc, "wall_sec": wall,
               "n_test": int(len(te)), "n_train": int(len(tr))}, open(od / "meta.json", "w"), indent=2)
    return cfg, acc

def run_test(cfg):
    m = model(cfg).fit(feats(cfg), y); P = m.predict_proba(feats(cfg, test=True)); cl = np.array(classes_of(m), dtype=object)
    (ART / "independent_test").mkdir(parents=True, exist_ok=True)
    np.savez(ART / "independent_test" / f"{cfg}.npz", probs=P.astype(np.float32), classes=cl)
    return cfg, metrics(yt, cl[P.argmax(1)])

cfgs = list(BAG) + list(EMB)
splits = [(s, f, tr, te) for s, f, tr, te, _, _ in rskf_splits(y)]
t1 = time.time()
res = Parallel(n_jobs=16, batch_size=1)(delayed(run_fold)(c, *sp) for c in cfgs for sp in splits)
print(f"[p3] {len(res)} CV fits in {(time.time()-t1)/60:.1f} min", flush=True)
tests = dict(Parallel(n_jobs=10)(delayed(run_test)(c) for c in cfgs))
for c in cfgs:
    a = np.array([acc for cc, acc in res if cc == c])
    print(f"{c:24s} 5x5 CV {a.mean():.4f} ± {a.std(ddof=1):.4f}   TEST acc {tests[c]['acc']:.4f}  macroF1 {tests[c]['macro_f1']:.4f}", flush=True)
