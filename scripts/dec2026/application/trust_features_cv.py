#!/usr/bin/env python3
"""Held-out evidence for every cross-validation prediction of the deployed config, to learn when to trust a call.

For each of the 25 outer folds of the paper's 5x5 RSKF, the fold model is refit (same hyperparameters
and seed as the saved predictions; p06 checks that the refit reproduces them) and every held-out locus
gets what the web server shows for its top substrate:

  prob      temperature-scaled probability, with this fold's own T (cache/cal from p05)
  votes     yes-votes of the top substrate's 500 trees; padj = 13 * binomial tail (the server's p-value)
  known     labels in the locus that are in this fold's training vocabulary (the server's evidence count)
  keys      top-3 signature genes for the top substrate (leave-one-token-out drop, fold model and fold T)
  key_lit   whether any of those genes is listed for that substrate in the literature table
  ok        whether the top substrate is the true one

The same features are computed for the independent test set with the deployed model (reporting only).

Writes artifacts/dec2026/application/trust_features_{cv,test}.csv.gz. One cache file per fold under
artifacts/dec2026/cache/trust/<config>/, so a rerun skips finished folds.
"""
from __future__ import annotations
import os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[3]
SPACE = ROOT / "spaces/subfinder"
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/dec2026/paper_pipeline")]
import cfg  # noqa: E402
from src.calibration.temperature import apply_temperature  # noqa: E402
from src.lit_validation.canon import build_canon  # noqa: E402
from src.lit_validation.alias_map import SUBSTRATE_ALIAS  # noqa: E402

CONFIG = "cpu__ET500_log2"
A = ROOT / "artifacts/dec2026"
OUT = A / "application"
CACHE = A / "cache/trust" / CONFIG
NTREES, K_GENES = 500, 3
CANON = build_canon(SPACE / "Literature_Data_fam_substrate_mapping.tsv", SUBSTRATE_ALIAS)
t0 = time.time()
def log(m): print(f"[trust {time.time() - t0:6.1f}s] {m}", flush=True)


def is_gene(t):
    return t not in ("null", "") and not t.isdigit()


def key_genes(pipe, T, seqs, target, k=K_GENES):
    """The server's signature_genes_batch, for one substrate per locus and any fitted pipeline."""
    cv, clf = pipe.named_steps["cv"], pipe.named_steps["vr"]
    inv = {v: t for t, v in cv.vocabulary_.items()}
    Xv = cv.transform(seqs).tocsr()
    P0 = apply_temperature(clf.predict_proba(Xv), T)
    rows, cols, vals, owner, r = [], [], [], [], 0
    for i in range(Xv.shape[0]):
        lo, hi = Xv.indptr[i], Xv.indptr[i + 1]
        idx, dat = Xv.indices[lo:hi], Xv.data[lo:hi]
        for d in range(len(idx)):
            keep = np.arange(len(idx)) != d
            rows.append(np.full(keep.sum(), r, np.int32)); cols.append(idx[keep]); vals.append(dat[keep])
            owner.append((i, int(idx[d]))); r += 1
    out = [[] for _ in seqs]
    if not r:
        return out
    big = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                            shape=(r, Xv.shape[1])).tocsr()
    Pa = apply_temperature(clf.predict_proba(big), T)
    for row, (i, col) in enumerate(owner):
        tok = inv[col]
        if is_gene(tok):
            out[i].append((tok, float(P0[i, target[i]] - Pa[row, target[i]])))
    return [sorted(g, key=lambda x: -x[1])[:k] for g in out]


def features(pipe, T, P, V, seqs, truth, classes):
    vocab = set(pipe.named_steps["cv"].vocabulary_)
    tok = pipe.named_steps["cv"].tokenizer
    top = np.argsort(-P, axis=1)[:, 0]
    r = np.arange(len(seqs))
    votes = np.rint(V[r, top] * NTREES).astype(int)
    keys = key_genes(pipe, T, seqs, top)
    pred = classes[top]
    return pd.DataFrame({
        "pred": pred, "truth": truth, "ok": pred == truth, "prob": P[r, top],
        "votes": votes, "padj": np.minimum(1.0, len(classes) * binom.sf(votes - 1, NTREES, 0.5)),
        "known": [sum(1 for t in tok(s) if is_gene(t) and t in vocab) for s in seqs],
        "n_genes": [s.count(",") + 1 for s in seqs],
        "keys": [" ".join(t for t, _ in g) for g in keys],
        "key_drop1": [g[0][1] if g else 0.0 for g in keys],
        "key_lit": [any(t in CANON.get(p, set()) for t, _ in g) for g, p in zip(keys, pred)],
        "lit_present": [bool(set(t for t in tok(s) if is_gene(t)) & CANON.get(p, set())) for s, p in zip(seqs, pred)],
    })


def main():
    X, y = cfg.load_train()
    z = np.load(A / "oof_vote_fractions.npz", allow_pickle=True)
    classes = np.array([str(c) for c in z["classes"]])
    CACHE.mkdir(parents=True, exist_ok=True)
    parts = []
    for s, f, tr, te in cfg.outer_splits(X, y):
        fp = CACHE / f"r{s}_f{f}.csv.gz"
        if not fp.exists():
            m = (z["seed"] == s) & (z["fold"] == f)
            assert (z["idx"][m] == te).all()
            c = np.load(A / f"cache/cal/{CONFIG}/r{s}_f{f}.npz")
            assert (c["te"] == te).all()
            pipe = cfg.make_pipe(CONFIG, n_jobs=-1).fit(X[tr], y[tr])
            assert [str(k) for k in pipe.named_steps["vr"].classes_] == list(classes)
            Zte = pipe.named_steps["cv"].transform(X[te])
            V = np.column_stack([e.predict_proba(Zte)[:, 1] for e in pipe.named_steps["vr"].estimators_])
            assert np.abs(V - z["V"][m]).max() < 1e-9, "refit does not reproduce the saved vote fractions"
            d = features(pipe, float(c["T"]), c["P_t"], V, list(X[te]), y[te], classes)
            d.insert(0, "idx", te); d.insert(0, "fold", f); d.insert(0, "seed", s)
            d.to_csv(fp, index=False)
            log(f"r{s}_f{f}: refit reproduces the saved votes; {d.ok.mean():.3f} accurate")
        parts.append(pd.read_csv(fp, keep_default_na=False))
    cv = pd.concat(parts, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    cv.to_csv(OUT / "trust_features_cv.csv.gz", index=False, float_format="%.12g", compression={"method": "gzip", "mtime": 0})  # 12 digits: parallel tree sums differ in the last bit
    log(f"CV: {len(cv):,} held-out predictions, accuracy {cv.ok.mean():.4f}")

    # independent test set, deployed model exactly as served (reporting only)
    os.chdir(SPACE); sys.path.insert(0, str(SPACE))
    import engine
    os.chdir(ROOT)
    Xt, yt = cfg.load_test()
    P = apply_temperature(engine.PIPE.predict_proba(list(Xt)), engine.T)
    V = engine._vote_fractions(list(Xt))
    dt = features(engine.PIPE, engine.T, P, V, list(Xt), yt, np.array(engine.CLASSES))
    # the server's own signature genes must match this re-implementation
    top = np.argsort(-P, axis=1)[:, 0]
    ref = engine.signature_genes_batch(list(Xt[:300]), [[int(t)] for t in top[:300]], K_GENES)
    assert all(" ".join(t for t, _, _ in ref[i][top[i]]) == dt["keys"][i] for i in range(300))
    assert (dt.known.to_numpy() == np.array([engine.informative_tokens(s) for s in Xt])).all()
    dt.to_csv(OUT / "trust_features_test.csv.gz", index=False, float_format="%.12g", compression={"method": "gzip", "mtime": 0})  # 12 digits: parallel tree sums differ in the last bit
    log(f"test: {len(dt):,} predictions, accuracy {dt.ok.mean():.4f}; key genes match the server")


if __name__ == "__main__":
    main()
