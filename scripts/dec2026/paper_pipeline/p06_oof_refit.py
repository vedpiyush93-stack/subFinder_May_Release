#!/usr/bin/env python3
"""Refit the deployed config on every outer fold to recover what the saved probabilities lose.

The saved fold probabilities are normalised across substrates, so the per-substrate yes-vote
fractions the binomial p-values need cannot be read back from them, and no per-fold classifier
was saved. Each of the 25 fold models is refit here (same hyperparameters and seed, so the
refit must reproduce the saved probabilities -- checked to 1e-5) and gives:

  artifacts/dec2026/oof_vote_fractions.npz      V (5,345 x K) pooled in the 07c order: seed, fold, locus
  artifacts/dec2026/ablation/sig_gene_ablation_oof_outer<S>.csv
        port of scripts/13c_v2_sig_gene_pr.py: leave-one-token-out ablation against the TRUE
        substrate for every held-out locus of repeat S, with the deployed tokenizer; positive
        deltas only, top-1/3/5 tokens
  artifacts/dec2026/tables/table12_per_substrate_sig_pr_outer<S>.csv, table12_aggregate_sig_pr_outer<S>.csv

Ablation is run for repeats 42 (13c's default) and 43 (07c's --split-seed default, the repeat
the paper's figures use). Resumable: one cache file per fold under artifacts/dec2026/cache/oof/<config>/.
"""
from __future__ import annotations
import argparse, time
import numpy as np, pandas as pd
from scipy import sparse
from joblib import Parallel, delayed
import cfg

ABL_SEEDS = (42, 43)


def one_fold(config, seed, fold, tr, te, f_npz, f_csv, ablate):
    if f_npz.exists() and (not ablate or f_csv.exists()):
        return
    X, y = cfg.load_train()
    t0 = time.time()
    pipe = cfg.make_pipe(config).fit(X[tr], y[tr])
    classes = [str(c) for c in pipe.named_steps["vr"].classes_]
    z = np.load(cfg.PRED / config / f"r{seed}_f{fold}/probs_test.npz", allow_pickle=True)
    assert (z["idx"] == te).all() and classes == [str(c) for c in z["classes"]]
    Zte = pipe.named_steps["cv"].transform(X[te]).tocsr()
    clf = pipe.named_steps["vr"]
    V = np.column_stack([e.predict_proba(Zte)[:, 1] for e in clf.estimators_])
    P = clf.predict_proba(Zte)
    maxdiff = float(np.abs(P - z["probs"]).max())
    f_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f_npz, V=V, te=te, classes=np.array(classes), maxdiff=maxdiff, wall=time.time() - t0)
    if not ablate:
        return
    inv = {v: k for k, v in pipe.named_steps["cv"].vocabulary_.items()}
    pred = P.argmax(1)
    rows_mod, meta = [], []
    for i in range(Zte.shape[0]):
        r = Zte.getrow(i)
        for c in r.nonzero()[1]:
            m = r.tolil(); m[0, c] = 0
            rows_mod.append(m.tocsr()); meta.append((i, inv[c]))
    big = sparse.vstack(rows_mod) if rows_mod else sparse.csr_matrix((0, Zte.shape[1]))
    Pa = clf.predict_proba(big)
    out, k = [], 0
    for i, g in enumerate(te):
        ci = classes.index(y[g]); p0 = float(P[i, ci])
        toks = []
        while k < len(meta) and meta[k][0] == i:
            toks.append((meta[k][1], p0 - float(Pa[k, ci]))); k += 1
        pos = sorted([(t, d) for t, d in toks if d > 0], key=lambda x: -x[1])[:5]
        out.append({"idx": int(g), "fold": fold, "true": y[g], "pred": classes[int(pred[i])],
                    "prob_true": p0, "top1": pos[0][0] if pos else "",
                    "top3": ";".join(t for t, _ in pos[:3]), "top5": ";".join(t for t, _ in pos[:5]),
                    "top5_with_delta": ";".join(f"{t}:{d:+.4f}" for t, d in pos[:5])})
    pd.DataFrame(out).to_csv(f_csv, index=False)


def pr_tables(S, oof, X, tok, canon):
    """13c's per-substrate table: by locus (eligible = contains a listed family) and by family."""
    rows = []
    for s in sorted(set(oof.true)):
        blk = oof[oof.true == s]
        elig = hit = 0; scope, flag = set(), set()
        for _, r in blk.iterrows():
            have = set(tok(X[r.idx])) & canon[s]
            top = set(str(r.top3).split(";")) & canon[s] if isinstance(r.top3, str) else set()
            if have: elig += 1; hit += bool(top)
            scope |= have; flag |= top
        rows.append({"substrate": s, "n_total": len(blk), "n_eligible": elig, "hit_specific_at_K": hit,
                     "hit_family_at_K": 0, "hit_any_at_K": hit, "hit_rate_any": hit / elig if elig else 0.0,
                     "canon_specific_size": len(canon[s]), "canon_family_size": 0,
                     "in_scope_specific": len(scope), "in_scope_family": 0,
                     "flagged_specific": len(scope & flag), "flagged_family": 0,
                     "scope_recall_specific": len(scope & flag) / len(scope) if scope else 0.0,
                     "scope_recall_family": 0.0})
    pr = pd.DataFrame(rows).sort_values("hit_rate_any", ascending=False)
    pr.to_csv(cfg.TAB / f"table12_per_substrate_sig_pr_outer{S}.csv", index=False)
    e, h = pr.n_eligible.sum(), pr.hit_any_at_K.sum()
    sc, fl = pr.in_scope_specific.sum(), pr.flagged_specific.sum()
    pd.DataFrame([{"n_total": int(pr.n_total.sum()), "n_eligible": int(e), "hit_specific": int(h),
                   "hit_family": 0, "hit_any": int(h), "hit_rate_any": h / e if e else 0.0,
                   "hit_rate_specific_only": h / e if e else 0.0, "in_scope_specific": int(sc),
                   "in_scope_family": 0, "flagged_specific": int(fl), "flagged_family": 0,
                   "scope_recall_specific": fl / sc if sc else 0.0, "scope_recall_family": 0.0}]
                 ).to_csv(cfg.TAB / f"table12_aggregate_sig_pr_outer{S}.csv", index=False)
    return h, e, fl, sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    config = a.config or cfg.deployed()
    assert cfg.is_refittable(config) and config.split("__")[1].startswith("ET"), config
    X, y = cfg.load_train(); cls = sorted(set(y))
    cdir = cfg.CACHE / "oof" / config
    jobs = []
    for s, f, tr, te in cfg.outer_splits(X, y):
        jobs.append((s, f, tr, te, cdir / f"r{s}_f{f}.npz", cdir / f"abl_r{s}_f{f}.csv", s in ABL_SEEDS))
    todo = [j for j in jobs if not (j[4].exists() and (not j[6] or j[5].exists()))]
    print(f"[p06] {config}: refitting {len(todo)}/{len(jobs)} folds on {cfg.N_JOBS} workers", flush=True)
    t0 = time.time()
    Parallel(n_jobs=cfg.N_JOBS, batch_size=1)(delayed(one_fold)(config, *j) for j in todo)
    print(f"[p06] refits done in {(time.time() - t0) / 60:.1f} min", flush=True)

    V, idx, seed, fold, md = [], [], [], [], []
    for s, f, tr, te, fz, _, _ in jobs:
        z = np.load(fz, allow_pickle=True)
        assert [str(c) for c in z["classes"]] == cls and (z["te"] == te).all()
        V.append(z["V"]); idx.append(te); seed += [s] * len(te); fold += [f] * len(te)
        md.append(float(z["maxdiff"]))
    print(f"[p06] refit vs saved fold probabilities: max |diff| = {max(md):.2e}")
    assert max(md) < 1e-5, "refit does not reproduce the saved fold models"
    np.savez_compressed(cfg.OUT / "oof_vote_fractions.npz", V=np.concatenate(V), idx=np.concatenate(idx),
                        seed=np.array(seed), fold=np.array(fold), classes=np.array(cls), config=config)

    tok, canon = cfg.tokenizer(config), cfg.canon()
    for S in ABL_SEEDS:
        oof = pd.concat([pd.read_csv(j[5]) for j in jobs if j[0] == S], ignore_index=True)
        oof.to_csv(cfg.ABL / f"sig_gene_ablation_oof_outer{S}.csv", index=False)
        h, e, fl, sc = pr_tables(S, oof, X, tok, canon)
        print(f"[p06] repeat {S}: {len(oof)} loci ablated, OOF acc {(oof.true == oof.pred).mean():.4f}; "
              f"literature agreement by locus {h}/{e} = {100 * h / e:.1f}%, by family {fl}/{sc} = {100 * fl / sc:.1f}%")


if __name__ == "__main__":
    main()
