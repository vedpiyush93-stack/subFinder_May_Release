#!/usr/bin/env python3
"""Port of scripts/05_calibrate_best.py to the Dec-6 data (13 classes), for the deployed config.

For each outer fold of the 5x5 RSKF (seeds 42-46), scored on that fold's held-out loci:
  uncalibrated         the saved fold probabilities
  temperature_scaling  T fit on an inner 5-fold OOF of the outer-train rows (ECE objective),
                       applied to the saved probabilities
  isotonic_cv5         sklearn CalibratedClassifierCV(isotonic, cv=5) on the outer-train rows
  sigmoid_cv5          sklearn CalibratedClassifierCV(sigmoid, cv=5)
Per repeat the five folds are pooled (every locus once); the report gives the mean and s.d.
over the five repeats, in the column layout of the paper's artifacts/calibration_report.csv
(method, accuracy, accuracy_sd, ece_10bin, ece_sd, T), T being the mean of the 25 fold T's.

Deployment bundle (artifacts/dec2026/final_model.pkl): the pipeline fit on all 1,069 loci and T fit by
inner 5-fold CV on all of them -- same keys as artifacts/final_model_v2.pkl.

Resumable: each outer fold is cached in artifacts/dec2026/cache/cal/<config>/r<seed>_f<fold>.npz and the
bundle is rebuilt only if missing or built for a different config (--force to redo).
"""
from __future__ import annotations
import argparse, pickle, time
import joblib
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import cfg
from src.calibration.temperature import fit_temperature_inner_cv, apply_temperature, _ece


def one_fold(config, seed, fold, tr, te, out):
    if out.exists():
        return seed, fold
    from sklearn.calibration import CalibratedClassifierCV
    X, y = cfg.load_train()
    cls = sorted(set(y))
    z = np.load(cfg.PRED / config / f"r{seed}_f{fold}/probs_test.npz", allow_pickle=True)
    assert (z["idx"] == te).all(), "saved fold indices differ from the RSKF split"
    col = np.array([[str(c) for c in z["classes"]].index(c) for c in cls])
    P_un = z["probs"][:, col].astype(np.float64)
    t0 = time.time()
    T, _ = fit_temperature_inner_cv(lambda: cfg.make_pipe(config), X[tr], y[tr],
                                    n_inner_folds=5, random_state=seed, objective="ece")
    P_t = apply_temperature(P_un, T)
    res = {}
    for meth in ("isotonic", "sigmoid"):
        c = CalibratedClassifierCV(cfg.make_pipe(config), method=meth, cv=5).fit(X[tr], y[tr])
        cc = np.array([list(c.classes_).index(k) for k in cls])
        res[meth] = c.predict_proba(X[te])[:, cc]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, te=te, P_un=P_un, P_t=P_t, P_iso=res["isotonic"], P_sig=res["sigmoid"], T=T,
             wall=time.time() - t0)
    return seed, fold


def deploy(config, out, force):
    if out.exists() and not force:
        b = joblib.load(out)
        if b.get("config") == config:
            return float(b["T"])
    X, y = cfg.load_train()
    cls = sorted(set(y))
    pipe = cfg.make_pipe(config).fit(X, y)
    T, _ = fit_temperature_inner_cv(lambda: cfg.make_pipe(config), X, y, n_inner_folds=5,
                                    random_state=42, objective="ece")
    # xz-compressed like the repo's other deployed bundles, to stay under GitHub's 100 MB file limit;
    # joblib.load() detects the compression.
    joblib.dump({"pipeline": pipe, "T": float(T), "classes": cls, "config": config,
                 "trained_on": f"all {len(X)} rows of {cfg.TRAIN_TSV.name}",
                 "calibration_method": "temperature_scaling_inner_cv5 (ECE objective)"},
                out, compress=("xz", 3))
    return float(T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--force-deploy", action="store_true")
    a = ap.parse_args()
    config = a.config or cfg.deployed()
    assert cfg.is_refittable(config), config
    X, y = cfg.load_train(); cls = sorted(set(y)); yi = np.array([cls.index(v) for v in y])
    cdir = cfg.CACHE / "cal" / config
    jobs = [(s, f, tr, te, cdir / f"r{s}_f{f}.npz") for s, f, tr, te in cfg.outer_splits(X, y)]
    todo = [j for j in jobs if not j[-1].exists()]
    print(f"[p05] {config}: {len(jobs) - len(todo)}/{len(jobs)} outer folds cached; "
          f"running {len(todo)} (+ deployment bundle) on {cfg.N_JOBS} workers", flush=True)
    t0 = time.time()
    bundle = cfg.OUT / "final_model.pkl"
    tasks = [delayed(deploy)(config, bundle, a.force_deploy)] + \
            [delayed(one_fold)(config, *j) for j in todo]
    out = Parallel(n_jobs=cfg.N_JOBS, batch_size=1, verbose=0)(tasks)
    T_dep = out[0]
    print(f"[p05] done in {(time.time() - t0) / 60:.1f} min; deployment T = {T_dep:.4f}", flush=True)

    per_rep = {m: [] for m in ("uncalibrated", "temperature_scaling", "isotonic_cv5 (sklearn)",
                               "sigmoid_cv5 (sklearn)")}
    Ts = []
    for s in cfg.REPS:
        P = {k: np.zeros((len(X), len(cls))) for k in per_rep}
        for f in range(cfg.NFOLD):
            z = np.load(cdir / f"r{s}_f{f}.npz")
            te = z["te"]; Ts.append(float(z["T"]))
            for k, kk in zip(per_rep, ("P_un", "P_t", "P_iso", "P_sig")):
                P[k][te] = z[kk]
        for k in per_rep:
            per_rep[k].append((float((P[k].argmax(1) == yi).mean()), _ece(P[k], yi)))
    rows = []
    for k, v in per_rep.items():
        v = np.array(v)
        rows.append(dict(method=k, accuracy=v[:, 0].mean(), accuracy_sd=v[:, 0].std(ddof=1),
                         ece_10bin=v[:, 1].mean(), ece_sd=v[:, 1].std(ddof=1),
                         T=f"{np.mean(Ts):.4f}" if k == "temperature_scaling" else "—"))
    rep = pd.DataFrame(rows)
    rep.to_csv(cfg.OUT / "calibration_report.csv", index=False)
    pd.DataFrame({"seed": np.repeat(cfg.REPS, cfg.NFOLD), "fold": np.tile(range(cfg.NFOLD), len(cfg.REPS)),
                  "T": Ts}).to_csv(cfg.OUT / "calibration_T_per_fold.csv", index=False)
    print(rep.to_string(index=False))
    print(f"[p05] wrote {cfg.OUT / 'calibration_report.csv'} and {bundle}")


if __name__ == "__main__":
    main()
