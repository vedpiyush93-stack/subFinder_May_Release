#!/usr/bin/env python3
"""The 26-configuration benchmark on the Dec-2026 data (port of scripts/04_benchmark.py + 04b).

Reads every artifacts/dec2026/predictions/<config>/r<seed>_f<fold>/{meta.json, probs_test.npz}
and writes

    artifacts/dec2026/per_fold_metrics.csv   one row per (config, seed, fold), paper columns
    artifacts/dec2026/leaderboard.csv        the 26 paper configs, ranked by 5x5 mean accuracy

Rows are keyed by the prediction directory's name. Accuracy is recomputed from probs_test.npz
against the training labels and checked against meta.json. Configurations with fewer than 25
trials are kept and flagged (n_trials, complete); the deployed config is chosen only among
complete ones. Rerunnable: it rebuilds from whatever artifacts exist.
"""
from __future__ import annotations
import json, sys
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_fscore_support, f1_score
import cfg

COLS = ["config", "shorthand", "family", "role", "featurizer", "classifier", "description",
        "repeat_seed", "fold", "acc", "classwise", "precision_macro", "recall_macro", "f1_macro",
        "best_substrate", "worst_substrate", "wall_sec", "epochs", "variant"]

FEAT_DESC = {"cpu": "CountVec tok_cpu (split , | _; full TC; subfamily index kept)",
             "cpuV2": "CountVec tok_cpu_v2 (split , | _; TC->3 levels; subfamily index dropped)",
             "cv": "CountVec tok_comma_pipe (split , |; full TC)"}
CLF_DESC = {"ET500_log2": "OvR(ExtraTrees n=500 log2 balanced bootstrap=False)",
            "ET500_sqrt": "OvR(ExtraTrees n=500 sqrt balanced bootstrap=False)",
            "BRF100": "OvR(BalancedRandomForest n=100)"}


def family_of(short):
    rep = "Counts" if short.split("__")[0] in ("cpu", "cpuV2", "cv") else "Embedding"
    if "__LSTMattn" in short: return "Deep: LSTM + attention"
    if "__LSTM" in short: return "Deep: LSTM"
    if "__JustAttn" in short: return "Deep: attention"
    if "__Trans" in short: return "Deep: transformer"
    if "BRF100" in short: return f"{rep} + BalancedRF"
    if "ET500" in short: return f"{rep} + ExtraTrees"
    return "other"


def main():
    X, y = cfg.load_train()
    rows, bad = [], []
    for mp in sorted(cfg.PRED.glob("*/r*_f*/meta.json")):
        d = mp.parent.parent.name
        pz = mp.parent / "probs_test.npz"
        if not pz.exists():
            print(f"[p04] skip {mp.parent} (no probs_test.npz)", file=sys.stderr); continue
        m = json.load(open(mp)); z = np.load(pz, allow_pickle=True)
        classes = [str(c) for c in z["classes"]]
        idx = z["idx"]; true = y[idx]
        pred = np.array(classes)[z["probs"].argmax(1)]
        acc = float((pred == true).mean())
        if abs(acc - m["test_acc"]) > 1e-9:
            bad.append((str(mp.parent), acc, m["test_acc"]))
        p, r, f1, _ = precision_recall_fscore_support(true, pred, average="macro", zero_division=0)
        per = f1_score(true, pred, average=None, labels=classes, zero_division=0)
        o = np.argsort(per)
        f_key, c_key = d.split("__", 1)
        rows.append(dict(config=d, shorthand=d, family=family_of(d),
                         role="deep" if d in cfg.DEEP else "shallow",
                         featurizer=FEAT_DESC.get(f_key, f_key), classifier=CLF_DESC.get(c_key, c_key),
                         description="", repeat_seed=m["seed"], fold=m["fold"], acc=acc, classwise="",
                         precision_macro=float(p), recall_macro=float(r), f1_macro=float(f1),
                         best_substrate=f"{classes[o[-1]]}={per[o[-1]]:.2f}",
                         worst_substrate=f"{classes[o[0]]}={per[o[0]]:.2f}",
                         wall_sec=m.get("wall_sec", np.nan), epochs=m.get("epochs", np.nan),
                         variant=m.get("variant", "")))
    if bad:
        raise SystemExit(f"[p04] accuracy recomputed from probs disagrees with meta.json: {bad[:3]}")
    pfm = pd.DataFrame(rows, columns=COLS).sort_values(["shorthand", "repeat_seed", "fold"])
    dup = pfm.duplicated(["shorthand", "repeat_seed", "fold"])
    assert not dup.any(), "duplicate (config, seed, fold) rows"
    paper = pfm[pfm.shorthand.isin(cfg.PAPER_CONFIGS)]
    extra = sorted(set(pfm.shorthand) - set(cfg.PAPER_CONFIGS))
    if extra:
        print(f"[p04] ignoring prediction folders outside the 26 paper configs: {', '.join(extra)}")
    paper.to_csv(cfg.OUT / "per_fold_metrics.csv", index=False)

    def board(df):
        a = df.groupby("shorthand").agg(mean_acc=("acc", "mean"), std_acc=("acc", "std"),
                                        n_trials=("acc", "count"), min_acc=("acc", "min"),
                                        max_acc=("acc", "max"), median_acc=("acc", "median"),
                                        mean_f1_macro=("f1_macro", "mean"),
                                        mean_wall_sec=("wall_sec", "mean")).reset_index()
        a = a.sort_values("mean_acc", ascending=False).reset_index(drop=True)
        a["rank"] = np.arange(1, len(a) + 1)
        a["complete"] = a.n_trials == cfg.NTRIALS
        a["family"] = a.shorthand.map(family_of)
        return a

    lb = board(paper)
    # configs not started yet still get a row, so a reader sees what is missing
    missing = [c for c in cfg.PAPER_CONFIGS if c not in set(lb.shorthand)]
    lb.to_csv(cfg.OUT / "leaderboard.csv", index=False)

    print(f"[p04] {len(paper)} fold rows over {paper.shorthand.nunique()} configs; "
          f"paper configs present {lb.shape[0]}/26, complete {int(lb.complete.sum())}")
    if missing:
        print(f"[p04] not started: {', '.join(missing)}")
    show = lb[["rank", "shorthand", "n_trials", "mean_acc", "std_acc", "min_acc", "max_acc"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"[p04] deployed (rank 1 among complete, bag-of-tokens): {cfg.deployed()}")


if __name__ == "__main__":
    main()
