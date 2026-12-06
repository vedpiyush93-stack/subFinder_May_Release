"""Shared helpers for the Dec-2026 retrain (new training set + independent test).

train: data/Data_6_Dec/training_1069PULiPUL.tsv              (1,069 PULs, 13 classes incl. fucoidan)
test : data/Data_6_Dec/independent_test_3203CGCs_singleSubstrate.tsv (3,203 CGCs, 12 classes, no fucoidan)

Model selection uses cross-validation on train; each configuration is scored once on the test set,
for reporting.
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             classification_report, confusion_matrix)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ART = ROOT / "artifacts" / "dec2026"          # everything this pipeline writes
OUT = ART / "results"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN = ROOT / "data/Data_6_Dec/training_1069PULiPUL.tsv"
TEST = ROOT / "data/Data_6_Dec/independent_test_3203CGCs_singleSubstrate.tsv"


def load():
    tr = pd.read_csv(TRAIN, sep="\t")
    te = pd.read_csv(TEST, sep="\t")
    return (tr["seq"].values, tr["substrate"].values,
            te["seq"].values, te["substrate"].values, tr, te)


def metrics(y_true, y_pred) -> dict:
    labels = sorted(set(y_true))
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)) if set(y_pred) <= set(labels) else
                   float(np.mean([np.mean(np.asarray(y_pred)[np.asarray(y_true) == c] == c) for c in labels])),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
    }


def per_class(y_true, y_pred) -> pd.DataFrame:
    labels = sorted(set(y_true))
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    return pd.DataFrame({c: rep[c] for c in labels}).T[["precision", "recall", "f1-score", "support"]]


# ---- Yuchen's two equivalences -------------------------------------------
def reverse_locus(s: str) -> str:
    """a,b,c,d -> d,c,b,a (genes stay intact, domains inside a gene untouched)."""
    return ",".join(reversed(str(s).split(",")))


def shuffle_domains(s: str, rng: np.random.Generator) -> str:
    """Permute the '|'-separated domains inside every gene independently."""
    out = []
    for g in str(s).split(","):
        parts = g.split("|")
        if len(parts) > 1:
            parts = [parts[i] for i in rng.permutation(len(parts))]
        out.append("|".join(parts))
    return ",".join(out)


def invariance_report(predict_proba, X, classes, n_shuffles: int = 5, seed: int = 0) -> dict:
    """Compare predictions on X against reversed / domain-shuffled / both versions."""
    rng = np.random.default_rng(seed)
    classes = np.asarray(classes)
    P0 = predict_proba(list(X)); p0 = classes[P0.argmax(1)]
    has_multi = np.array(["|" in s for s in X])
    res = {"n": int(len(X)), "n_with_multidomain_gene": int(has_multi.sum())}
    variants = {"reversed": [reverse_locus(s) for s in X]}
    for k in range(n_shuffles):
        variants[f"domain_shuffle_{k}"] = [shuffle_domains(s, rng) for s in X]
        variants[f"reversed+domain_shuffle_{k}"] = [shuffle_domains(reverse_locus(s), rng) for s in X]
    for name, Xv in variants.items():
        P = predict_proba(Xv); p = classes[P.argmax(1)]
        res[name] = {"label_changed": int((p != p0).sum()),
                     "max_abs_prob_diff": float(np.abs(P - P0).max())}
    return res
