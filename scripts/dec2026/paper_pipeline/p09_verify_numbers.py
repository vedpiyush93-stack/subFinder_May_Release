#!/usr/bin/env python3
"""Re-derive the headline numbers of the Dec-2026 release from the raw files and check them.

This deliberately does not reuse the code that wrote the numbers (p04-p08b). It starts from:
  data/Data_6_Dec/*.tsv                                   the labelled train / test loci
  artifacts/dec2026/predictions/<cfg>/r<s>_f<f>/probs_test.npz   625 held-out fold predictions
  artifacts/dec2026/independent_test/<cfg>.npz           25 independent-test prediction sets
  artifacts/dec2026/final_model.pkl                      the refit model (pipeline + T), written by
                                                         p05; if absent, the shipped copy of the same
                                                         model, artifacts/final_model_v3.pkl
  artifacts/dec2026/calibration_T_per_fold.csv           the 25 per-fold temperatures
and checks each value against
  1. the macros the pipeline wrote   artifacts/dec2026/generated/numbers*.tex
  2. the repository README           README.md (values quoted there)
  3. the compiled manuscript         paper/main.pdf + supplement.pdf, if present (local only)
Exits non-zero on any mismatch.

    python3 scripts/dec2026/paper_pipeline/p09_verify_numbers.py          # ~10 s
    python3 scripts/dec2026/paper_pipeline/p09_verify_numbers.py --full   # also refits T (~2 min)
"""
from __future__ import annotations
import argparse, re, sys
from pathlib import Path
import numpy as np, pandas as pd
import joblib
from scipy.stats import binom
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.preprocessing.tokenizers import tok_cpu
from src.calibration.temperature import apply_temperature, _ece, fit_temperature_inner_cv

A = ROOT / "artifacts" / "dec2026"
ap = argparse.ArgumentParser()
ap.add_argument("--full", action="store_true", help="also refit the deployment T from scratch")
ap.add_argument("--pdf", nargs="*", type=Path, default=[ROOT / "paper/main.pdf", ROOT / "paper/supplement.pdf"],
                help="compiled manuscript PDFs to search for the values (default: paper/*.pdf, local only)")
args = ap.parse_args()

tr = pd.read_csv(ROOT / "data/Data_6_Dec/training_1069PULiPUL.tsv", sep="\t")
te = pd.read_csv(ROOT / "data/Data_6_Dec/independent_test_3203CGCs_singleSubstrate.tsv", sep="\t")
X, y = tr.seq.fillna("").astype(str).values, tr.substrate.astype(str).values
Xt, yt = te.seq.fillna("").astype(str).values, te.substrate.astype(str).values
CLS = sorted(set(y)); K = len(CLS)
SEEDS = [42, 43, 44, 45, 46]
V: dict[str, str] = {}                      # macro name -> value as printed

# ---------------------------------------------------------------- the 25-config benchmark
accs = {}
for d in sorted((A / "predictions").iterdir()):
    a = []
    for s in SEEDS:
        seen = []
        for f, (_, idx) in enumerate(StratifiedKFold(5, shuffle=True, random_state=s).split(X, y)):
            z = np.load(d / f"r{s}_f{f}/probs_test.npz", allow_pickle=True)
            assert np.array_equal(z["idx"], idx), f"{d.name} r{s}_f{f}: fold indices differ from the RSKF split"
            a.append(np.mean(np.array(z["classes"], dtype=str)[z["probs"].argmax(1)] == y[idx])); seen.append(idx)
        assert np.array_equal(np.sort(np.concatenate(seen)), np.arange(len(X))), f"{d.name} seed {s}: folds do not partition"
    accs[d.name] = np.array(a)
lb = pd.DataFrame({c: [a.mean(), a.std(ddof=1), len(a)] for c, a in accs.items()}, index=["mean", "sd", "n"]).T
lb = lb.sort_values("mean", ascending=False)
deep = [c for c in lb.index if c.split("__")[1] in ("LSTM", "LSTMattn", "JustAttn", "Trans")]
DEP = lb.index[0]
V.update(NConfigs=str(len(lb)), NRuns=str(int(lb.n.sum())), NPuls=f"{len(X):,}".replace(",", "{,}"),
         NClasses=str(K), NReps=str(len(SEEDS)),
         DepAcc=f"{lb['mean'][DEP]:.4f}", DepStd=f"{lb['sd'][DEP]:.4f}",
         HeldOutAcc=f"{lb['mean'][DEP]:.4f}", HeldOutSd=f"{lb['sd'][DEP]:.4f}",
         BrfAcc=f"{lb['mean']['cv__BRF100']:.4f}", BrfStd=f"{lb['sd']['cv__BRF100']:.4f}",
         DlAcc=f"{lb['mean'][deep[0]]:.4f}", DlStd=f"{lb['sd'][deep[0]]:.4f}", DlWorst=f"{lb['mean'][deep[-1]]:.4f}",
         GapBrf=f"{100 * (lb['mean'][DEP] - lb['mean']['cv__BRF100']):.2f}",
         GapDl=f"{100 * (lb['mean'][DEP] - lb['mean'][deep[0]]):.2f}")
assert all(n == 25 for n in lb.n), "every config must have 25 folds"
leaderboard_csv = pd.read_csv(A / "leaderboard.csv").set_index("shorthand")
for c in lb.index:
    assert abs(leaderboard_csv.loc[c, "mean_acc"] - lb["mean"][c]) < 1e-12, f"leaderboard.csv disagrees for {c}"

# ---------------------------------------------------------------- deployed model, held-out CV
# p05 writes final_model.pkl (gitignored); a fresh clone has only the shipped copy of the same model
BUNDLE = A / "final_model.pkl" if (A / "final_model.pkl").exists() else ROOT / "artifacts/final_model_v3.pkl"
print(f"[p09] model: {BUNDLE.relative_to(ROOT)}")
b = joblib.load(BUNDLE)
assert b["config"] == DEP, f"bundle is {b['config']}, CV rank 1 is {DEP}"
pipe, T = b["pipeline"], float(b["T"])
Tf = pd.read_csv(A / "calibration_T_per_fold.csv").set_index(["seed", "fold"])["T"]
P, Pc, Y, ece_raw, ece_cal = [], [], [], [], []
for s in SEEDS:
    ps, pcs, ys = [], [], []
    for f, (_, idx) in enumerate(StratifiedKFold(5, shuffle=True, random_state=s).split(X, y)):
        p = np.load(A / f"predictions/{DEP}/r{s}_f{f}/probs_test.npz", allow_pickle=True)["probs"].astype(np.float64)
        ps.append(p); pcs.append(apply_temperature(p, float(Tf[(s, f)]))); ys.append(y[idx])
    p, pc, yy = np.concatenate(ps), np.concatenate(pcs), np.concatenate(ys)
    yi = np.searchsorted(CLS, yy)
    ece_raw.append(_ece(p, yi)); ece_cal.append(_ece(pc, yi))
    P.append(p); Pc.append(pc); Y.append(yy)
P, Pc, Y = np.concatenate(P), np.concatenate(Pc), np.concatenate(Y)
# rank of the true class in the calibrated ordering; ties fall in numpy argsort order, as in p07/p08
def true_rank(p, yi): return np.argmax(np.argsort(-p, axis=1) == yi[:, None], axis=1)
rank = true_rank(Pc, np.searchsorted(CLS, Y))
hc = Pc.max(1) >= 0.95
V.update(TopOne=f"{np.mean(rank < 1):.3f}", TopTwo=f"{np.mean(rank < 2):.3f}", TopThree=f"{np.mean(rank < 3):.3f}",
         EceRaw=f"{np.mean(ece_raw):.3f}", EceTemp=f"{np.mean(ece_cal):.3f}",
         HighConfAcc=f"{100 * np.mean(np.array(CLS)[Pc[hc].argmax(1)] == Y[hc]):.1f}",
         DeployT=f"{T:.4f}", NTrees=str(pipe.named_steps["vr"].estimators_[0].n_estimators),
         VoteThresh=str(int(binom.isf(0.05 / K, 500, 0.5)) + 1), SigThresh=f"{0.05 / K:.5f}",
         Vocab=str(len({t for s in X for t in tok_cpu(s)})),
         TokPerPul=f"{np.mean([len(tok_cpu(s)) for s in X]):.1f}")
# per-fold vote fractions (p06 refits each fold model). They must normalise to exactly the
# committed held-out probabilities, which ties them to the predictions checked above.
vz = np.load(A / "oof_vote_fractions.npz", allow_pickle=True)
Vv = vz["V"]
assert str(vz["config"]) == DEP and [str(c) for c in vz["classes"]] == CLS
assert np.abs(Vv / Vv.sum(1, keepdims=True) - P).max() < 1e-6, "vote fractions do not reproduce the saved probabilities"  # saved as float32
NT = pipe.named_steps["vr"].estimators_[0].n_estimators   # trees per substrate
pv_cv = binom.sf(np.rint(Vv * NT).astype(int) - 1, NT, 0.5)[np.arange(len(Y)), Vv.argmax(1)]
sig_cv = pv_cv < 0.05 / K
cor_cv = np.array(CLS)[P.argmax(1)] == Y
ninf_cv, oov_cv = [], []
for s in SEEDS:
    for tr_, te_ in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        fv = {t for i in tr_ for t in tok_cpu(X[i])}       # min_df=1: the fold's vocabulary
        ninf_cv.append([sum(t != "null" and not t.isdigit() and t in fv for t in tok_cpu(X[i])) for i in te_])
        oov_cv.append([sum(t not in fv for t in tok_cpu(X[i])) / max(len(tok_cpu(X[i])), 1) for i in te_])
ninf_cv, oov_cv = np.concatenate(ninf_cv), np.concatenate(oov_cv)
low_cv = ninf_cv < 2; zo_cv = oov_cv < 0.001
V.update(NPredictions=f"{len(Y):,}".replace(",", "{,}"),
         HighConfN=str(int(hc.sum())), HighConfPct=f"{100 * hc.mean():.1f}",
         SigRateHeldOut=f"{100 * sig_cv.mean():.1f}", AboveSigAcc=f"{100 * cor_cv[sig_cv].mean():.1f}",
         BelowSigPct=f"{100 * (~sig_cv).mean():.1f}", BelowSigAcc=f"{100 * cor_cv[~sig_cv].mean():.0f}",
         LowEvidenceN=str(int(low_cv.sum())), LowEvidencePct=f"{100 * low_cv.mean():.1f}",
         LowEvidenceAcc=f"{100 * cor_cv[low_cv].mean():.0f}",
         WithheldN=str(int((low_cv | ~sig_cv).sum())), WithheldPct=f"{100 * (low_cv | ~sig_cv).mean():.1f}",
         ZeroOovN=str(int(zo_cv.sum())), ZeroOovPct=f"{100 * zo_cv.mean():.0f}",
         ZeroOovAcc=f"{100 * cor_cv[zo_cv].mean():.0f}")

if args.full:
    T2, _ = fit_temperature_inner_cv(lambda: __import__("sklearn.base", fromlist=["clone"]).clone(pipe), X, y,
                                     n_inner_folds=5, random_state=42, objective="ece")
    assert abs(T2 - T) < 1e-6, f"refitted T {T2} != bundle T {T}"
    print(f"[p09] deployment T refitted from scratch: {T2:.6f} (bundle {T:.6f})")

# ---------------------------------------------------------------- independent test
Pt = pipe.predict_proba(Xt)
saved = np.load(A / f"independent_test/{DEP}.npz", allow_pickle=True)["probs"]
assert np.abs(Pt - saved).max() < 1e-6, "the bundle does not reproduce the saved test predictions"
Ptc = apply_temperature(Pt, T); yti = np.searchsorted(CLS, yt)
pred = np.array(CLS)[Pt.argmax(1)]
rt = true_rank(Ptc, yti)
votes = np.column_stack([e.predict_proba(pipe.named_steps["cv"].transform(Xt))[:, 1]
                         for e in pipe.named_steps["vr"].estimators_])
win = votes.argmax(1); pv = binom.sf(np.rint(votes[np.arange(len(yt)), win] * NT).astype(int) - 1, NT, 0.5)
sig = pv < 0.05 / K
cor_t = pred == yt
ninf_t = np.array([sum(t != "null" and not t.isdigit() and t in set(pipe.named_steps["cv"].vocabulary_)
                       for t in tok_cpu(s)) for s in Xt])
low_t = ninf_t < 2; hc_t = Ptc.max(1) >= 0.95
vocab = set(pipe.named_steps["cv"].vocabulary_)
zero_oov = np.array([all(t in vocab for t in tok_cpu(s)) for s in Xt])
present = sorted(set(yt))
V.update(TestAcc=f"{np.mean(pred == yt):.4f}", TestN=f"{len(yt):,}".replace(",", "{,}"),
         TestMacroF=f"{f1_score(yt, pred, labels=present, average='macro', zero_division=0):.4f}",
         TestTopOne=f"{np.mean(rt < 1):.3f}", TestTopTwo=f"{np.mean(rt < 2):.3f}",
         TestTopThree=f"{np.mean(rt < 3):.3f}", TestTopFive=f"{np.mean(rt < 5):.3f}",
         TestEceRaw=f"{_ece(Pt, yti):.3f}", TestEceTemp=f"{_ece(Ptc, yti):.3f}",
         TestSigPct=f"{100 * sig.mean():.1f}", TestSigAcc=f"{100 * np.mean(pred[sig] == yt[sig]):.1f}",
         TestZeroOovPct=f"{100 * zero_oov.mean():.0f}", TestZeroOovAcc=f"{100 * np.mean(pred[zero_oov] == yt[zero_oov]):.0f}",
         TestZeroOovN=str(int(zero_oov.sum())), TestHighConfAcc=f"{100 * cor_t[hc_t].mean():.1f}",
         TestBelowSigPct=f"{100 * (~sig).mean():.1f}", TestBelowSigAcc=f"{100 * cor_t[~sig].mean():.0f}",
         TestLowEvidenceN=str(int(low_t.sum())), TestLowEvidencePct=f"{100 * low_t.mean():.1f}",
         TestLowEvidenceAcc=f"{100 * cor_t[low_t].mean():.0f}",
         TestWithheldN=str(int((low_t | ~sig).sum())), TestWithheldPct=f"{100 * (low_t | ~sig).mean():.1f}",
         TestWithheldAcc=f"{100 * cor_t[low_t | ~sig].mean():.0f}")

# ---------------------------------------------------------------- 1. the generated macros
macros = {}
for f in ("numbers.tex", "numbers_test.tex"):
    p = A / "generated" / f
    if not p.exists(): sys.exit(f"{p} missing: run scripts/dec2026/paper_pipeline/run_all.sh first")
    macros.update(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", p.read_text()))
bad = [(k, v, macros.get(k)) for k, v in V.items() if macros.get(k) != v]
for k, v, m in bad: print(f"  MISMATCH {k}: re-derived {v!r}, macro {m!r}")
print(f"[p09] {len(V) - len(bad)}/{len(V)} values re-derived from the raw files match the generated macros")

# ---------------------------------------------------------------- 2. the README
readme = (ROOT / "README.md").read_text()
plain = lambda k: V[k].replace("{,}", ",")
readme_keys = ["DepAcc", "DepStd", "TestAcc", "HighConfAcc", "NPuls", "NClasses", "VoteThresh", "DeployT",
               "EceRaw", "EceTemp", "GapBrf", "GapDl", "Vocab", "TokPerPul"]
miss_r = [k for k in readme_keys if plain(k) not in readme]
for k in miss_r: print(f"  README does not quote {k} = {plain(k)}")
print(f"[p09] README: {len(readme_keys) - len(miss_r)}/{len(readme_keys)} headline values present")

# ---------------------------------------------------------------- 3. the compiled manuscript (local only)
miss_p = []
pdfs = args.pdf
if all(p.exists() for p in pdfs):
    try:
        import fitz
        text = "".join(pg.get_text() for p in pdfs for pg in fitz.open(p))
        text = re.sub(r"[\s\u00a0]+", "", text.replace("\u2212", "-"))
        # every re-derived value the manuscript sources actually cite
        tex = "".join(t.read_text() for t in (ROOT / "paper").glob("*.tex"))
        pdf_keys = [k for k in V if re.search(r"\\" + k + r"(?![A-Za-z])", tex)]
        miss_p = [k for k in pdf_keys if plain(k) not in text]
        for k in miss_p: print(f"  manuscript PDF does not show {k} = {plain(k)}")
        print(f"[p09] manuscript: {len(pdf_keys) - len(miss_p)}/{len(pdf_keys)} values found in the compiled PDFs")
    except ImportError:
        print("[p09] manuscript check skipped (pip install pymupdf)")
else:
    print("[p09] manuscript check skipped (paper/ is not part of the public repository)")

if bad or miss_r or miss_p:
    sys.exit(1)
print("[p09] all checks passed")
