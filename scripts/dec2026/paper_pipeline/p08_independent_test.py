#!/usr/bin/env python3
"""Independent-test analyses: the deployed model (fit on all 1,069 training loci, temperature
from p05) scored once on the 3,203 test CGCs, plus a test column for every benchmark config.

Writes under artifacts/dec2026/:
  generated/numbers_test.tex                 \\Test... macros (separate from numbers.tex)
  generated/table_test_persubstrate.tex      precision / recall / F1 per test substrate
  generated/table_test_topk.tex              top-K accuracy per substrate
  generated/table_leaderboard_test.tex       5x5 CV and independent-test accuracy, all configs
  tables/test_per_substrate.csv, test_confusion.csv, test_topk.csv, test_oov.csv,
         test_evidence.csv, test_predictions.csv, s7_shift_analysis.txt (copied, not recomputed)
  leaderboard_test.csv
  Fig/figT1_test_confusion.png, figT2_test_reliability.png, figT3_test_oov.png, figT4_test_confidence.png

Nothing here is used to choose a model: the deployed config and T were fixed on training data.
Fucoidan is a training class with no test loci, so it appears as a predicted column only;
test macro-F1 and balanced accuracy average over the 12 substrates present in the test set.
"""
from __future__ import annotations
import pickle, re, shutil, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support, f1_score,
                             balanced_accuracy_score)
import joblib
import cfg
from src.calibration.temperature import apply_temperature, _ece

INK, MUTED, RULE = "#111820", "#3f4c59", "#c9d2da"
TEAL, AMBER, ROSE, SLATE = "#1f6f7f", "#b8791f", "#a8434b", "#63707d"
plt.rcParams.update({"figure.dpi": 220, "savefig.dpi": 220, "savefig.bbox": "tight",
                     "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": RULE, "legend.frameon": False})
M: dict[str, str] = {}
def macro(k, v): M[k] = str(v)
def titled(ax, t, s=None):
    ax.set_title(t, loc="left", fontsize=13, fontweight="bold", color=INK, pad=20 if s else 10)
    if s: ax.annotate(s, xy=(0, 1.015), xycoords="axes fraction", fontsize=10, color=MUTED, va="bottom")


def test_metrics(yt, pred):
    labs = sorted(set(yt))
    return dict(test_acc=float((pred == yt).mean()),
                test_bal_acc=float(np.mean([(pred[yt == c] == c).mean() for c in labs])),
                test_macro_f1=float(f1_score(yt, pred, labels=labs, average="macro", zero_division=0)))


def leaderboard_test(yt):
    lb = pd.read_csv(cfg.OUT / "leaderboard.csv")
    rows = []
    for f in sorted(cfg.ITEST.glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        cl = np.array([str(c) for c in z["classes"]])
        assert len(z["probs"]) == len(yt), f
        rows.append(dict(shorthand=f.stem, **test_metrics(yt, cl[z["probs"].argmax(1)])))
    t = pd.DataFrame(rows, columns=["shorthand", "test_acc", "test_bal_acc", "test_macro_f1"])
    out = lb.merge(t, on="shorthand", how="outer")
    out["paper_config"] = out.shorthand.isin(cfg.PAPER_CONFIGS)
    out = out.sort_values("mean_acc", ascending=False)
    out.to_csv(cfg.OUT / "leaderboard_test.csv", index=False)
    body = ""
    for _, q in out[out.paper_config].iterrows():
        nm = q.shorthand.replace("_", r"\_")
        cvs = f"${q.mean_acc:.4f}\\pm{q.std_acc:.4f}$" if pd.notna(q.mean_acc) else "--"
        if pd.notna(q.n_trials) and q.n_trials < cfg.NTRIALS: cvs += f" ({int(q.n_trials)}/25)"
        ts = (f"{q.test_acc:.4f} & {q.test_macro_f1:.4f}" if pd.notna(q.test_acc) else "-- & --")
        body += f"{nm} & {cvs} & {ts} \\\\\n"
    (cfg.GEN / "table_leaderboard_test.tex").write_text(
        "\\begin{tabular}{lrrr}\n\\toprule\nConfiguration & 5$\\times$5 CV accuracy & Test accuracy & "
        "Test macro-F1 \\\\\n\\midrule\n" + body + "\\bottomrule\n\\end{tabular}\n")
    return out


def main():
    warnings.filterwarnings("ignore")
    X, y = cfg.load_train(); Xt, yt = cfg.load_test()
    b = joblib.load(cfg.OUT / "final_model.pkl")
    pipe, T, D = b["pipeline"], float(b["T"]), b["config"]
    assert D == cfg.deployed(), f"final_model.pkl is {D}, leaderboard says {cfg.deployed()}; rerun p05"
    TOK = cfg.tokenizer(D)
    cls = [str(c) for c in pipe.named_steps["vr"].classes_]; K = len(cls); C = np.array(cls)
    tsubs = sorted(set(yt))
    assert set(tsubs) <= set(cls)
    cfg.set_n_jobs(pipe, cfg.N_JOBS)
    V = cfg.votes(pipe, Xt)
    P = pipe.predict_proba(Xt)
    cfg.set_n_jobs(pipe, 1)
    art = cfg.ITEST / f"{D}.npz"
    if art.exists():
        z = np.load(art, allow_pickle=True)
        d = np.abs(z["probs"] - P).max()
        print(f"[p08] bundle vs artifacts/independent_test/{D}.npz: max |diff| = {d:.2e}")
        assert d < 1e-5, "deployment bundle does not reproduce the independent-test artifact"
    else:
        print(f"[p08] note: {art} not written yet; using the bundle's own predictions")
    pred = C[P.argmax(1)]; correct = pred == yt
    Pc = apply_temperature(P, T)
    yi = np.array([cls.index(v) for v in yt])
    tm = test_metrics(yt, pred)
    macro("TestN", cfg.texnum(len(yt))); macro("TestNClasses", len(tsubs)); macro("TestConfig", D.replace("_", r"\_"))
    macro("TestAcc", f"{tm['test_acc']:.4f}"); macro("TestAccPct", f"{100*tm['test_acc']:.1f}")
    macro("TestBalAcc", f"{tm['test_bal_acc']:.4f}"); macro("TestMacroF", f"{tm['test_macro_f1']:.4f}")
    macro("TestPredFucoidan", int((pred == "fucoidan").sum()))

    # ---- per substrate + confusion ------------------------------------------------
    p, r, f1, sup = precision_recall_fscore_support(yt, pred, labels=tsubs, zero_division=0)
    per = pd.DataFrame({"substrate": tsubs, "loci": sup, "precision": p, "recall": r, "f1": f1}
                       ).sort_values("f1", ascending=False)
    per.to_csv(cfg.TAB / "test_per_substrate.csv", index=False)
    (cfg.GEN / "table_test_persubstrate.tex").write_text(
        "\\begin{tabular}{lrrrr}\n\\toprule\nSubstrate & Loci & Precision & Recall & F1 \\\\\n\\midrule\n" +
        "".join(f"{q.substrate} & {int(q.loci)} & {q.precision:.2f} & {q.recall:.2f} & {q.f1:.2f} \\\\\n"
                for _, q in per.iterrows()) + "\\bottomrule\n\\end{tabular}\n")
    w, w2, bst = per.iloc[-1], per.iloc[-2], per.iloc[0]
    macro("TestWorstSub", w.substrate); macro("TestWorstF", f"{w.f1:.2f}")
    macro("TestWorstRec", f"{w.recall:.2f}"); macro("TestWorstPrec", f"{w.precision:.2f}")
    macro("TestSecondWorstSub", w2.substrate); macro("TestSecondWorstF", f"{w2.f1:.2f}")
    macro("TestBestSub", bst.substrate); macro("TestBestF", f"{bst.f1:.2f}")
    cm = confusion_matrix(yt, pred, labels=cls)[[cls.index(s) for s in tsubs]]
    pd.DataFrame(cm, index=tsubs, columns=cls).to_csv(cfg.TAB / "test_confusion.csv")
    wi = tsubs.index(w.substrate)
    macro("TestWorstConfusedWith", max((cm[wi][j], cls[j]) for j in range(K) if cls[j] != w.substrate)[1])
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(len(tsubs)):
        for j in range(K):
            if cmn[i, j] >= 0.005:
                ax.text(j, i, f"{cmn[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=8.5,
                        color="white" if cmn[i, j] > .55 else INK, fontweight="bold" if tsubs[i] == cls[j] else "normal")
    ax.set_xticks(range(K)); ax.set_xticklabels(cls, rotation=45, ha="right", fontsize=9.5)
    ax.set_yticks(range(len(tsubs))); ax.set_yticklabels([f"{s} ({n})" for s, n in zip(tsubs, cm.sum(1))], fontsize=9.5)
    ax.set_xlabel("Predicted substrate"); ax.set_ylabel("True substrate (test loci)")
    for sp in ax.spines.values(): sp.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.036, pad=0.03).outline.set_visible(False)
    titled(ax, "Independent test: where the predictions go",
           f"{len(yt):,} CGCs; rows sum to 1; accuracy {tm['test_acc']:.3f}")
    plt.savefig(cfg.FIG / "figT1_test_confusion.png"); plt.close()

    # ---- calibration on test ----------------------------------------------------
    e_raw, e_cal = _ece(P, yi), _ece(Pc, yi)
    macro("TestEceRaw", f"{e_raw:.3f}"); macro("TestEceTemp", f"{e_cal:.3f}"); macro("TestDeployT", f"{T:.4f}")
    gap = sum((correct[m].mean() - P.max(1)[m].mean()) * m.sum()
              for lo in np.arange(0, 1, .1) for m in [(P.max(1) >= lo) & (P.max(1) < lo + .1)] if m.sum() >= 5)
    macro("TestConfDirRaw", "under" if gap > 0 else "over")
    gapc = sum((correct[m].mean() - Pc.max(1)[m].mean()) * m.sum()
               for lo in np.arange(0, 1, .1) for m in [(Pc.max(1) >= lo) & (Pc.max(1) < lo + .1)] if m.sum() >= 5)
    macro("TestConfDirCal", "under" if gapc > 0 else "over")
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.0))
    for ax, cf, nm, e in ((axs[0], P.max(1), "Uncalibrated", e_raw), (axs[1], Pc.max(1), f"Temperature scaled (T={T:.2f})", e_cal)):
        xs, ys, ns = [], [], []
        for lo, hi in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
            m = (cf >= lo) & (cf < hi if hi < 1 else cf <= hi)
            if m.sum() >= 5: xs.append(cf[m].mean()); ys.append(correct[m].mean()); ns.append(int(m.sum()))
        ax.plot([0, 1], [0, 1], ls=(0, (4, 3)), color=SLATE, lw=1.2, label="perfect calibration")
        ax.plot(xs, ys, "-o", color=TEAL, lw=2.2, ms=6, label="observed")
        for a_, b_, n_ in zip(xs, ys, ns):
            ax.annotate(f"n={n_}", (a_, b_), textcoords="offset points", xytext=(0, -13), fontsize=7.5, color=MUTED, ha="center")
        ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.set_xlabel("Stated confidence"); ax.set_ylabel("Observed accuracy")
        ax.grid(True, color=RULE, lw=.6); ax.set_axisbelow(True); titled(ax, nm, f"ECE {e:.3f}"); ax.legend(loc="upper left")
    plt.tight_layout(); plt.savefig(cfg.FIG / "figT2_test_reliability.png"); plt.close()

    # ---- top-K -----------------------------------------------------------------
    ordr = np.argsort(-Pc, axis=1)
    rank = np.array([int(np.where(ordr[i] == yi[i])[0][0]) + 1 for i in range(len(yt))])
    ks = (1, 2, 3, 5)
    topk = [float((rank <= k).mean()) for k in ks]
    per_k = {s: [float((rank[yt == s] <= k).mean()) for k in ks] for s in tsubs}
    pd.DataFrame([dict(substrate=s, **{f"top{k}": v for k, v in zip(ks, per_k[s])}) for s in tsubs] +
                 [dict(substrate="all", **{f"top{k}": v for k, v in zip(ks, topk)})]).to_csv(cfg.TAB / "test_topk.csv", index=False)
    (cfg.GEN / "table_test_topk.tex").write_text(
        "\\begin{tabular}{lrrrr}\n\\toprule\nSubstrate & K=1 & K=2 & K=3 & K=5 \\\\\n\\midrule\n" +
        "".join(f"{s} & " + " & ".join(f"{v:.3f}" for v in per_k[s]) + " \\\\\n" for s in tsubs) +
        "\\midrule\n\\textbf{all} & " + " & ".join(f"\\textbf{{{v:.3f}}}" for v in topk) +
        " \\\\\n\\bottomrule\n\\end{tabular}\n")
    macro("TestTopOne", f"{topk[0]:.3f}"); macro("TestTopTwo", f"{topk[1]:.3f}")
    macro("TestTopThree", f"{topk[2]:.3f}"); macro("TestTopFive", f"{topk[3]:.3f}")
    macro("TestTopTwoPct", f"{100*topk[1]:.1f}"); macro("TestTopThreePct", f"{100*topk[2]:.1f}")

    # ---- confidence bands --------------------------------------------------------
    bands = [(0, .4), (.4, .6), (.6, .8), (.8, .95), (.95, 1.01)]
    labs = ["below 0.40", "0.40-0.60", "0.60-0.80", "0.80-0.95", "0.95-1.00"]
    acc_b = [float(correct[(Pc.max(1) >= lo) & (Pc.max(1) < hi)].mean()) if ((Pc.max(1) >= lo) & (Pc.max(1) < hi)).any() else 0.0
             for lo, hi in bands]
    n_b = [int(((Pc.max(1) >= lo) & (Pc.max(1) < hi)).sum()) for lo, hi in bands]
    for nm, a_, n_ in zip(("Lowest", "Low", "Mid", "High", "Highest"), acc_b, n_b):
        macro(f"TestBandAcc{nm}", f"{100*a_:.0f}"); macro(f"TestBandN{nm}", n_)
        macro(f"TestBandPct{nm}", f"{100*n_/len(yt):.1f}")
    macro("TestHighConfAcc", f"{100*acc_b[-1]:.1f}")
    fig, ax = plt.subplots(figsize=(8.6, 3.7))
    ax.bar(range(5), acc_b, color=[ROSE] + [TEAL] * 4, width=.62)
    for i, (a_, n_) in enumerate(zip(acc_b, n_b)):
        ax.annotate(f"{a_*100:.0f}%", (i, a_), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=12, fontweight="bold")
        ax.annotate(f"{100*n_/len(yt):.0f}%", (i, .02), ha="center", fontsize=10, color="white")
    ax.set_xticks(range(5)); ax.set_xticklabels(labs, fontsize=10); ax.set_ylim(0, 1.12); ax.set_ylabel("Fraction correct")
    titled(ax, "Independent test: confidence tracks correctness", "test CGCs grouped by the winning calibrated probability")
    plt.tight_layout(); plt.savefig(cfg.FIG / "figT4_test_confidence.png"); plt.close()

    # ---- OOV against the full training vocabulary ---------------------------------
    vocab = set(pipe.named_steps["cv"].vocabulary_)
    toks = [TOK(s) for s in Xt]
    oov = np.array([sum(t not in vocab for t in tk) / max(len(tk), 1) for tk in toks])
    ob = [(0, .001), (.001, .05), (.05, .15), (.15, 1.01)]; olab = ["0%", "0-5%", "5-15%", ">15%"]
    on = [int(((oov >= lo) & (oov < hi)).sum()) for lo, hi in ob]
    oa = [float(correct[(oov >= lo) & (oov < hi)].mean()) if n_ else 0.0 for (lo, hi), n_ in zip(ob, on)]
    pd.DataFrame({"bin": olab, "n": on, "acc": oa}).to_csv(cfg.TAB / "test_oov.csv", index=False)
    macro("TestZeroOovN", on[0]); macro("TestZeroOovAcc", f"{100*oa[0]:.0f}"); macro("TestZeroOovPct", f"{100*on[0]/len(yt):.0f}")
    macro("TestAnyOovPct", f"{100*(oov > 0).mean():.1f}"); macro("TestAnyOovAcc", f"{100*correct[oov > 0].mean():.0f}")
    macro("TestHighOovAcc", f"{100*oa[-1]:.0f}"); macro("TestHighOovPct", f"{100*on[-1]/len(yt):.0f}")
    fig, ax = plt.subplots(figsize=(8.6, 3.5))
    ax.bar(range(4), oa, color=TEAL, width=.6)
    for i, (a_, n_) in enumerate(zip(oa, on)):
        ax.annotate(f"{a_*100:.0f}%", (i, a_), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=12, fontweight="bold")
        ax.annotate(f"{100*n_/len(yt):.0f}%", (i, .02), ha="center", fontsize=10, color="white")
    ax.set_xticks(range(4)); ax.set_xticklabels(olab); ax.set_ylim(0, 1.12); ax.set_ylabel("Fraction correct")
    ax.set_xlabel("Share of the CGC's tokens never seen in the 1,069 training loci")
    titled(ax, "Independent test: accuracy against unfamiliar vocabulary", f"tokenizer {TOK.__name__}; white labels are the share of test CGCs")
    plt.tight_layout(); plt.savefig(cfg.FIG / "figT3_test_oov.png"); plt.close()

    # ---- significance + evidence guard ---------------------------------------------
    PV = cfg.vote_pvalues(V)
    win_pv = PV[np.arange(len(yt)), V.argmax(1)]
    sig = win_pv < cfg.ALPHA / K
    n_inf = np.array([sum(1 for t in tk if t != "null" and not t.isdigit() and t in vocab) for tk in toks])
    low_ev = n_inf < cfg.MIN_INFORM; withheld = low_ev | ~sig
    macro("TestSigThresh", f"{cfg.ALPHA/K:.5f}")
    macro("TestSigPct", f"{100*sig.mean():.1f}"); macro("TestSigAcc", f"{100*correct[sig].mean():.1f}")
    macro("TestBelowSigPct", f"{100*(~sig).mean():.1f}")
    macro("TestBelowSigAcc", f"{100*correct[~sig].mean():.0f}" if (~sig).any() else "--")
    macro("TestLowEvidenceN", int(low_ev.sum())); macro("TestLowEvidencePct", f"{100*low_ev.mean():.1f}")
    macro("TestLowEvidenceAcc", f"{100*correct[low_ev].mean():.0f}" if low_ev.any() else "--")
    macro("TestWithheldN", int(withheld.sum())); macro("TestWithheldPct", f"{100*withheld.mean():.1f}")
    macro("TestWithheldAcc", f"{100*correct[withheld].mean():.0f}" if withheld.any() else "--")
    macro("TestReportedN", int((~withheld).sum())); macro("TestReportedPct", f"{100*(~withheld).mean():.1f}")
    macro("TestReportedAcc", f"{correct[~withheld].mean():.4f}")
    macro("TestRankAgree", f"{100*np.mean(V.argmax(1) == Pc.argmax(1)):.1f}")
    ev = []
    for v, lab in [(0, "0"), (1, "1"), (2, "2"), (3, "3"), (4, "4"), (5, "5"), (6, ">=6")]:
        m = (n_inf == v) if v < 6 else (n_inf >= 6)
        ev.append(dict(informative_tokens=lab, n=int(m.sum()), acc=float(correct[m].mean()) if m.any() else np.nan,
                       mean_conf=float(Pc.max(1)[m].mean()) if m.any() else np.nan,
                       sig_rate=float(sig[m].mean()) if m.any() else np.nan))
    pd.DataFrame(ev).to_csv(cfg.TAB / "test_evidence.csv", index=False)
    srt = np.sort(PV, axis=1)
    macro("TestPvBandLowAcc", f"{100*correct[srt[:, 0] < 1e-30].mean():.1f}")
    macro("TestPvBandHighAcc", f"{100*correct[srt[:, 0] >= 0.05].mean():.1f}" if (srt[:, 0] >= .05).any() else "--")

    pd.DataFrame({"cgc_name": pd.read_csv(cfg.TEST_TSV, sep="\t")["cgc_name"], "true": yt, "pred": pred,
                  "prob": Pc.max(1), "true_rank": rank, "winner_pvalue": win_pv, "significant": sig,
                  "n_informative": n_inf, "oov_share": oov, "withheld": withheld}
                 ).to_csv(cfg.TAB / "test_predictions.csv", index=False)

    # ---- every config on the test set -------------------------------------------------
    lt = leaderboard_test(yt)
    have = lt[lt.paper_config & lt.test_acc.notna()]
    macro("TestNConfigsScored", len(have))
    if len(have):
        bt = have.sort_values("test_acc", ascending=False).iloc[0]
        macro("TestBestConfig", bt.shorthand.replace("_", r"\_")); macro("TestBestConfigAcc", f"{bt.test_acc:.4f}")

    # ---- shift: quoted from results/s7_shift_analysis.txt, not recomputed ---------------
    # s7 tokenises with tok_cpu, the deployed model's tokenizer, so its vocabulary, Jensen-Shannon,
    # nearest-neighbour, adversarial and identical-gene-set numbers are on the deployed basis.
    if cfg.SHIFT_TXT.exists():
        shutil.copy(cfg.SHIFT_TXT, cfg.TAB / "s7_shift_analysis.txt")
        s = cfg.SHIFT_TXT.read_text()
        for name, pat in [("ShiftAdvAuc", r"ROC-AUC train-vs-test: ([\d.]+)"),
                          ("ShiftJsd", r"Jensen-Shannon divergence[^:]*: ([\d.]+)"),
                          ("ShiftNnAgree", r"nearest training locus has the SAME label: ([\d.]+)"),
                          ("ShiftIdentN", r"exact gene set occurs in train: (\d+)"),
                          ("ShiftIdentAgree", r"exact gene set occurs in train: \d+; same label: ([\d.]+)")]:
            m = re.search(pat, s)
            if m: macro(name, m.group(1))

    cfg.write_macros(cfg.GEN / "numbers_test.tex", M, "p08_independent_test.py")
    print(f"[p08] {D}: test acc {tm['test_acc']:.4f}  macro-F1 {tm['test_macro_f1']:.4f}  bal-acc {tm['test_bal_acc']:.4f}")
    print(f"[p08] ECE raw {e_raw:.3f} -> temperature {e_cal:.3f} (T={T:.4f}); top-2 {topk[1]:.3f} top-3 {topk[2]:.3f}")
    print(f"[p08] significant {100*sig.mean():.1f}% (acc {100*correct[sig].mean():.1f}%); evidence-guard withholds "
          f"{100*low_ev.mean():.1f}%; reported {100*(~withheld).mean():.1f}% at acc {correct[~withheld].mean():.4f}")
    print(f"[p08] OOV-zero {on[0]} CGCs ({100*on[0]/len(yt):.0f}%) acc {100*oa[0]:.0f}%; any-OOV {100*(oov>0).mean():.1f}% acc {100*correct[oov>0].mean():.0f}%")
    print(f"[p08] wrote {len(M)} macros, test column for {len(have)} paper configs")


if __name__ == "__main__":
    main()
