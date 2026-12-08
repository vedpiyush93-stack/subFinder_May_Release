"""The trust rule for subFinder predictions on new loci, read straight off the labelled data.

    python3 scripts/dec2026/application/trust_rule.py      # prints the evidence, writes trust_rule.json

The rule (every trusted prediction is significant)
  1. Fewer than 2 known genes                     -> no call  (known gene: an annotation the model saw in training)
  2. Not (p < 0.05 and probability >= 0.7)        -> low
  3. p < 1e-5 and probability >= 0.9              -> high
     otherwise                                    -> medium

p is the server's adjusted p-value of the predicted substrate (500 trees voting yes/no against coin flips, x13).
Every prediction also falls in one of 8 buckets. The accuracy of each bucket is measured on the 5x5
cross-validation held-out predictions (each fold's own vocabulary and temperature) and on the independent test set
(the deployed model). The cuts are chosen on cross-validation: every high bucket is right >= 95% of the time there
and every medium bucket >= 80%. Test is reported, not used to choose.

On the site, a prediction "passes the cutoff" when it is high or medium; the "stricter" row is high alone.

Inputs: trust_features_{cv,test}.csv.gz (trust_features_cv.py). Output: trust_rule.json, read by build_hgm_browser.py.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[3]
APP = ROOT / "artifacts/dec2026/application"
ALPHA, STRONG_P, MIN_GENES, CUT, HIGH_PROB = 0.05, 1e-5, 2, 0.7, 0.9
TIERS = ["high", "medium", "low", "no call"]
# id = display order: (tier, label)
BUCKETS = [
    (0, "p < 10⁻⁵, probability ≥ 0.9"),
    (1, "p < 10⁻⁵, probability 0.7–0.9"),
    (1, "p 10⁻⁵–0.05, probability ≥ 0.9"),
    (1, "p 10⁻⁵–0.05, probability 0.7–0.9"),
    (2, "p ≥ 0.05, probability ≥ 0.7"),
    (2, "probability 0.5–0.7"),
    (2, "probability below 0.5"),
    (3, f"fewer than {MIN_GENES} known genes"),
]
TIER_OF = np.array([b[0] for b in BUCKETS])


def is_gene(t):
    return t not in ("null", "") and not t.isdigit()


def known_genes(seq, vocab, tok):
    """Genes (comma-separated entries) with at least one annotation in the training vocabulary."""
    return sum(any(is_gene(t) and t in vocab for t in tok(g)) for g in seq.split(","))


def annotation_set(seq, tok):
    """The distinct annotation labels of a locus (CAZy families, TC numbers, other domains; no null, no subfamily index)."""
    return {t for t in tok(seq) if is_gene(t)}


def nearest_similarity(seqs, ref_seqs, tok, chunk=4000):
    """Similarity of each locus to its closest reference locus, and that locus's index.

    Similarity = Jaccard overlap of annotation labels: shared labels / labels in either. Labels the model never saw count,
    so a locus full of unfamiliar annotations is far from every training PUL. 1 = the same labels, 0 = none shared.
    """
    from scipy import sparse
    A = [annotation_set(s, tok) for s in ref_seqs]; Q = [annotation_set(s, tok) for s in seqs]
    voc = {t: i for i, t in enumerate(sorted(set().union(*A, *Q)))}
    def mat(S):
        r = [i for i, s in enumerate(S) for _ in s]; c = [voc[t] for s in S for t in s]
        return sparse.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(S), len(voc)))
    R = mat(A); nr = np.asarray(R.sum(1)).ravel(); best, arg = [], []
    for a in range(0, len(Q), chunk):
        B = mat(Q[a:a + chunk]); n = np.asarray(B.sum(1)).ravel(); inter = (B @ R.T).toarray()
        jac = inter / np.maximum(n[:, None] + nr[None, :] - inter, 1)
        best.append(jac.max(1)); arg.append(jac.argmax(1))
    return np.concatenate(best), np.concatenate(arg)


def bucket(prob, padj, kg):
    prob, padj, kg = np.asarray(prob, float), np.asarray(padj, float), np.asarray(kg)
    strong = padj < STRONG_P
    return np.select(
        [kg < MIN_GENES, prob < 0.5, prob < CUT, padj >= ALPHA,
         strong & (prob >= HIGH_PROB), strong, prob >= HIGH_PROB],
        [7, 6, 5, 4, 0, 1, 2], 3)


def labelled():
    """CV held-out and test predictions with known genes, beats chance, bucket and tier."""
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts/dec2026/paper_pipeline")]
    import cfg
    from src.preprocessing.tokenizers import tok_cpu as tok
    Xtr, _ = cfg.load_train(); Xte, _ = cfg.load_test(); Xtr = np.asarray(Xtr)
    cv = pd.read_csv(APP / "trust_features_cv.csv.gz"); te = pd.read_csv(APP / "trust_features_test.csv.gz")
    vocab_of = lambda seqs: {t for s in seqs for t in tok(s)}       # the vectorizer keeps every token (min_df=1)
    kg = np.zeros(len(cv), int)
    for _, d in cv.groupby(["seed", "fold"]):
        V = vocab_of(np.delete(Xtr, d.idx.to_numpy()))
        assert all(sum(is_gene(t) and t in V for t in tok(Xtr[i])) == k for i, k in zip(d.idx, d.known)), \
            "fold vocabulary does not reproduce trust_features_cv.py's known-label counts"
        kg[d.index] = [known_genes(Xtr[i], V, tok) for i in d.idx]
    cv["known_genes"] = kg
    sim = np.zeros(len(cv))                                     # against the rest of training in the fold
    for _, d in cv.groupby(["seed", "fold"]):
        sim[d.index] = nearest_similarity(Xtr[d.idx.to_numpy()], np.delete(Xtr, d.idx.to_numpy()), tok)[0]
    cv["sim"] = sim
    V = vocab_of(Xtr); te["known_genes"] = [known_genes(s, V, tok) for s in Xte]
    te["sim"] = nearest_similarity(list(Xte), list(Xtr), tok)[0]
    for d in (cv, te):
        d["sig"] = d.padj < ALPHA
        d["bucket"] = bucket(d.prob, d.padj, d.known_genes)
        d["tier"] = TIER_OF[d.bucket]
    return cv, te


def stats(d):
    return {"acc": float(d.ok.mean()) if len(d) else None, "n": int(len(d))}


def main():
    cv, te = labelled()
    n_rep = cv.seed.nunique()
    print(f"CV: {len(cv):,} held-out predictions ({n_rep} repeats x {len(cv) // n_rep:,} training PULs). Test: {len(te):,} CGCs.\n")

    print("Significant predictions (p < 0.05, 2+ known genes) by probability band x p band (CV | test):")
    just = {}
    for plo, phi in ((0.9, 1.01), (0.8, 0.9), (0.7, 0.8), (0.6, 0.7)):
        for lo, hi, nm in ((0, STRONG_P, "p < 1e-5"), (STRONG_P, ALPHA, "p 1e-5-0.05")):
            f = lambda d: (d.known_genes >= MIN_GENES) & (d.padj >= lo) & (d.padj < hi) & (d.prob >= plo) & (d.prob < phi)
            c, t = cv[f(cv)], te[f(te)]
            print(f"   prob {plo:.1f}-{min(phi, 1):.1f} {nm:12s} {c.ok.mean():5.1%} (n={len(c):4d}) | {t.ok.mean():5.1%} (n={len(t):4d})")
    f = lambda d: (d.known_genes >= MIN_GENES) & (d.padj < ALPHA) & (d.prob >= 0.6) & (d.prob < CUT)
    just["below_prob_cut"] = {"cv": stats(cv[f(cv)]), "test": stats(te[f(te)])}
    print("   -> high: buckets >= 95% in CV; medium: >= 80%. Just below the probability cut (p < 0.05, 0.6-0.7):",
          f"{cv[f(cv)].ok.mean():.1%} in CV")

    print("\nBuckets (CV | test):")
    out_b = []
    for b, (tier, label) in enumerate(BUCKETS):
        c, t = stats(cv[cv.bucket == b]), stats(te[te.bucket == b])
        out_b.append({"id": b, "tier": tier, "label": label, "cv": c, "test": t})
        f = lambda s: f"{s['acc']:5.1%} (n={s['n']:4d})" if s["n"] else "  -  "
        print(f"   {b} {TIERS[tier]:8s} {label:44s} {f(c)} | {f(t)}")

    print("\nTrust levels (CV | test):")
    out_t = {}
    for name, sel in [(n, [k]) for k, n in enumerate(TIERS)] + [("trusted", [0, 1])]:
        c, t = cv[cv.tier.isin(sel)], te[te.tier.isin(sel)]
        reps = [g.ok.mean() for _, g in c.groupby("seed")]
        out_t[name] = {"cv": {**stats(c), "share": len(c) / len(cv), "sd": float(np.std(reps, ddof=1))},
                       "test": {**stats(t), "share": len(t) / len(te)}}
        print(f"   {name:8s} {c.ok.mean():5.1%} ± {np.std(reps, ddof=1):.1%} right on {len(c) / len(cv):5.1%} | "
              f"{t.ok.mean():5.1%} right on {len(t) / len(te):5.1%}")

    res = {"alpha": ALPHA, "strong_p": STRONG_P, "min_genes": MIN_GENES, "cut": CUT, "high_prob": HIGH_PROB, "justify": just, "tiers": TIERS, "buckets": out_b, "tier_stats": out_t,
           "n_cv_predictions": int(len(cv)), "n_cv_repeats": int(n_rep), "n_cv_loci": int(len(cv) // n_rep),
           "n_test": int(len(te)), "cv_accuracy": float(cv.ok.mean()), "test_accuracy": float(te.ok.mean()),
           "test_bucket": [int(x) for x in te.bucket]}
    (APP / "trust_rule.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"\nwrote {(APP / 'trust_rule.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
