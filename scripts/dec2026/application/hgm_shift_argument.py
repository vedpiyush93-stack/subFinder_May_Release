"""Why fewer dbCAN-HGM predictions pass the cutoff than test-set predictions, in four tables.

    python3 scripts/dec2026/application/hgm_shift_argument.py      # prints the tables from the last build

1. Distance from training. The same simple measures for the training PULs held out in cross-validation (against the
   rest of training, with the fold's vocabulary), the independent test set, and the two HGM files (against all training).
2. The cutoff. A prediction passes when its CGC has >= 2 known genes, p < 0.05 and probability >= 0.7. How many pass
   and how often they were right, in CV and on test; how many HGM CGCs pass; a few alternatives. (JSON keys say
   "labelled" for "passes".)
3. Coverage by similarity to the closest training PUL, for each set.
4. Signature genes: how often a passing prediction's top-3 signature genes include a CAZy family that the curated
   literature table (spaces/subfinder/Literature_Data_fam_substrate_mapping.tsv) lists for the predicted substrate.

build_hgm_browser.py calls argument() and writes artifacts/dec2026/application/hgm_argument.json, which the page reads.
"""
import base64, gzip, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/dec2026/paper_pipeline"), str(Path(__file__).parent)]
import trust_rule as tr

APP = ROOT / "artifacts/dec2026/application"
TC = re.compile(r"^\d\.[A-Z]\.\d+")
DEG = re.compile(r"(^|[,|])(GH|PL|CE)\d")
BANDS = [(0, .25, "below 0.25"), (.25, .5, "0.25–0.5"), (.5, .75, "0.5–0.75"), (.75, 1.01, "0.75 or more")]
RULES = [("2+ known genes, p < 0.05, probability ≥ 0.7", dict(), "recommended"),
         ("within it: p < 10⁻⁵, probability ≥ 0.9", dict(p=1e-5, prob=.9), "high"),
         ("2+ known genes, p < 0.05, no probability cut", dict(prob=0), "alternative"),
         ("2+ known genes, probability ≥ 0.7, no p-value", dict(p=1.01), "alternative"),
         ("2+ known genes, p < 0.10, probability ≥ 0.7", dict(p=.10), "alternative")]


def rule(d, p=.05, prob=.7, kg=2):
    return ((d.known_genes >= kg) & (d.padj < p) & (d.prob >= prob)).to_numpy()


def gene_measures(seqs, V, tok):
    rows = []
    for s in seqs:
        a = [[t for t in tok(g) if tr.is_gene(t)] for g in s.split(",")]
        tcs = [t for x in a for t in x if TC.match(t)]
        rows.append((len(a), sum(bool(x) for x in a), sum(any(t in V for t in x) for x in a),
                     len(tcs), sum(t in V for t in tcs), bool(DEG.search(s))))
    return pd.DataFrame(rows, columns=["genes", "annotated", "known", "tc", "tc_known", "deg"])


def hgm_frame(P):
    """One row per HGM CGC from the page payload: the top substrate's probability and p-value, known genes, similarity."""
    K = len(P["classes"]); top = np.array(P["u"]["top"]); r = np.arange(len(top)); u = np.array(P["loci"]["u"])
    prob = np.array(P["u"]["prob"]).reshape(-1, K)[r, top] / 1e4
    padj = np.array(P["padj"])[np.array(P["u"]["votes"]).reshape(-1, K)[r, top]]
    return pd.DataFrame({"u": u, "prob": prob[u], "padj": padj[u], "known_genes": np.array(P["u"]["kg"])[u],
                         "sim": np.array(P["u"]["sim"])[u] / 1e4, "filt": np.array(P["loci"]["filt"]).astype(bool)})


def argument(P, cv, te, Xtr, Xte, tok, verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    vocab_of = lambda seqs: {t for s in seqs for t in tok(s)}
    H = hgm_frame(P)

    # ---------------------------------------------------------- 1. distance from training
    parts = []
    for _, d in cv.groupby(["seed", "fold"]):
        g = gene_measures(Xtr[d.idx.to_numpy()], vocab_of(np.delete(Xtr, d.idx.to_numpy())), tok); g.index = d.index
        parts.append(g)
    Gcv = pd.concat(parts).sort_index()
    assert (Gcv.known.to_numpy() == cv.known_genes.to_numpy()).all(), "known genes differ from trust_rule.labelled()"
    Vtr = vocab_of(Xtr)
    Gte = gene_measures(Xte, Vtr, tok); assert (Gte.known.to_numpy() == te.known_genes.to_numpy()).all()
    Gu = gene_measures(P["u"]["seq"], Vtr, tok); Gh = Gu.iloc[H.u.to_numpy()].reset_index(drop=True)
    assert (Gh.known.to_numpy() == H.known_genes.to_numpy()).all()
    sets = {"cv": (Gcv, cv, len(Xtr)), "test": (Gte, te, len(Xte)),
            "hgm_filtered": (Gh[H.filt.to_numpy()], H[H.filt], int(H.filt.sum())), "hgm_full": (Gh, H, len(H))}
    T1 = {"columns": {"cv": "Training PULs (held out in CV)", "test": "Independent test", "hgm_filtered": "HGM filtered",
                      "hgm_full": "HGM full"}, "rows": []}
    rows = [("CGCs", "int", lambda g, d, n: n),
            ("Median genes per CGC", "int", lambda g, d, n: float(g.genes.median())),
            ("Annotated genes the model has seen", "pct", lambda g, d, n: g.known.sum() / g.annotated.sum()),
            ("Transporter annotations seen in training", "pct", lambda g, d, n: g.tc_known.sum() / max(g.tc.sum(), 1)),
            ("CGCs with fewer than 2 known genes", "pct", lambda g, d, n: float((d.known_genes < 2).mean())),
            ("CGCs with no GH, PL or CE", "pct", lambda g, d, n: float((~g.deg).mean())),
            ("Median similarity to the closest training PUL", "dec", lambda g, d, n: float(d.sim.median())),
            ("CGCs with a close training PUL (similarity ≥ 0.5)", "pct", lambda g, d, n: float((d.sim >= .5).mean()))]
    for name, kind, f in rows:
        T1["rows"].append({"label": name, "kind": kind, "values": {k: f(*v) for k, v in sets.items()}})
    say("=== 1. How far is each set from the training data?\n")
    say(f"{'':52s}" + "".join(f"{c:>18s}" for c in ("CV held out", "test", "HGM filtered", "HGM full")))
    for r in T1["rows"]:
        fmt = {"int": "{:,.0f}", "pct": "{:.1%}", "dec": "{:.2f}"}[r["kind"]]
        say(f"{r['label']:52s}" + "".join(f"{fmt.format(v):>18s}" for v in r["values"].values()))

    # ---------------------------------------------------------- 2. the cutoff
    T2 = []
    say(f"\n=== 2. The cutoff: share labelled, and how often right\n\n{'rule':48s} {'CV lab':>8s} {'CV right':>9s} "
        f"{'test lab':>9s} {'test right':>10s} {'HGM filtered':>16s} {'HGM full':>16s}")
    for name, kw, role in RULES:
        mc, mt, mh = rule(cv, **kw), rule(te, **kw), rule(H, **kw)
        per = np.array([(mc[s].mean(), cv.ok.to_numpy()[mc & s].mean()) for s in (cv.seed == x for x in sorted(cv.seed.unique()))])
        hf, ha = int(mh[H.filt.to_numpy()].sum()), int(mh.sum())
        rec = {"rule": name, "role": role, "cv_labelled": float(mc.mean()), "cv_labelled_sd": float(per[:, 0].std(ddof=1)),
               "cv_right": float(cv.ok[mc].mean()), "cv_right_sd": float(per[:, 1].std(ddof=1)),
               "cv_unlabelled_right": float(cv.ok[~mc].mean()),
               "test_labelled": float(mt.mean()), "test_right": float(te.ok[mt].mean()), "test_unlabelled_right": float(te.ok[~mt].mean()),
               "hgm_filtered": hf, "hgm_filtered_share": hf / int(H.filt.sum()), "hgm_full": ha, "hgm_full_share": ha / len(H)}
        T2.append(rec)
        say(f"{name:48s} {rec['cv_labelled']:8.1%} {rec['cv_right']:9.1%} {rec['test_labelled']:9.1%} {rec['test_right']:10.1%} "
            f"{hf:8,} ({rec['hgm_filtered_share']:5.1%}) {ha:8,} ({rec['hgm_full_share']:5.1%})")
    f = lambda d: ((d.known_genes >= 2) & (d.padj < .05) & (d.prob >= .6) & (d.prob < .7)).to_numpy()
    g = lambda d: ((d.known_genes >= 2) & (d.padj >= .05) & (d.prob >= .7)).to_numpy()
    k1 = lambda d: (d.known_genes < 2).to_numpy()
    why = {"sig_prob_06_07": {"cv": float(cv.ok[f(cv)].mean()), "cv_n": int(f(cv).sum()), "test": float(te.ok[f(te)].mean()),
                              "test_n": int(f(te).sum()), "hgm_filtered_n": int(f(H)[H.filt.to_numpy()].sum())},
           "not_sig_prob_07": {"cv": float(cv.ok[g(cv)].mean()), "test": float(te.ok[g(te)].mean())},
           "under_2_known": {"cv": float(cv.ok[k1(cv)].mean()), "cv_n": int(k1(cv).sum()), "test": float(te.ok[k1(te)].mean()), "test_n": int(k1(te).sum())}}
    say(f"\nCV labelled {T2[0]['cv_labelled']:.1%} ± {T2[0]['cv_labelled_sd']:.1%}, right {T2[0]['cv_right']:.1%} ± {T2[0]['cv_right_sd']:.1%}"
        f" (SD over {cv.seed.nunique()} repeats). Unlabelled calls right: CV {T2[0]['cv_unlabelled_right']:.1%}, test {T2[0]['test_unlabelled_right']:.1%}")
    say(f"why: {json.dumps(why)}")

    # ---------------------------------------------------------- 3. coverage by similarity
    T3 = []
    lab = {"cv": (cv, rule(cv)), "test": (te, rule(te)), "hgm_filtered": (H[H.filt], rule(H)[H.filt.to_numpy()]), "hgm_full": (H, rule(H))}
    say(f"\n=== 3. Coverage by similarity to the closest training PUL (share of CGCs / labelled / right)\n")
    for lo, hi, nm in BANDS:
        rec = {"band": nm, "lo": lo, "hi": hi}
        for k, (d, m) in lab.items():
            b = ((d.sim >= lo) & (d.sim < hi)).to_numpy()
            rec[k] = {"share": float(b.mean()), "labelled": float(m[b].mean()) if b.any() else None, "n_labelled": int((b & m).sum()),
                      "right": float(d.ok.to_numpy()[b & m].mean()) if "ok" in d and (b & m).any() else None, "n": int(b.sum())}
        T3.append(rec)
        say(f"{nm:14s}" + "".join(f"  {k}: {v['share']:5.1%} / {v['labelled']:5.1%}" + (f" / {v['right']:5.1%}" if v["right"] is not None else "")
                                    for k, v in rec.items() if isinstance(v, dict)))
    n = np.array([x["hgm_filtered"]["n_labelled"] for x in T3])
    say(f"HGM filtered labels below similarity 0.5: {n[:2].sum() / n.sum():.0%}")

    # ---------------------------------------------------------- 4. signature genes in the curated literature table
    lit = None
    if "lit" in P["u"]:                     # bitmask per gene list: which of the top substrate's 3 signature genes it lists
        Hl = np.array(P["u"]["lit"])[H.u.to_numpy()] > 0
        mc, mt, mh, kc, kt = rule(cv), rule(te), rule(H), cv.key_lit.to_numpy(bool), te.key_lit.to_numpy(bool)
        ok_c, ok_t = cv.ok.to_numpy(bool), te.ok.to_numpy(bool)
        lit = {"cv": float(kc[mc].mean()), "test": float(kt[mt].mean()),
               "hgm_filtered": float(Hl[mh & H.filt.to_numpy()].mean()), "hgm_full": float(Hl[mh].mean()),
               "cv_right_with": float(ok_c[mc & kc].mean()), "cv_right_without": float(ok_c[mc & ~kc].mean()),
               "test_right_with": float(ok_t[mt & kt].mean()), "test_right_without": float(ok_t[mt & ~kt].mean())}
        say(f"\n=== 4. Passing predictions with a signature gene the literature table lists for that substrate\n{json.dumps(lit)}")
    return {"distance": T1, "cutoffs": T2, "why": why, "by_similarity": T3, "literature": lit}


def main():
    import cfg
    from src.preprocessing.tokenizers import tok_cpu as tok
    c = json.loads((APP / ".page_cache.json").read_text()); P = json.loads(gzip.decompress(base64.b64decode(c["blob"])))
    cv, te = tr.labelled()
    Xtr = np.asarray(cfg.load_train()[0]); Xte = np.asarray(cfg.load_test()[0])
    out = argument(P, cv, te, Xtr, Xte, tok)
    (APP / "hgm_argument.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
