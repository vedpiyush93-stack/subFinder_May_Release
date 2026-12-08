#!/usr/bin/env python3
"""Score the unlabelled dbCAN-HGM CGCs with the deployed model and build the interactive site.

    python3 scripts/dec2026/application/build_hgm_browser.py
    python3 scripts/dec2026/application/build_hgm_browser.py --page-only   # re-render the page from the last run

Inputs: the CGCs of dbCAN-HGM (Yan et al., Nucleic Acids Res. 2026) that have no substrate there.
  data/HGM/application_117185CGCs_unlabeled.tsv          all of them
  data/HGM/application_85220CGCs_unlabeled_noGTonly.tsv  the same, without GT-only CGCs (GTs, no GH/PL/CE/AA)

Outputs
  site/index.html                    one self-contained page: the cutoff, its record in CV and on test, every CGC
  site/data/                         the download the page links to (a copy of hgm_predictions.tsv.gz)
  artifacts/dec2026/application/
    hgm_predictions.tsv.gz           one row per CGC, all 13 probabilities and p-values
    hgm_summary.json                 counts that pass the cutoff, per file and substrate
    hgm_argument.json                the overview's numbers: distance, cutoffs, similarity, literature (hgm_shift_argument.py)

Run trust_features_cv.py and trust_rule.py first (run_all.sh does all of it); publish_pages.sh puts site/ online.

Every prediction comes from the web app's own engine (spaces/subfinder/engine.py), so a CGC pasted into the server
gives the same probabilities and p-values as this page. The script checks that on a random sample of gene lists, and
checks the test set against trust_rule.py, before it writes anything.
"""
from __future__ import annotations
import base64, gzip, json, os, shutil, sys, time
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[3]
SPACE = ROOT / "spaces" / "subfinder"
HGM = ROOT / "data" / "HGM"
OUT = ROOT / "artifacts" / "dec2026" / "application"
SITE = ROOT / "site"
TEMPLATE = Path(__file__).with_name("hgm_browser_template.html")
FULL = HGM / "application_117185CGCs_unlabeled.tsv"
FILT = HGM / "application_85220CGCs_unlabeled_noGTonly.tsv"
DETAIL_MIN = 0.05    # key genes for every substrate at or above this probability, as on the server
CHUNK = 4000
CACHE = OUT / ".page_cache.json"
DOWNLOADS = ["hgm_predictions.tsv.gz"]                 # the page links only this; the JSONs stay in artifacts/
DBCAN_HGM = {"cgcs": 121883, "in_families": 58579, "with_substrate": 4640, "genomes": 6031,
             "url": "https://pro.unl.edu/dbCAN_HGM", "doi": "10.1093/nar/gkaf1185",
             "cite": "Yan Y, et al. dbCAN-HGM: CAZyme gene clusters in gut microbiomes of diverse human populations. "
                     "Nucleic Acids Res. 2026;54(D1):D555–D563."}
REPO = "https://github.com/vedpiyush93-stack/subFinder_May_Release"

t0 = time.time()
def log(m): print(f"[hgm {time.time() - t0:6.1f}s] {m}", flush=True)

def write_page(meta: dict, blob: str) -> None:
    html = TEMPLATE.read_text()
    html = html.replace("__META_JSON__", json.dumps(meta, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/"))
    html = html.replace("__PAYLOAD_B64__", blob)
    (SITE / "data").mkdir(parents=True, exist_ok=True)
    (SITE / "index.html").write_text(html)
    for f in (SITE / "data").iterdir():
        if f.name not in DOWNLOADS:
            f.unlink()
    for f in DOWNLOADS:
        shutil.copy2(OUT / f, SITE / "data" / f)
    log(f"wrote site/index.html ({(SITE / 'index.html').stat().st_size / 1e6:.1f} MB) and site/data/")

if "--page-only" in sys.argv:              # template changes only: reuse the scored data
    c = json.loads(CACHE.read_text())
    write_page(c["meta"], c["blob"])
    sys.exit(0)

# ---------------------------------------------------------------- the server's engine, then the trust rule
cwd = os.getcwd(); os.chdir(SPACE); sys.path.insert(0, str(SPACE))
import engine                                    # loads final_model_v3.pkl, as the Space does
from src.calibration.temperature import apply_temperature
os.chdir(cwd)
sys.path.insert(0, str(Path(__file__).parent))
import trust_rule as tr                          # bucket(), known_genes(), nearest_similarity(); heavy imports are lazy
import hgm_shift_argument as ha
RULE = json.loads((OUT / "trust_rule.json").read_text())
PIPE, T, K, NT = engine.PIPE, engine.T, engine.K, engine.NTREES
CLASSES = engine.CLASSES
VOCAB = sorted(engine.VOCAB)
VIDX = {t: i for i, t in enumerate(VOCAB)}
TOK = engine.TOKENIZE                            # tok_cpu, as pickled with the model

def score(seqs: list[str]):
    """Probabilities, votes and adjusted p-values (engine arithmetic), known genes and bucket."""
    V = engine._vote_fractions(seqs)
    P = apply_temperature(PIPE.predict_proba(seqs), T)
    counts = np.rint(V * NT).astype(int)
    pvals = np.minimum(1.0, K * binom.sf(counts - 1, NT, 0.5))
    top = np.argsort(-P, axis=1)[:, 0]          # the server's ranking
    r = np.arange(len(seqs))
    sig = pvals[r, top] < tr.ALPHA
    kg = np.array([tr.known_genes(s, engine.VOCAB, TOK) for s in seqs])
    bkt = tr.bucket(P[r, top], pvals[r, top], kg)
    labels = np.array([engine.informative_tokens(s) for s in seqs])
    server_call = sig & (labels >= engine.MIN_INFORMATIVE)    # only for the parity check below
    return P, counts, pvals, kg, bkt, server_call

# ---------------------------------------------------------------- data
full = pd.read_csv(FULL, sep="\t", dtype=str).fillna("")
filt = pd.read_csv(FILT, sep="\t", dtype=str).fillna("")
assert set(filt.cgc_name) <= set(full.cgc_name), "the filtered file must be a subset of the full one"
full["in_filtered"] = full.cgc_name.isin(set(filt.cgc_name))
m = full.cgc_name.str.extract(r"^(.*)_CGC(\d+)$")
assert m.notna().all().all(), "every CGC name should read <genome>_CGC<n>"
full["genome"], full["cgc_n"] = m[0], m[1].astype(int)
U = pd.Series(full.seq.unique()); uidx = {s: i for i, s in enumerate(U)}
full["u"] = full.seq.map(uidx)
log(f"{len(full):,} CGCs ({full.in_filtered.sum():,} in the filtered set), {len(U):,} distinct gene lists")
trn = pd.read_csv(ROOT / "data/Data_6_Dec/training_1069PULiPUL.tsv", sep="\t")
te = pd.read_csv(ROOT / "data/Data_6_Dec/independent_test_3203CGCs_singleSubstrate.tsv", sep="\t")

# ---------------------------------------------------------------- labelled data: CV held-out and test predictions
cv, tl = tr.labelled()                           # known genes (fold vocabulary) and similarity (fold training) per row
padj_table = np.minimum(1.0, K * binom.sf(np.arange(NT + 1) - 1, NT, 0.5))
for d in (cv, tl):
    assert np.allclose(padj_table[d.votes.to_numpy()], d.padj.to_numpy(), rtol=1e-9, atol=0), "p-values must follow the votes"

# the test set, scored here by the engine, must match trust_rule.py's rows and buckets
Pt, Ct, _, _, bt, _ = score(list(te.seq))
assert (bt == np.array(RULE["test_bucket"])).all(), "test buckets differ from trust_rule.py"
rt = np.arange(len(te)); tt = np.argsort(-Pt, axis=1)[:, 0]
assert (Ct[rt, tt] == tl.votes.to_numpy()).all() and np.allclose(Pt[rt, tt], tl.prob.to_numpy(), atol=1e-9)
ok = np.array(CLASSES)[tt] == te.substrate.to_numpy()
assert (ok == tl.ok.to_numpy()).all()
for b in RULE["buckets"]:
    s = ok[bt == b["id"]]
    assert len(s) == b["test"]["n"] and (not len(s) or abs(s.mean() - b["test"]["acc"]) < 1e-12), b["label"]
log("the test set lands in trust_rule.py's buckets with the same accuracies, votes and probabilities")

# ---------------------------------------------------------------- score every distinct gene list
P, counts, pvals, kg, bkt, server_call = score(list(U))
tier = tr.TIER_OF[bkt]
order = np.argsort(-P, axis=1)          # per distinct gene list, as the server ranks them
sim, near = tr.nearest_similarity(list(U), list(trn.seq), TOK)
log("probabilities, votes, p-values, buckets and similarity to the closest training PUL done")

sig = []                                          # per gene list: "ci:tok,delta,tok,delta;ci:..."
top_key, top_lit = [], []                         # the top substrate's signature genes, and which the literature table lists
for a in range(0, len(U), CHUNK):
    seqs = list(U[a:a + CHUNK])
    wanted = [[int(c) for c in range(K) if P[a + r, c] >= DETAIL_MIN] for r in range(len(seqs))]
    for r, d in enumerate(engine.signature_genes_batch(seqs, wanted, 3)):
        g = d.get(int(order[a + r, 0]), [])
        top_key.append([VIDX[t] for t, _, _ in g]); top_lit.append(sum(1 << j for j, (_, _, lit) in enumerate(g) if lit))
        sig.append(";".join(f"{ci}:" + ",".join(f"{VIDX[t]},{round(dl * 1000)}" for t, dl, _ in g)
                            for ci, g in sorted(d.items()) if g))
    log(f"key genes {min(a + CHUNK, len(U)):,}/{len(U):,}")

# ---------------------------------------------------------------- parity with the server, on a sample
rng = np.random.default_rng(42)
sample = sorted(rng.choice(len(U), 400, replace=False))
ref = engine.predict_frame([(str(i), U[i]) for i in sample])
bad = 0
for i in sample:
    r = ref[ref.locus == str(i)].set_index("substrate")
    for ci, sub in enumerate(CLASSES):
        assert abs(r.loc[sub, "probability"] - P[i, ci]) < 1e-12
        assert abs(r.loc[sub, "p_value"] - pvals[i, ci]) <= 1e-12 * max(1.0, pvals[i, ci])
    w = r[r["rank"] == 1].iloc[0]
    assert bool(w.significant) == bool(server_call[i]), f"significance disagrees with the server for gene list {i}"
    mine = {CLASSES[int(x.split(":")[0])]: [VOCAB[int(t)] for t in x.split(":")[1].split(",")[0::2]]
            for x in sig[i].split(";") if x}
    for sub, row in r.iterrows():
        theirs = [g for g in str(row.signature_genes).split(", ") if g and g != "nan"]
        if theirs != mine.get(sub, []):
            bad += 1
log(f"parity with the server engine on {len(sample)} gene lists: probabilities, p-values and significance equal; "
    f"key-gene lists differing: {bad}")
assert bad == 0

# ---------------------------------------------------------------- labelled references
test_lab = {uidx[s]: [n, l] for s, n, l in zip(te.seq, te.cgc_name, te.substrate) if s in uidx}
train_lab = {uidx[s]: [n, l] for s, n, l in zip(trn.seq, trn.pul_name, trn.substrate) if s in uidx}

# ---------------------------------------------------------------- summary per dataset, recommended cutoff
top = order[:, 0]
r = np.arange(len(U))
labelled_u = (kg >= tr.MIN_GENES) & (pvals[r, top] < tr.ALPHA) & (P[r, top] >= tr.CUT)
high_u = labelled_u & (pvals[r, top] < tr.STRONG_P) & (P[r, top] >= tr.HIGH_PROB)
def summarise(mask):
    d = full[mask]; u = d.u.to_numpy(); tp = top[u]
    lab, hi = labelled_u[u], high_u[u]
    s = {"n": int(len(d)), "distinct": int(d.u.nunique()),
         "labelled": int(lab.sum()), "high": int(hi.sum()), "too_few_known": int((kg[u] < tr.MIN_GENES).sum()),
         "by_substrate": {c: [int(((tp == ci) & hi).sum()), int(((tp == ci) & lab & ~hi).sum())] for ci, c in enumerate(CLASSES)}}
    tm = np.array([x in test_lab for x in u])
    agree = np.array([CLASSES[top[x]] == test_lab[x][1] for x in u[tm]])
    s["test_match"] = {"n": int(tm.sum()), "agree": float(agree.mean()) if tm.any() else None,
                       "n_labelled": int((tm & lab).sum()),
                       "agree_labelled": float(agree[lab[tm]].mean()) if (tm & lab).any() else None}
    return s

masks = {"full": np.ones(len(full), bool), "filtered": full.in_filtered.to_numpy(), "removed": ~full.in_filtered.to_numpy()}
summary = {k: summarise(v) for k, v in masks.items()}
for k, s in summary.items():
    log(f"{k}: {s['labelled']:,} labelled ({s['high']:,} high) of {s['n']:,}; test-match {s['test_match']}")

def sig_tokens(i: int, ci: int) -> list[str]:
    """Key genes of gene list i for substrate ci, decoded from the compact string."""
    for part in sig[i].split(";"):
        if part and int(part.split(":")[0]) == ci:
            return [VOCAB[int(t)] for t in part.split(":")[1].split(",")[0::2]]
    return []

assert all([VOCAB[t] for t in top_key[i]] == sig_tokens(i, order[i, 0]) for i in range(len(U))), "top key genes differ from sig"

# ---------------------------------------------------------------- per-CGC table
OUT.mkdir(parents=True, exist_ok=True)
u = full.u.to_numpy(); top_u = order[u, 0]
why_not = np.where(kg[u] < tr.MIN_GENES, f"fewer than {tr.MIN_GENES} known genes",            # the page's reasons, in its order
          np.where(~(pvals[u, top_u] < tr.ALPHA), f"not significant (p >= {tr.ALPHA})",
          np.where(P[u, top_u] < tr.CUT, f"probability below {tr.CUT}", "")))
assert ((why_not == "") == labelled_u[u]).all()
tab = pd.DataFrame({
    "cgc_name": full.cgc_name, "cgc_family": full.cgc_family, "gt_only": np.where(full.in_filtered, "no", "yes"),
    "n_genes": full.seq.str.count(",") + 1, "known_genes": kg[u],
    "prediction": [CLASSES[x] for x in order[u, 0]], "passes_cutoff": np.where(labelled_u[u], "yes", "no"), "why_not": why_not,
    "probability": P[u, order[u, 0]].round(6),
    "p_value": [float(f"{x:.4g}") for x in pvals[u, order[u, 0]]], "yes_votes_of_500": counts[u, order[u, 0]],
    "similarity_to_closest_training_pul": sim[u].round(4), "closest_training_pul": trn.pul_name.to_numpy()[near[u]],
    "runner_up": [CLASSES[x] for x in order[u, 1]], "runner_up_probability": P[u, order[u, 1]].round(6),
    "signature_genes": [", ".join(sig_tokens(i, order[i, 0])) for i in u],
    "signature_genes_in_literature": [", ".join(VOCAB[t] for j, t in enumerate(top_key[i]) if top_lit[i] >> j & 1) for i in u],
    "gene_list": full.seq,
})
for ci, c in enumerate(CLASSES):
    tab[f"prob_{c.replace(' ', '_')}"] = P[u, ci].round(6)
for ci, c in enumerate(CLASSES):
    tab[f"p_{c.replace(' ', '_')}"] = [float(f"{x:.4g}") for x in pvals[u, ci]]
with gzip.GzipFile(OUT / "hgm_predictions.tsv.gz", "wb", mtime=0) as fh:     # mtime=0: same bytes on a rerun
    fh.write(tab.to_csv(sep="\t", index=False).encode())
log(f"wrote hgm_predictions.tsv.gz ({len(tab):,} rows)")

# ---------------------------------------------------------------- the page payload
genomes = sorted(full.genome.unique()); gidx = {g: i for i, g in enumerate(genomes)}
fams = sorted(f for f in full.cgc_family.unique() if f); fidx = {f: i for i, f in enumerate(fams)}
cidx = {c: i for i, c in enumerate(CLASSES)}
p4 = lambda x: [int(v) for v in np.floor(np.asarray(x) * 10000 + 1e-9)]     # truncated: 0.6999 never shows 0.700
s4 = lambda x: [int(v) for v in np.rint(np.asarray(x) * 10000)]
def rows(d, seed=False):
    out = {"prob": p4(d.prob), "votes": [int(v) for v in d.votes], "kg": [int(v) for v in d.known_genes],
           "ok": [int(v) for v in d.ok], "pred": [cidx[v] for v in d.pred], "truth": [cidx[v] for v in d.truth], "sim": s4(d.sim)}
    if seed: out["seed"] = [int(v) for v in d.seed]
    return out
payload = {
    "classes": CLASSES, "vocab": VOCAB, "ntrees": NT, "padj": [float(x) for x in padj_table],
    "u": {"seq": list(U), "prob": p4(P.ravel()), "votes": [int(x) for x in counts.ravel()], "kg": [int(x) for x in kg],
          "bucket": [int(x) for x in bkt], "sig": sig, "key": top_key, "lit": top_lit, "top": [int(x) for x in order[:, 0]], "sim": s4(sim), "near": [int(x) for x in near]},
    "loci": {"genome": [gidx[g] for g in full.genome], "n": [int(x) for x in full.cgc_n],
             "fam": [fidx.get(f, -1) for f in full.cgc_family], "u": [int(x) for x in u],
             "filt": [int(x) for x in full.in_filtered]},
    "genomes": genomes, "families": fams,
    "train": {"name": list(trn.pul_name), "sub": [cidx[x] for x in trn.substrate]},
    "lab": {"cv": rows(cv, seed=True), "test": rows(tl)},
    "test_match": {str(k): v for k, v in test_lab.items()},
    "train_match": {str(k): v for k, v in train_lab.items()},
}
ARG = ha.argument(payload, cv, tl, np.asarray(trn.seq), np.asarray(te.seq), TOK, verbose=False)
(OUT / "hgm_argument.json").write_text(json.dumps(ARG, indent=1, ensure_ascii=False))
assert ARG["cutoffs"][0]["hgm_filtered"] == summary["filtered"]["labelled"] and ARG["cutoffs"][0]["hgm_full"] == summary["full"]["labelled"]
log(f"argument: labelled {ARG['cutoffs'][0]['hgm_filtered']:,} filtered / {ARG['cutoffs'][0]['hgm_full']:,} full")

meta = {
    "generated": date.today().isoformat(), "model": "cpu__ET500_log2 (final_model_v3.pkl)",
    "T": round(T, 4), "vote_threshold": int(engine.VOTE_THRESHOLD), "detail_min": DETAIL_MIN,
    "recommended": {"kg": tr.MIN_GENES, "p": tr.ALPHA, "prob": tr.CUT},
    "high": {"p": tr.STRONG_P, "prob": tr.HIGH_PROB},
    "rule": {k: v for k, v in RULE.items() if k != "test_bucket"},
    "summary": summary, "argument": ARG, "dbcan_hgm": DBCAN_HGM, "repo": REPO,
    "space": "https://huggingface.co/spaces/vpcfc/subfinder",
    "files": {"full": FULL.name, "filtered": FILT.name}, "n_genomes": len(genomes),
}
(OUT / "hgm_summary.json").write_text(json.dumps({k: v for k, v in meta.items() if k != "argument"}, indent=1, ensure_ascii=False))
page = {k: v for k, v in payload.items() if k not in ("lab", "test_match", "train_match", "families")}   # what the page reads
page["u"] = {k: v for k, v in payload["u"].items() if k not in ("bucket", "sig")}
page["loci"] = {k: v for k, v in payload["loci"].items() if k != "fam"}
blob = base64.b64encode(gzip.compress(json.dumps(page, separators=(",", ":")).encode(), 9, mtime=0)).decode()
CACHE.write_text(json.dumps({"meta": meta, "blob": blob}))
write_page(meta, blob)
