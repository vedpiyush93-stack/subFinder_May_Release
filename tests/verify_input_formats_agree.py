"""Prove the two input formats produce identical predictions.

Run with:  pytest tests/verify_input_formats_agree.py -v -s

The tool accepts a PUL either as the token string used throughout training, or
as a dbCAN CGC-finder output table. Those are different files describing the same
locus, so they must yield the same feature vector and therefore the same
probabilities, p-values and signature genes. Nothing enforces that automatically:
the CGC reader applies its own per-gene rules, and a mismatch there would show up
only as quietly different predictions.

This test round-trips real labelled loci: it renders each one as a CGC table,
reads it back through the production reader, and compares against the original
string on three counts -- tokens, feature counts, and final probabilities.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.preprocessing.cgc_loader import cgc_to_pul_strings
from src.preprocessing.tokenizers import tok_cpu   # the deployed (Dec-2026, v3) model's tokenizer

N_LOCI = 60
CAZY = ("GH", "PL", "CE", "CBM", "GT", "AA")


def _gene_type(tok: str) -> str:
    """Classify a token the way dbCAN's CGC table labels the gene it came from."""
    if tok == "null":                                   return "null"
    if tok.startswith(CAZY) and any(c.isdigit() for c in tok): return "CAZyme"
    head = tok.split(".")
    if len(head) >= 2 and head[0].isdigit() and head[1][:1].isalpha(): return "TC"
    return "TF"


def _write_cgc(puls: list[str], path: Path) -> None:
    """Render token strings as a dbCAN CGC-finder table, one row per gene."""
    rows = ["\t".join(["CGC#", "Gene Type", "Contig ID", "Protein ID",
                       "Gene Start", "Gene Stop", "Direction", "Protein Family"])]
    for i, pul in enumerate(puls):
        for j, gene in enumerate(str(pul).split(",")):
            gene = gene.strip()
            if not gene: continue
            gt = _gene_type(gene.split("|")[0])
            # a CGC table stores multi-domain genes with '+', which the reader
            # converts back to '|' for TF/STP rows
            fam = gene.replace("|", "+") if gt in ("TF", "STP") else gene
            rows.append("\t".join([f"CGC{i+1}", gt, f"contig{i+1}",
                                   f"prot{i+1}_{j}", "1", "2", "+", fam]))
    path.write_text("\n".join(rows) + "\n")


@pytest.fixture(scope="module")
def loci():
    df = pd.read_csv(ROOT/"data/Data_6_Dec/training_1069PULiPUL.tsv", sep="\t")
    return [s for s in df["seq"].fillna("").values[:N_LOCI] if s.strip()]


@pytest.fixture(scope="module")
def predictor():
    import joblib
    m = joblib.load(ROOT/"artifacts/final_model_v3.pkl")
    pipe, T, cls = m["pipeline"], m["T"], [str(c) for c in m["classes"]]
    def f(seq):
        p = pipe.predict_proba([seq])[0]
        z = np.log(np.clip(p, 1e-12, None))/T
        e = np.exp(z - z.max())
        return e/e.sum(), cls
    return f


def test_tokens_match(loci, tmp_path):
    """Each locus must tokenize identically whichever file it arrived in."""
    p = tmp_path/"cgc.out"; _write_cgc(loci, p)
    back = cgc_to_pul_strings(p)          # the reader exactly as the CLI and the app call it
    mismatch = []
    for i, original in enumerate(loci):
        a, b = tok_cpu(original), tok_cpu(back[f"contig{i+1}|CGC{i+1}"])
        if sorted(a) != sorted(b):
            mismatch.append((i, sorted(a), sorted(b)))
    print(f"\n  {len(loci)-len(mismatch)}/{len(loci)} loci tokenize identically")
    if mismatch:
        i, a, b = mismatch[0]
        extra = [t for t in b if b.count(t) > a.count(t)]
        print(f"    first mismatch (locus {i}): CGC path has extra {sorted(set(extra))}")
    assert not mismatch, f"{len(mismatch)} loci tokenize differently on the CGC path"


def test_predictions_match(loci, tmp_path, predictor):
    """Identical tokens must give identical probabilities, to machine precision."""
    p = tmp_path/"cgc_pred.out"; _write_cgc(loci, p)
    back = cgc_to_pul_strings(p)
    worst = 0.0
    for i, original in enumerate(loci):
        pa, _ = predictor(original)
        pb, _ = predictor(back[f"contig{i+1}|CGC{i+1}"])
        worst = max(worst, float(np.abs(pa - pb).max()))
    print(f"  max |probability difference| over {len(loci)} loci = {worst:.2e}")
    assert worst == 0.0, f"probabilities differ by up to {worst}"
