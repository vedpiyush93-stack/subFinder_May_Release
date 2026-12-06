#!/usr/bin/env python3
"""Rebuild the web app's downloadable examples from the December 2026 data and the deployed model.

    python3 scripts/dec2026/make_space_examples.py

Writes to spaces/subfinder/examples/:
  example_100_loci.csv                100 labelled loci from the training set, 7-8 per substrate,
                                      with their curated substrate (known_substrate)
  example_100_loci.txt                the same loci, one per line: id <TAB> gene string
  example_100_loci_ANSWERS.csv        the answer key: locus, known_substrate
  example_100_loci_cgc_standard.out   the same loci rendered as a dbCAN cgc_standard.out table
  example_100_loci_from_cgc.csv       that table read back by the app's own reader
  example_test_100.csv                100 loci of the independent test set, labels not shown,
                                      with what the deployed model says about each
  TEMPLATE_upload_me.csv              its 'note' column, rewritten from the deployed model

Sampling is seeded (42), so a rerun writes the same files.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SPACE = ROOT / "spaces" / "subfinder"
EX = SPACE / "examples"
rng = np.random.default_rng(42)

tr = pd.read_csv(ROOT / "data/Data_6_Dec/training_1069PULiPUL.tsv", sep="\t")
te = pd.read_csv(ROOT / "data/Data_6_Dec/independent_test_3203CGCs_singleSubstrate.tsv", sep="\t")

# ---- 100 labelled training loci: 7 per substrate, plus one more for the 9 largest classes
sizes = tr.substrate.value_counts()
n_per = {s: 7 + (s in set(sizes.index[:100 - 7 * len(sizes)])) for s in sizes.index}
pick = pd.concat([tr[tr.substrate == s].sample(n, random_state=42) for s, n in sorted(n_per.items())])
pick = pick.sample(frac=1, random_state=42).reset_index(drop=True)
pick["locus_id"] = [f"{s.replace(' ', '_')}_{i + 1:03d}" for i, s in enumerate(pick.substrate)]
assert len(pick) == 100 and pick.substrate.nunique() == len(sizes)

pick[["locus_id", "seq", "substrate"]].rename(columns={"seq": "sequence", "substrate": "known_substrate"}) \
    .to_csv(EX / "example_100_loci.csv", index=False)
(EX / "example_100_loci.txt").write_text("".join(f"{i}\t{s}\n" for i, s in zip(pick.locus_id, pick.seq)))
pick[["locus_id", "substrate"]].rename(columns={"locus_id": "locus", "substrate": "known_substrate"}) \
    .to_csv(EX / "example_100_loci_ANSWERS.csv", index=False)

# ---- the same loci as a dbCAN CGC table: one row per gene, one CGC per locus
CAZY = ("GH", "PL", "CE", "CBM", "GT", "AA")
def gene_type(g):
    head = g.split("|")[0]
    if head == "null": return "null"
    if head.startswith(CAZY) and any(c.isdigit() for c in head): return "CAZyme"
    p = head.split(".")
    if len(p) >= 2 and p[0].isdigit() and p[1][:1].isalpha(): return "TC"
    return "TF"

rows, pos = ["\t".join(["CGC#", "Gene Type", "Contig ID", "Protein ID", "Gene Start", "Gene Stop",
                        "Direction", "Protein Family"])], 1000
for i, seq in enumerate(pick.seq, start=1):
    for j, g in enumerate(s.strip() for s in seq.split(",")):
        t = gene_type(g)
        fam = g.replace("|", "+") if t == "TF" else g      # dbCAN joins a regulator's domains with '+'
        rows.append("\t".join([f"CGC{i}", t, "contig1", f"prot{i}_{j}", str(pos), str(pos + 900),
                               rng.choice(["+", "-"]), fam]))
        pos += 1200
(EX / "example_100_loci_cgc_standard.out").write_text("\n".join(rows) + "\n")

os.chdir(SPACE); sys.path.insert(0, str(SPACE))
import engine
from src.preprocessing.cgc_loader import cgc_to_pul_strings
back = cgc_to_pul_strings(EX / "example_100_loci_cgc_standard.out")
pd.DataFrame({"locus_id": list(back), "sequence": list(back.values())}).to_csv(
    EX / "example_100_loci_from_cgc.csv", index=False)
assert list(back.values()) == list(pick.seq), "the CGC table does not read back to the same loci"

# ---- what the deployed model says, in the words the app uses
def verdict(sub):
    sub = sub.sort_values("rank"); w, r = sub.iloc[0], sub.iloc[1]
    if not str(w.verdict).startswith("reported"): return "withheld", w, r
    if not bool(w.significant): return "nochance", w, r
    return ("close" if w.probability - r.probability < 0.30 else "clear"), w, r

t = te.sample(100, random_state=42).reset_index(drop=True)
u = pd.DataFrame({"locus_id": t.cgc_name, "sequence": t.seq,
                  "n_genes_in_locus": [len(s.split(",")) for s in t.seq]})
df = engine.predict_frame(list(zip(u.locus_id, u.sequence)))
OUT = {"clear": "call beats chance", "close": "call beats chance",
       "nochance": "no substrate beat chance", "withheld": "withheld (fewer than 2 readable genes)"}
res = [verdict(df[df.locus == loc]) for loc in u.locus_id]
u["n_genes_model_recognises"] = [int(w.readable_genes) for _, w, _ in res]
u["outcome"] = [OUT[v] for v, _, _ in res]
u["predicted_substrate"] = [w.substrate for _, w, _ in res]
u["probability"] = [round(float(w.probability), 4) for _, w, _ in res]
u.to_csv(EX / "example_test_100.csv", index=False)

tpl = pd.read_csv(EX / "TEMPLATE_upload_me.csv")
df = engine.predict_frame(list(zip(tpl.locus_id, tpl.sequence)))
notes = []
for loc in tpl.locus_id:
    v, w, r = verdict(df[df.locus == loc])
    notes.append(f"only {int(w.readable_genes)} gene(s) the model recognises - call withheld" if v == "withheld" else
                 f"{w.substrate} {w.probability:.2f} vs {r.substrate} {r.probability:.2f} - no substrate beats chance, read both rows" if v == "nochance" else
                 f"{w.substrate} {w.probability:.2f} vs {r.substrate} {r.probability:.2f} - close, read both rows" if v == "close" else
                 f"{w.substrate} at {w.probability:.2f}, driven by {w.signature_genes}")
tpl["note"] = notes
tpl.to_csv(EX / "TEMPLATE_upload_me.csv", index=False)

print(f"wrote 100 training loci ({', '.join(f'{s} {n}' for s, n in sorted(n_per.items()))})")
print(f"100 test loci: {u.outcome.value_counts().to_dict()}")
