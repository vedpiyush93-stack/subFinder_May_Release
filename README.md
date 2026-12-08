<div align="center">

# subFinder

**Give it the gene labels of a polysaccharide utilization locus.
It returns which sugar the locus is for, how sure it is, whether that beats chance,
and which genes decided the call.**

[![Try it in the browser](https://img.shields.io/badge/try%20it-web%20app-0e5c6b?style=for-the-badge)](https://huggingface.co/spaces/vpcfc/subfinder)
[![Cross-validated accuracy](https://img.shields.io/badge/CV%20accuracy-0.8670%20%C2%B1%200.0235-17635f?style=for-the-badge)](#reproduce-every-number)
[![Independent test](https://img.shields.io/badge/independent%20test-0.887-17635f?style=for-the-badge)](#reproduce-every-number)
[![License](https://img.shields.io/badge/license-Apache%202.0-5c6a70?style=for-the-badge)](LICENSE)

</div>

> **December 2026 release.** The model has been retrained on a new training set of 1,069 PULs
> covering 13 substrates, and tested once on 3,203 independent gene clusters it never trained on.
> All 25 benchmark configurations were rerun. [What changed](#what-changed-in-december-2026) ·
> [predictions for dbCAN-HGM](#application-dbcan-hgm) · [the May 2026 release](#the-may-2026-release)

---

## What it does

A PUL is a cluster of genes a bacterium uses to detect, import and break down one
polysaccharide. Tools like dbCAN tell you a PUL is *there* and list its gene labels: CAZyme
families, transporter identifiers and regulators. They do not tell you which sugar it is for.

subFinder does. Feed it the labels and it returns one of **13** substrates:

```bash
python3 scripts/06_inference.py \
  --seq "1.B.14.12.1,GntR,PL6|PL6_1,PL17_2|PL17,2.A.1.14.25,null" --pretty
```

```jsonc
{
  "predicted": "alginate",
  "confidence": 0.9985078369889578,      // calibrated: read it at face value
  "p_value_winner_adjusted": 4.63e-95,   // Bonferroni-corrected over all 13 substrates
  "is_significant": true,                // beats chance AND >= 2 genes were readable
  "n_informative_tokens": 7,
  "signature_genes": [
    { "token": "PL17",        "delta": 0.0082, "is_lit_canonical": true  },
    { "token": "PL6",         "delta": 0.0055, "is_lit_canonical": true  },
    { "token": "2.A.1.14.25", "delta": 0.0027, "is_lit_canonical": false }
  ]
  // ...plus all 13 probabilities, all 13 p-values, vote counts and OOV fraction
}
```

Every prediction comes with three things, because a bare substrate call is not something a user
can act on:

|  |  |
|---|---|
| **a probability that means what it says** | Loci called at 0.95 or above are correct **98.6%** of the time in cross-validation and **98.5%** on the independent test. This is measured on held-out data, not asserted. |
| **a *p*-value** | Each substrate's 500-tree panel is tested against a coin toss, Bonferroni-corrected across the 13. Below the bar the tool reports *no call* rather than guessing. |
| **the genes that drove it** | These come from leave-one-token-out ablation. For **809 of the 929** held-out loci where the question can be asked (**87.1%**), at least one is an enzyme family the literature independently documents for that substrate. On the independent test it is **2,597 of 2,785** (**93.2%**). |

<sub><b>Trained on</b> 1,069 labelled loci · <b>benchmarked</b> across 25 configurations and 625 cross-validation runs · <b>tested once</b> on 3,203 independent gene clusters (accuracy 0.8873, macro-F1 0.8587) · <b>ahead of</b> the published Balanced-Random-Forest baseline by 10.91 pp and of the best of 16 deep sequence models by 8.03 pp in cross-validation.</sub>

---

## Try it without installing anything

### → **[huggingface.co/spaces/vpcfc/subfinder](https://huggingface.co/spaces/vpcfc/subfinder)**

Paste loci, or upload one of these:
- a CSV, TSV or plain-text file;
- a dbCAN `cgc_standard.out` table, straight from the annotation run.

The app takes up to 2,000 loci per run, and a thousand take about two seconds. Results download
as CSV or as a self-contained HTML page.

The app runs the same bundle and the same code as the CLI, and returns the same numbers to the
last decimal. A test enforces this ([see below](#the-web-app-is-this-repo)).

---

## Install

```bash
git clone https://github.com/vedpiyush93-stack/subFinder_May_Release.git
cd subFinder_May_Release
pip install -r requirements.txt
```

There is no Git LFS and nothing to download. The clone contains everything:
- the model;
- the labelled data of both releases;
- the unsupervised corpus;
- every per-fold prediction.

Prediction needs no GPU and takes milliseconds.

## Predict

| Input | Flag | Example |
|---|---|---|
| One locus | `--seq` | `--seq "GH13,CBM48,SusC,null"` |
| Many loci | `--in-csv FILE --col sig_gene_seq` | `--in-csv my_puls.csv --out preds.csv` |
| dbCAN output | `--cgc-standard FILE` | `--cgc-standard data/example_cgc_standard.out` |

`scripts/06_inference.py` uses `artifacts/final_model_v3.pkl`, the December 2026 model, unless
`--model` names another bundle.

The token string and the dbCAN table give **identical** predictions, and a test enforces it.
`pytest tests/verify_input_formats_agree.py` round-trips real loci through the CGC reader and
requires the same tokens and the same probabilities.

### Reading the output

| Field | Meaning |
|---|---|
| `predicted` | the highest-probability substrate |
| `probabilities` | all 13, calibrated, summing to 1 |
| `p_values` | one per substrate, from its forest's vote count: the binomial chance of that many trees voting yes if they were coin flips |
| `p_value_winner_adjusted` | the winner's *p*-value, Bonferroni-corrected over the 13 |
| `is_significant` | clears *p* < 0.05/13 **and** at least 2 genes were readable. For 500 trees that means at least **281** voting yes |
| `insufficient_evidence` | `True` if and only if fewer than 2 genes were readable. The verdict is **withheld, not negative** |
| `signature_genes` | the genes whose removal drops that substrate's probability most |
| `n_informative_tokens` | how many genes the model could actually read: tokens in its vocabulary that are not `null` and not a bare subfamily number |
| `oov_proportion` | fraction of this locus's tokens unseen in training |

**Read significance first.** If the winner does not clear the bar, the locus has no confident
call, so read the top two or three together. In cross-validation the truth is within the top two
**92.8%** of the time and within the top three **95.3%**. On the independent test these are
**94.2%** and **96.3%**.

> **Tokenizer.** `tok_cpu` splits on `,` `|` `_`. A CAZyme subfamily becomes two tokens:
> `GH43_34` gives `GH43` and `34`. Names with an underscore split the same way, so `HATPase_c`
> gives `HATPase` and `c`, and such fragments can appear among the signature genes.
>
> Transporter identifiers are kept whole, at all five TC levels. Give the full TC number as
> current dbCAN writes it (`1.B.14.6.1`): every transporter token the model learned has all five
> levels, and the CGC reader passes them through unchanged.
>
> Keep the `null`s in: how many a locus has is itself evidence.

---

## Reproduce every number

Every figure, table and number of the December 2026 release is generated; none is typed by hand.
None of it needs training or a GPU. It all recomputes from the prediction matrices and data
already in the clone:

```bash
zsh scripts/dec2026/paper_pipeline/run_all.sh    # 6 min on a fresh clone, about a minute after that
```

| Step | Time | Writes to `artifacts/dec2026/` |
|---|---|---|
| `data_facts.py`, `shift_analysis.py` | 2 s | `results/`: class counts, duplicates, locus lengths, train-vs-test shift |
| `p04_benchmark.py` | 1 s | `leaderboard.csv` (25 configs), `per_fold_metrics.csv` (625 rows) |
| `p05_calibrate.py` | 4 min | `calibration_report.csv`, the 25 per-fold temperatures, and the deployed model refit on all 1,069 loci |
| `p06_oof_refit.py` | 20 s | per-fold vote counts, signature-gene ablation |
| `p07_figures.py` | 50 s | 12 figures, `generated/numbers.tex` (179 values) and the tables |
| `p08_independent_test.py`, `p08b_test_siggenes.py` | 20 s | the independent-test leaderboard, figures and `numbers_test*.tex` |
| `p09_verify_numbers.py` | 10 s | nothing: **must pass** |

That last step is the guarantee. `p09` does not reuse the code that wrote the numbers. It
re-derives **66** values from the raw files: the data, the 625 fold predictions, the 25
independent-test prediction sets and the refit model. It requires each one to equal the macro the
pipeline wrote, and the headline values to appear in this README, and it fails loudly on any that
has gone stale. Along the way it checks:
- that every saved fold used exactly the stated split;
- that the deployed configuration is rank 1 by cross-validation;
- that the refit model reproduces the committed test predictions.

Where the manuscript sources are present, `--pdf` also checks that every value they cite appears
in the compiled PDF.

The rendered figures and tables are committed in `artifacts/dec2026/Fig/` and
`artifacts/dec2026/generated/`. The run is deterministic. On a fresh clone with a cold cache, it
regenerated every committed output byte-for-byte: all 16 figures, every `.tex` file, the
leaderboards and the tables. `git status` afterwards was empty. Timings are from a 16-core Apple
M4 Max, with scikit-learn 1.8.0, NumPy 2.0.2 and Matplotlib 3.10.9.

To read the results rather than rebuild them, open
[`notebooks/dec2026_paper_artifacts.ipynb`](notebooks/dec2026_paper_artifacts.ipynb). It is saved
with its outputs. It recomputes both leaderboards from the raw fold and test predictions, shows
every table and figure, and ends by running `p09`. It trains nothing and writes nothing, and runs
in about 15 seconds.

<details>
<summary><b>Retraining, and the leakage audit</b></summary>

```bash
pytest tests/leak_audit.py -v          # every committed fold trained and scored on the stated split;
                                       # embeddings never see a label

python3 scripts/dec2026/train_shallow.py                                         # 9 shallow configs, ~12 min
python3 scripts/dec2026/train_deep.py --archs LSTM LSTMattn --variants fullpre:25   # 8 deep configs
python3 scripts/dec2026/train_deep.py --archs JustAttn Trans --variants full:25     # 8 deep configs
python3 scripts/dec2026/make_deploy_bundle.py                                    # -> artifacts/final_model_v3.pkl
```

- **Protocol:** 5×5 repeated stratified K-fold (seeds 42–46). Each configuration is then fit once
  on all 1,069 training loci and scored once on the 3,203 test loci. The deployed configuration
  is the one ranked first by cross-validation accuracy.
- **Shallow reproducibility:** refitting the count-based shallow configurations reproduces the
  committed fold probabilities to within 3e-8.
- **Deep run time:** the 16 deep configurations took about 16 GPU-hours, which was 3–3.5 h on an
  Apple M4 Max with the configs running concurrently. GPU kernels are not bit-deterministic, so
  expect small fold-by-fold differences on a rerun.
- **Not shipped:** the per-fold classifier weights. Nothing downstream reads them; everything
  reads `probs_test.npz`, `probs_train.npz` and `meta.json`, which are tracked.

[`scripts/dec2026/README.md`](scripts/dec2026/README.md) documents each step, and what the deep
runs do differently from the May 2026 driver.

</details>

---

## What changed in December 2026

- **New data** (`data/Data_6_Dec/`):
  - a training set of 1,069 PULs over 13 substrates, adding fucoidan;
  - an independent test set of 3,203 single-substrate dbCAN gene clusters from gut
    metagenome-assembled genomes, covering 12 substrates.

  The May 2026 training set (`data/Train_data.csv`, 1,030 loci, 12 substrates) is kept.
- **Everything retrained.** All 25 configurations were rerun with the same protocol:
  - 9 shallow configurations, and 16 deep ones built from the frozen embeddings, unchanged;
  - 5×5 repeated stratified K-fold;
  - each configuration also scored once on the independent test set.

  Results are in `artifacts/dec2026/`, and the code is in `scripts/dec2026/`.
- **The deployed model is still chosen by cross-validation rank.** On the new data rank 1 is
  `cpu__ET500_log2`: gene-label counts with `tok_cpu`, and one-vs-rest ExtraTrees. Its CV accuracy
  is 0.8670 ± 0.0235.
- **Full five-level TC identifiers, in every model.** All 25 configurations read transporter
  identifiers whole, at all five levels, as current dbCAN writes them (`1.B.14.6.1`).
- **Deep models read the whole locus.** Input length is now the longest training locus (72
  tokens), not 30. Recurrent models receive their padding before the genes.
- **New model bundle.** `artifacts/final_model_v3.pkl` is the default for the CLI and the web
  app. `artifacts/final_model_v2.pkl` remains for the May 2026 release.
- **Give full five-level transporter numbers.** The deployed model reads TC identifiers whole,
  as current dbCAN writes them. It keeps bare subfamily numbers as tokens, but they do not count
  as readable genes for the evidence rule.
- **Numbers are not comparable across releases.** The two releases use different training sets
  and different numbers of substrates. The new release is also checked against an independent
  test set, which the May release did not have.

## Application: dbCAN-HGM

The deployed model, run on the 117,185 human-gut CAZyme gene clusters that have no substrate in
[dbCAN-HGM](https://pro.unl.edu/dbCAN_HGM). A prediction passes a cutoff chosen on cross-validation
when its cluster has 2 or more known genes, p < 0.05 and probability ≥ 0.7. Predictions that pass
were right 96.4% ± 0.4 of the time in cross-validation and 97.4% on the independent test. Of the
85,220 clusters that are not GT-only, 15,076 pass.

**→ [Browse every prediction](https://vedpiyush93-stack.github.io/subFinder_May_Release/)**: in the
browser, nothing to install. The code, how to rerun it and a guide to the prediction file are in
[`scripts/dec2026/application/`](scripts/dec2026/application/); the input files are in
[`data/HGM/`](data/HGM/).

---

## The web app is this repo

`spaces/subfinder/` **is** the deployed Hugging Face Space: the same directory, pushed as-is. It
is self-contained on purpose. It carries its own copy of the model bundle and of the inference
modules it needs, so the running app never imports from the research tree and a refactor here
cannot break it.

```
spaces/subfinder/
├── app.py                 Gradio interface
├── engine.py              prediction + batched leave-one-token-out ablation
├── render.py theme.py sortjs.py    the results view
├── final_model_v3.pkl     the deployed bundle, byte-identical to artifacts/final_model_v3.pkl
├── src/                   trimmed copy: tokenizer, temperature, ablation, CGC reader, literature table
├── examples/              downloadable example inputs in every accepted format
└── requirements.txt       pinned to the versions the model was pickled with
```

Deploy or update it with:

```bash
python3 scripts/15_deploy_space.py --repo vpcfc/subfinder
```

<details>
<summary><b>Why it is packaged this way</b></summary>

**The copies are checked, not trusted.** `pytest tests/verify_space_parity.py` loads both
bundles and compares the temperature, the class list, the tree count and the vocabulary. It then
runs edge-case loci through the CLI predictor and through the app engine:
- one informative gene;
- none at all;
- unknown labels;
- a close two-way call.

The substrate, the probability, the *p*-value and the significance verdict must agree to within
1e-12.

**Pinned Python and scikit-learn.** The model is pickled with scikit-learn 1.8.0, which needs
Python 3.11 or newer. The Space image defaults to 3.10, so the Space's own `README.md` pins
3.12.12. An estimator unpickled under a different minor version either warns or fails, and a
silent partial load would be worse than either.

**The GPU probe.** `app.py` defines one trivial `@spaces.GPU` function that nothing calls.
ZeroGPU refuses to start a Space with no GPU-decorated function, but this model is CPU-only
scikit-learn. Decorating the real prediction would request a GPU on every click and use up the
daily quota for no speedup at all.

</details>

---

## Tests

```bash
pytest                                  # ~2.5 min
```

| Suite | Asserts |
|---|---|
| `leak_audit.py` | outer test ∩ outer train = ∅ for every split, and every committed December 2026 fold matches its split; embeddings never see a label or a fold |
| `verify_input_formats_agree.py` | token string ≡ dbCAN CGC table: same tokens, same probabilities |
| `verify_evidence_guard.py` | a call is withheld below two readable genes, and `null` never surfaces as a signature gene |
| `verify_paste_equals_upload.py` | pasted text and an uploaded file give the same predictions |
| `verify_space_parity.py` | the deployed app and the CLI return the same numbers |
| `verify_reduced_embedding_files.py` | the compacted FastText matches the full gensim model |

The format test earns its keep. A previous CGC default double-counted transporters and moved
predictions by up to 0.251 without raising anything.

---

## Repository layout

```
data/       Data_6_Dec/: 1,069 labelled PULs + 3,203 independent test CGCs (Dec 2026)
            Train_data.csv: 1,030 labelled PULs (May 2026)
            HGM/: 117,185 dbCAN-HGM clusters without a substrate (the application)
            curated CAZy-substrate table · unsupervised corpus (359,763 PULs)
src/        library: preprocessing, embeddings, shallow, deep, calibration, ablation, inference
scripts/    dec2026/: the December 2026 retraining and reproduction pipeline
            dec2026/application/: the dbCAN-HGM predictions and their site
            01 through 15: numbered drivers of the May 2026 release
notebooks/  dec2026_paper_artifacts.ipynb: the December 2026 results, table by table
            build_paper_artifacts.ipynb: the May 2026 release
artifacts/  dec2026/: per-fold and independent-test predictions, leaderboards, calibration,
                      ablation, figures and generated tables of the December 2026 release
            dec2026/application/: every dbCAN-HGM prediction, and the cutoff's record
            final_model_v3.pkl (Dec 2026, deployed) · final_model_v2.pkl and the rest (May 2026)
spaces/     the deployed web app
tests/      the six suites above
```

> `paper/`, `presentations/` and `unravel/` are gitignored. They are drafts under active revision,
> not part of the released code. Everything needed to reproduce the numbers is tracked here; the
> manuscript sources are shared with collaborators directly.

<details>
<summary><b>The model in one block</b></summary>

```
tokenizer    tok_cpu: split on ',' '|' '_'; the subfamily number is kept as its own token;
             transporter IDs are kept whole. 953 tokens, ~18.3 per locus.

features     CountVectorizer(tokenizer=tok_cpu, lowercase=False)

classifier   OneVsRestClassifier(ExtraTreesClassifier(
               n_estimators=500, max_features='log2',
               class_weight='balanced', bootstrap=False))

calibration  temperature scaling on the per-class scores: one scalar, fit against ECE by
             inner 5-fold CV on the training set. T = 0.5638.
             ECE 0.151 -> 0.016 in cross-validation, 0.192 -> 0.028 on the independent test.

evaluation   5x5 repeated stratified K-fold: 25 fits, 5,345 held-out predictions;
             then one fit on all 1,069 loci, scored once on 3,203 independent loci.
```

Replacing the Balanced Random Forest with ExtraTrees, both reading gene-label counts, moves
cross-validated accuracy from 0.7579 to 0.8670. The two also split the gene string slightly
differently, so that margin is not the classifier alone.

</details>

---

## The May 2026 release

The first release is unchanged in this repository:
- the model `artifacts/final_model_v2.pkl`;
- its training set `data/Train_data.csv` (1,030 loci, 12 substrates);
- its per-fold predictions under `artifacts/`;
- the numbered scripts, and its notebook `notebooks/build_paper_artifacts.ipynb`.

It reported a cross-validated accuracy of 0.9177 ± 0.0146 on that training set. To use it, pass
`--model artifacts/final_model_v2.pkl`.

<details>
<summary><b>Reproducing the May 2026 numbers</b></summary>

```bash
export REPRO_REP_SEED=1000                       # required; artifacts/ is rep_1

python3 scripts/04_benchmark.py                  #  5 s   leaderboard.csv, 26 configs
python3 scripts/04b_rebuild_per_fold_metrics.py  #  5 s   per_fold_metrics.csv, 650 rows
python3 scripts/05_calibrate_best.py             # 30 s   calibration_report.csv, 4 methods
python3 scripts/07_build_paper_artifacts.py      # 45 s   paper/audit_output.txt
python3 scripts/07c_build_paper_figures.py       # 40 s   12 figures + paper/generated/*.tex
python3 scripts/07b_verify_paper_numbers.py      # checks the values against the compiled manuscript
```

Retraining: `scripts/02_train_shallow.py --retrain` (20 min, all shallow),
`scripts/13_train_tc2_refinement.py` (90 s, the deployed v2 model),
`scripts/03_train_deep.py --retrain` (1.5 h, all 16 deep) and
`scripts/01_train_embeddings.py --retrain` (21 min, all six embeddings). `REPRO_REP_SEED=1000`
is not optional for these: it defaults to 42, which silently trains a different model.

</details>

---

## License

Apache License 2.0: see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). The web app ships under the
same licence.

The curated CAZy-family-to-substrate mapping in
`data/Literature_Data_fam_substrate_mapping.tsv` is compiled from the primary literature cited in
the manuscript; the underlying facts belong to those publications.

## Citation

```bibtex
@misc{subfinder2026,
  title = {subFinder: predicting the substrate of a polysaccharide utilization
           locus with a calibrated, explainable model},
  year  = {2026},
  url   = {https://github.com/vedpiyush93-stack/subFinder_May_Release}
}
```
