# The December 2026 release: retraining and reproduction

These scripts retrain the whole benchmark on the December 2026 data and rebuild every number,
table and figure of the release. They write only to `artifacts/dec2026/`, plus the deployable
bundle `artifacts/final_model_v3.pkl`. The May 2026 scripts in `scripts/01`–`15` and their
artifacts are left as they were.

| Input | |
|---|---|
| `data/Data_6_Dec/training_1069PULiPUL.tsv` | 1,069 labelled PULs, 13 substrates (fucoidan is new) |
| `data/Data_6_Dec/independent_test_3203CGCs_singleSubstrate.tsv` | 3,203 dbCAN CGCs from gut MAGs, 12 substrates |
| `data/unsupervised_corpus.txt.gz`, `artifacts/embeddings/` | the unlabelled corpus and the frozen embeddings trained on it (unchanged) |
| `data/Literature_Data_fam_substrate_mapping.tsv` | the curated CAZy family → substrate table |

## 1. Rebuild every number from the committed predictions (no training)

```zsh
zsh scripts/dec2026/paper_pipeline/run_all.sh
```

This runs the steps below in order, logging to `artifacts/dec2026/logs/`. On a fresh clone it takes
about 6 minutes on 16 cores, most of it in p05. Expensive work is cached in
`artifacts/dec2026/cache/`, so a second run takes about a minute. On a fresh clone the run
regenerates every committed output in `artifacts/dec2026/` byte-for-byte. The script uses `$PY` if set,
otherwise `.venv/bin/python`, otherwise `python3`.

| Step | Writes to `artifacts/dec2026/` |
|---|---|
| `data_facts.py` | `results/data_facts.txt`: class counts, duplicates, locus lengths, corpus overlap |
| `shift_analysis.py` | `results/s7_shift_analysis.txt`: how the test set differs from the training set |
| `p04_benchmark.py` | `leaderboard.csv` (25 configs ranked by 5×5 CV accuracy), `per_fold_metrics.csv` (625 rows) |
| `p05_calibrate.py` | `calibration_report.csv`, `calibration_T_per_fold.csv`, `final_model.pkl` (the rank-1 config refit on all 1,069 loci with its temperature) |
| `p06_oof_refit.py` | `oof_vote_fractions.npz` (per-fold tree votes), `ablation/`, `tables/table12_*` |
| `p07_figures.py` | `Fig/fig0–5, figS1–S5`, `generated/numbers.tex` and `table_*.tex`, `tables/*.csv` |
| `p08_independent_test.py` | `leaderboard_test.csv`, `generated/numbers_test.tex`, `Fig/figT1–T4`, `tables/test_*.csv` |
| `p08b_test_siggenes.py` | `ablation/sig_gene_ablation_test.csv`, `generated/numbers_test_sig.tex` |
| `p09_verify_numbers.py` | nothing: it checks, and exits non-zero on any mismatch |

`p09_verify_numbers.py` is the guarantee. It does not reuse the code that wrote the numbers. It
starts again from the data files, the 625 committed fold predictions, the 25 independent-test
prediction sets and the refit model (in a fresh clone, its shipped copy `artifacts/final_model_v3.pkl`),
and re-derives 66 values. It requires every one to equal the
macro the pipeline wrote, the headline values to appear in the top-level `README.md`, and, where
the LaTeX sources are present, every cited value to appear in the compiled manuscript (`--pdf`).
Along the way it checks that:

- each saved fold uses exactly the indices of the stated split (seeds 42–46), and the five folds
  of each repeat partition the training set;
- `leaderboard.csv` agrees with accuracies recomputed from the raw probabilities;
- the deployed config is rank 1 by CV;
- the refit model reproduces the saved independent-test predictions;
- the per-fold vote fractions normalise to the saved fold probabilities.

`--full` also refits the deployment temperature from scratch.

[`notebooks/dec2026_paper_artifacts.ipynb`](../../notebooks/dec2026_paper_artifacts.ipynb) goes through
the same outputs section by section: the CV leaderboard, per-substrate performance, calibration,
the trust guards, signature genes, literature agreement and the independent test. It recomputes
both leaderboards and the per-substrate table from the raw predictions, shows every figure, and
ends by running `p09`. It is committed with its outputs.

## 2. Retrain the 25 configurations

```zsh
python3 scripts/dec2026/train_shallow.py          # 9 shallow configs: 5x5 CV + test, ~12 min on 16 cores
python3 scripts/dec2026/train_deep.py --archs LSTM LSTMattn --variants fullpre:25
python3 scripts/dec2026/train_deep.py --archs JustAttn Trans  --variants full:25
```

Both write `predictions/<config>/r<seed>_f<fold>/{probs_test.npz, probs_train.npz, meta.json}` and
`independent_test/<config>.npz` in the May 2026 layout, then section 1 rebuilds everything from them.
Both resume: a finished fold is skipped on relaunch.

- **Splits:** `src.splits.rskf_splits`, 5×5 repeated stratified K-fold, seeds 42–46. Each
  configuration is then fit once on all 1,069 training loci and scored once on the 3,203 test loci.
- **Selection:** the deployed configuration is rank 1 by mean CV accuracy. Test labels play no
  part in it.
- **Transporters:** every configuration reads TC identifiers whole, at all five levels, as
  current dbCAN writes them.
- **Shallow:** 9 configurations with the May 2026 hyperparameters, and model seed 42. Refitting
  the count-based configurations (`cpu`, `cv`) reproduces the
  committed fold probabilities to within 3e-8. Doc2Vec's `infer_vector` depends on
  `PYTHONHASHSEED`, so the two `d2v` configurations reproduce exactly only under a fixed hash
  seed.
- **Deep:** the 16 configurations come from `src/deep/` unchanged: 4 frozen embeddings × LSTM,
  LSTM with attention, attention block and transformer. Three things differ from the May 2026
  driver (`scripts/03_train_deep.py`):
  - Input length is the longest training locus, 72 tokens, so nothing is truncated (May: 30).
  - LSTM and LSTM-with-attention receive the zero padding *before* the genes (`fullpre`), so the
    recurrent state ends on the last gene. With trailing padding, the plain LSTM fell to about
    0.5 CV accuracy. The attention block and the transformer carry no position information and
    keep trailing padding (`full`).
  - Early stopping holds out 25% of each outer-training split, split once. The May 2026 driver
    passed the inner 75% to the same routine, which split it again.
- **Deep run time:** about 16 GPU-hours summed over folds. On an Apple M4 Max that was 3–3.5 h of
  wall-clock time, with the configs running as concurrent processes. GPU kernels are not
  bit-deterministic, so a rerun can differ slightly fold by fold.
- **Embeddings:** these are the six frozen models in `artifacts/embeddings/`, trained only on the
  unlabelled corpus. No training or test label reaches them. Some loci also occur, unlabelled, in
  that corpus (`results/data_facts.txt`).

## 3. Package the deployable model

```zsh
python3 scripts/dec2026/make_deploy_bundle.py     # artifacts/dec2026/final_model.pkl -> artifacts/final_model_v3.pkl
cp artifacts/final_model_v3.pkl spaces/subfinder/
pytest tests/verify_space_parity.py              # the web app and the CLI must agree
```

This refits nothing. The bundle carries the same pipeline and temperature, xz-compressed, plus
provenance keys. The script checks that the bundle reproduces the source model's test predictions.

## 4. Application: dbCAN-HGM

[`application/`](application/) runs the deployed model on the 117,185 dbCAN-HGM clusters without a substrate
(`data/HGM/`), picks the cutoff for trusting a prediction on the 5×5 CV held-out predictions, and builds the
site that shows every prediction. See its [README](application/README.md).

```bash
bash scripts/dec2026/application/run_all.sh
```
