# Application: the dbCAN-HGM clusters without a substrate

**Site: [vedpiyush93-stack.github.io/subFinder_May_Release](https://vedpiyush93-stack.github.io/subFinder_May_Release/)**
(opens in a browser, nothing to install)

dbCAN-HGM lists 121,883 CAZyme gene clusters (CGCs) from 6,031 human-gut genomes, and 4,640 of them have a
substrate. These scripts run the deployed December 2026 model (`artifacts/final_model_v3.pkl`) on 117,185 of
the rest and mark the predictions that pass a cutoff chosen on cross-validation. The site has two tabs:

- **Overview:** the cutoff, how often it was right in cross-validation and on the independent test set, and why
  far fewer dbCAN-HGM predictions pass it.
- **Browse clusters:** every CGC, with its genes, its prediction and probability, whether it passes and why
  not, its signature genes, its closest training PUL, and all 13 probabilities. You can search and filter, and
  export a CSV.

## The cutoff

A prediction passes when its CGC meets all three checks:

| Check | Why |
|---|---|
| **2 or more known genes**: genes whose annotation the model saw in training | the model can only read what it has seen |
| **p < 0.05**: the predicted substrate's yes-votes, out of 500 trees, against fair coin flips, ×13 substrates (the web server's p-value) | the 13 probabilities always sum to 1, so a high probability can come from a weak vote |
| **probability ≥ 0.7**: the temperature-scaled probability | below 0.7, predictions were right about half the time (CV 51%, test 57%) |

The thresholds were chosen on the 5×5 cross-validation held-out predictions, each scored with its own fold's
vocabulary and temperature. The independent test set is reported, not used to choose.

| | CV: pass | CV: right | Test: pass | Test: right | dbCAN-HGM: pass (85,220 file) |
|---|---:|---:|---:|---:|---:|
| Without the p-value | 82.7% | 94.1% | 82.6% | 95.3% | 28,042 |
| **All three checks (used)** | **72.0% ± 0.6** | **96.4% ± 0.4** | **71.7%** | **97.4%** | **15,076 (17.7%)** |
| Stricter: p < 10⁻⁵, probability ≥ 0.9 | 60.4% | 98.3% | 59.2% | 98.4% | 10,327 |

Of all 117,185 CGCs, 15,193 pass. Of the 31,965 GT-only CGCs (glycosyltransferases, sometimes a CBM, but no
GH, PL, CE or AA), 7,419 would pass without the p-value and 117 pass with it.

**Why fewer pass on dbCAN-HGM (17.7%) than on test (71.7%).** The test clusters look like the training data: as
far as we can tell, they are clusters dbCAN-HGM already gives a substrate, through a CGC family that contains a
characterised PUL. The clusters here are the ones it could not. Their annotated genes are less often known to
the model (64% vs 89% on test), 30% have fewer than 2 known genes (test 0.9%), and only 10% have a training PUL
with similarity ≥ 0.5 (test 72%). In every set the share that passes rises with similarity (below 0.25: CV 21%,
test 9%, dbCAN-HGM 5%; 0.75 or more: 97%, 91%, 89%).

**Signature genes.** For each prediction, the three genes whose removal lowers the predicted substrate's
probability most (leave one out, as on the web server). They come from the model. The curated literature table
(`spaces/subfinder/Literature_Data_fam_substrate_mapping.tsv`, CAZy families only) is the check: 92.7% of the
passing dbCAN-HGM predictions have a signature gene the table lists for that substrate (CV 78.0%, test 90.3%).
Accuracy is about the same with or without one (CV 96.3% vs 96.8%, test 97.5% vs 96.4%), so this is a sanity
check, not part of the cutoff.

## Run it

```bash
bash scripts/dec2026/application/run_all.sh        # about 20 min the first time; a rerun skips cached folds
bash scripts/dec2026/application/publish_pages.sh  # puts site/ on the gh-pages branch (GitHub Pages)
```

`run_all.sh` uses `$PYTHON` if set, otherwise `.venv/bin/python`, otherwise `python3`. In a fresh clone it first
runs the paper pipeline's `p05_calibrate.py` once, for each fold's temperature. A rerun reproduces every output
below byte for byte.

| Script | Does | Writes |
|---|---|---|
| `trust_features_cv.py` | refits the 25 CV fold models (it checks that each reproduces the saved tree votes) and records, for every held-out prediction, its probability (fold temperature), yes-votes and p-value, known genes (fold vocabulary), signature genes and whether it was right; the same for the test set with the deployed model | `trust_features_{cv,test}.csv.gz`; fold cache in `artifacts/dec2026/cache/trust/` |
| `trust_rule.py` | applies the cutoff to those rows and prints its record in CV and on test | `trust_rule.json` |
| `build_hgm_browser.py` | predicts every dbCAN-HGM CGC with the web server's own engine, computes the overview's numbers (`hgm_shift_argument.py`) and builds the page from `hgm_browser_template.html`; `--page-only` re-renders the page from the last run | `hgm_predictions.tsv.gz`, `hgm_summary.json`, `hgm_argument.json`, `site/` |
| `hgm_shift_argument.py` | the overview's numbers: how far each set is from training, the cutoff table, coverage by similarity, the literature check | (called by `build_hgm_browser.py`) |
| `publish_pages.sh` | commits `site/` to the `gh-pages` branch and pushes it, leaving the working tree and `main` alone | |

Outputs go to `artifacts/dec2026/application/`, and the page to `site/` (git-ignored: it is built, and served
from `gh-pages`).

Before writing anything, `build_hgm_browser.py` checks that:

- the 85,220 file is a subset of the 117,185 file;
- on 400 random gene lists, its batch predictions equal the web server engine's own output: probabilities,
  p-values, significance and signature genes;
- every test CGC passes or fails the cutoff through the engine exactly as in `trust_rule.py`, and each
  bucket's test accuracy matches;
- the page's signature genes are the engine's.

A CGC pasted into the [web server](https://huggingface.co/spaces/vpcfc/subfinder) gives the same probabilities
and p-values as the page.

## Inputs

| | |
|---|---|
| `data/HGM/` | the two dbCAN-HGM files: 117,185 CGCs, and the 85,220 without GT-only CGCs (see its README) |
| `data/Data_6_Dec/` | the training set (1,069 PULs) and the independent test set (3,203 CGCs) |
| `artifacts/final_model_v3.pkl` | the deployed model and its temperature |
| `artifacts/dec2026/predictions/cpu__ET500_log2/`, `oof_vote_fractions.npz` | the saved CV predictions and tree votes |
| `spaces/subfinder/` | the web server's engine and the curated literature table |

## `hgm_predictions.tsv.gz`

One row per CGC of the 117,185 file. The site's download link serves the same file.

| Column | |
|---|---|
| `cgc_name`, `cgc_family` | as in dbCAN-HGM (`cgc_family` is empty when the CGC is in no family) |
| `gt_only` | `yes` if the CGC is left out of the 85,220 file |
| `n_genes`, `known_genes` | genes in the CGC, and how many have an annotation the model saw in training |
| `prediction`, `probability`, `p_value`, `yes_votes_of_500` | the top substrate, its probability, its p-value, and its trees' yes-votes |
| `passes_cutoff`, `why_not` | `yes`/`no`, and the first check that fails |
| `similarity_to_closest_training_pul`, `closest_training_pul` | Jaccard similarity of known annotations to the nearest training PUL, and its ID |
| `runner_up`, `runner_up_probability` | the second substrate |
| `signature_genes`, `signature_genes_in_literature` | the top-3 signature genes, and those the literature table lists for the prediction |
| `gene_list` | the genes in order, as in the input |
| `prob_<substrate>`, `p_<substrate>` | all 13 probabilities and p-values |
