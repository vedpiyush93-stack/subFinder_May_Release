#!/usr/bin/env bash
# Rebuild the dbCAN-HGM application from the committed data and predictions:
#   1. trust_features_cv.py   held-out evidence for every CV prediction (25 fold refits, cached per fold)
#   2. trust_rule.py          the cutoff's record in CV and on test  -> trust_rule.json
#   3. build_hgm_browser.py   every HGM prediction, the overview numbers and the site  -> site/
# Run from anywhere:  bash scripts/dec2026/application/run_all.sh     (then publish_pages.sh to put site/ online)
# Uses .venv/bin/python when it exists; set PYTHON to override.
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [[ -n "${PYTHON:-}" ]]; then PY=$PYTHON; elif [[ -x .venv/bin/python ]]; then PY=.venv/bin/python; else PY=python3; fi
[[ $PY == */* && $PY != /* ]] && PY="$PWD/$PY"         # absolute, so it survives the cd below
export PYTHONWARNINGS=ignore
# step 1 needs each fold's temperature, which the paper pipeline's p05 caches (git-ignored); rebuild it in a fresh clone
if [[ ! -d artifacts/dec2026/cache/cal/cpu__ET500_log2 ]]; then
  echo "== p05_calibrate (fold temperatures, first run only)"
  (cd scripts/dec2026/paper_pipeline && "$PY" p05_calibrate.py)
fi
for step in trust_features_cv trust_rule build_hgm_browser; do
  echo "== $step  $(date +%H:%M:%S)"
  "$PY" "scripts/dec2026/application/$step.py"
done
echo "done: open site/index.html"
