#!/bin/zsh
# Regenerate every table, figure and number of the Dec-2026 release from the committed
# predictions in artifacts/dec2026/, then re-derive the headline numbers independently (p09).
# Steps cache their work under artifacts/dec2026/cache and skip it on a rerun.
# Usage (from anywhere):  zsh scripts/dec2026/paper_pipeline/run_all.sh
# Python: $PY if set, else the repo's .venv, else python3 on PATH.
set -e
setopt PIPE_FAIL NO_BG_NICE
HERE=${0:A:h}
cd "$HERE"
ROOT=${HERE:h:h:h}
if [[ -z "$PY" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then PY="$ROOT/.venv/bin/python"; else PY=python3; fi
fi
export PYTHONWARNINGS=ignore
LOG="$ROOT/artifacts/dec2026/logs"; mkdir -p "$LOG"
for pre in data_facts shift_analysis; do        # data facts and the train/test shift, quoted by p07/p08
  echo "== $pre  $(date +%H:%M:%S)"
  "$PY" "../$pre.py" > "$LOG/$pre.log" 2>&1
done
for step in p04_benchmark p05_calibrate p06_oof_refit p07_figures p08_independent_test p08b_test_siggenes p09_verify_numbers; do
  echo "== $step  $(date +%H:%M:%S)"
  "$PY" "$step.py" 2>&1 | tee "$LOG/$step.log"
done
echo "== done  $(date +%H:%M:%S)"
