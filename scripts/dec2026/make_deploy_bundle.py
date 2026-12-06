#!/usr/bin/env python3
"""Package the Dec-2026 calibrated model as the deployable bundle artifacts/final_model_v3.pkl.

Input : artifacts/dec2026/final_model.pkl   written by paper_pipeline/p05_calibrate.py
Output: artifacts/final_model_v3.pkl         read by scripts/06_inference.py and the web app
        (a byte-identical copy is shipped as spaces/subfinder/final_model_v3.pkl)

Nothing is refitted. The bundle carries the same pipeline and temperature, the keys the app
and CLI read (pipeline, T, classes) and provenance keys (tokenizer, CV and test metrics).
The one change is predict-time parallelism (n_jobs=-1), which affects speed, not any number.

    python3 scripts/dec2026/make_deploy_bundle.py
"""
import sys, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import joblib, numpy as np, pandas as pd

A = ROOT / "artifacts" / "dec2026"
src = A / "final_model.pkl"
out = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "artifacts" / "final_model_v3.pkl"
b = joblib.load(src)
assert b["config"] == "cpu__ET500_log2"
cv = b["pipeline"].named_steps["cv"]
assert cv.tokenizer.__module__ == "src.preprocessing.tokenizers" and cv.tokenizer.__name__ == "tok_cpu"
assert [str(c) for c in b["pipeline"].named_steps["vr"].classes_] == [str(c) for c in b["classes"]]

b["pipeline"].named_steps["vr"].estimator.n_jobs = -1
for e in b["pipeline"].named_steps["vr"].estimators_:
    e.n_jobs = -1

lb = pd.read_csv(A / "leaderboard_test.csv").set_index("shorthand").loc[b["config"]]
bundle = {
    "pipeline": b["pipeline"],
    "T": float(b["T"]),
    "classes": [str(c) for c in b["classes"]],
    "config": b["config"],
    "tokenizer": "tok_cpu",
    "trained_on": b["trained_on"],
    "calibration_method": b["calibration_method"],
    "metrics_5x5_rskf": {"mean": float(lb.mean_acc), "std": float(lb.std_acc), "n": int(lb.n_trials)},
    "independent_test": {"file": "independent_test_3203CGCs_singleSubstrate.tsv", "n": 3203,
                         "accuracy": float(lb.test_acc), "macro_f1": float(lb.test_macro_f1)},
    "source": "artifacts/dec2026/final_model.pkl (p05_calibrate.py), xz-compressed",
}
joblib.dump(bundle, out, compress=("xz", 6))

# the packaged bundle must predict what the source does (n_jobs=-1 only reorders float sums)
te = pd.read_csv(ROOT / "data/Data_6_Dec/independent_test_3203CGCs_singleSubstrate.tsv", sep="\t")
Xt = te.seq.fillna("").astype(str).values
d = np.abs(joblib.load(out)["pipeline"].predict_proba(Xt) - b["pipeline"].predict_proba(Xt)).max()
assert d < 1e-12, f"packaged bundle differs from the source by {d}"
print(f"wrote {out}  {out.stat().st_size / 1e6:.1f} MB  "
      f"sha256 {hashlib.sha256(out.read_bytes()).hexdigest()[:16]}  (test predictions agree to {d:.0e})")
