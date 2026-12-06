"""Shared settings for regenerating the paper's tables, figures and numbers on the Dec-6 data.

Every script in this folder imports this module, so the data, the artifact root, the output
root and the deployed configuration are decided in exactly one place.

    inputs   artifacts/dec2026/artifacts/predictions/<config>/r<seed>_f<fold>/{probs_test.npz, meta.json}
             artifacts/dec2026/artifacts/independent_test/<config>.npz
    outputs  artifacts/dec2026/{Fig, generated, tables, ablation, cache}/ and *.csv

Environment overrides (all optional):
    PP_ART       artifact root            (default artifacts/dec2026/artifacts)
    PP_OUT       output root              (default artifacts/dec2026)
    PP_DEPLOYED  force the deployed config (default: rank 1 of paper_out/leaderboard.csv)
    PP_JOBS      worker processes, capped at 8
"""
from __future__ import annotations
import os, sys, math
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
DEC6 = HERE.parent
ROOT = DEC6.parents[1]
sys.path.insert(0, str(ROOT))
# joblib's worker processes start fresh interpreters: let them import this module and src/
os.environ["PYTHONPATH"] = os.pathsep.join([str(HERE), str(ROOT)] +
                                           [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])

from src.preprocessing.tokenizers import tok_cpu, tok_cpu_v2, tok_comma_pipe  # noqa: E402
from src.lit_validation.alias_map import SUBSTRATE_ALIAS                      # noqa: E402

TRAIN_TSV = ROOT / "data/Data_6_Dec/training_1069PULiPUL.tsv"
TEST_TSV = ROOT / "data/Data_6_Dec/independent_test_3203CGCs_singleSubstrate.tsv"
LIT_TSV = ROOT / "data/Literature_Data_fam_substrate_mapping.tsv"
CORPUS = ROOT / "data/unsupervised_corpus.txt.gz"
SHIFT_TXT = ROOT / "artifacts/dec2026/results/s7_shift_analysis.txt"

ART = Path(os.environ.get("PP_ART", ROOT / "artifacts/dec2026"))
PRED, ITEST = ART / "predictions", ART / "independent_test"
OUT = Path(os.environ.get("PP_OUT", ROOT / "artifacts/dec2026"))
FIG, GEN, TAB, ABL, CACHE = OUT / "Fig", OUT / "generated", OUT / "tables", OUT / "ablation", OUT / "cache"
for _d in (OUT, FIG, GEN, TAB, ABL, CACHE):
    _d.mkdir(parents=True, exist_ok=True)

REPS = (42, 43, 44, 45, 46)          # the paper's 5x5 repeated stratified k-fold
NFOLD = 5
NTRIALS = len(REPS) * NFOLD
MODEL_SEED = 42
N_JOBS = max(1, min(8, int(os.environ.get("PP_JOBS", "8"))))
NTREE = 500
ALPHA = 0.05
MIN_INFORM = 2                       # evidence guard: at least 2 readable, non-null genes
FALLBACK_DEPLOYED = "cpu__ET500_log2"

# The 26 configurations of the paper's benchmark (10 shallow + 16 deep).
SHALLOW = ["cpuV2__ET500_log2", "cpu__ET500_log2", "cv__BRF100", "ftCbow_MM__ET500_sqrt",
           "ftCbow__BRF100", "ftSg__BRF100", "w2vCbow__BRF100", "w2vSg__BRF100",
           "d2vDm__BRF100", "d2vDbow__BRF100"]
DEEP = [f"{e}__{a}" for e in ("ftCbow", "ftSg", "w2vCbow", "w2vSg")
        for a in ("LSTM", "LSTMattn", "JustAttn", "Trans")]
PAPER_CONFIGS = SHALLOW + DEEP

# Which tokenizer each bag-of-tokens featurizer uses. TC is read at full depth everywhere
# except cpuV2, whose 3-level transporter truncation is what defines it.
TOKENIZER_OF = {"cpu": tok_cpu, "cpuV2": tok_cpu_v2, "cv": tok_comma_pipe}
TOKENIZER_NAME = {"cpu": "tok_cpu", "cpuV2": "tok_cpu_v2", "cv": "tok_comma_pipe"}

# The curated table's alias map covers the paper's 12 classes. Fucoidan is new in this
# training set and the curated table lists it under exactly that name (GH107, GH168).
ALIAS = dict(SUBSTRATE_ALIAS)
ALIAS.setdefault("fucoidan", ["fucoidan"])

NUMWORD = {10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen"}


def load_train():
    df = pd.read_csv(TRAIN_TSV, sep="\t")
    return df["seq"].fillna("").astype(str).values, df["substrate"].astype(str).values


def load_test():
    df = pd.read_csv(TEST_TSV, sep="\t")
    return df["seq"].fillna("").astype(str).values, df["substrate"].astype(str).values


def outer_splits(X, y):
    """(seed, fold, tr, te) for the paper's 5x5 RSKF -- identical to src.splits.rskf_splits."""
    from sklearn.model_selection import StratifiedKFold
    for s in REPS:
        for f, (tr, te) in enumerate(StratifiedKFold(NFOLD, shuffle=True, random_state=s).split(X, y)):
            yield s, f, tr, te


def featurizer(config):
    return config.split("__")[0]


def is_refittable(config):
    """Bag-of-tokens configs whose fold models this pipeline can rebuild from the strings."""
    f, c = config.split("__", 1)
    return f in TOKENIZER_OF and c in ("ET500_log2", "ET500_sqrt", "BRF100")


def tokenizer(config):
    return TOKENIZER_OF[featurizer(config)]


def make_pipe(config, n_jobs=1, seed=MODEL_SEED):
    """Fresh CountVectorizer -> OvR classifier, with the step names (cv, vr) that
    src.ablation and the figure builder expect. Hyperparameters are identical to
    the pipeline that produced the saved fold predictions, which produced the saved fold predictions."""
    from sklearn.pipeline import Pipeline
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.ensemble import ExtraTreesClassifier
    f, c = config.split("__", 1)
    cv = CountVectorizer(tokenizer=TOKENIZER_OF[f], lowercase=False, token_pattern=None)
    if c.startswith("ET500"):
        base = ExtraTreesClassifier(n_estimators=NTREE, max_features=c.split("_")[1], min_samples_leaf=1,
                                    class_weight="balanced", bootstrap=False, random_state=seed, n_jobs=n_jobs)
    elif c == "BRF100":
        from imblearn.ensemble import BalancedRandomForestClassifier
        base = BalancedRandomForestClassifier(n_estimators=100, sampling_strategy="auto", replacement=False,
                                              bootstrap=True, class_weight="balanced", random_state=seed,
                                              n_jobs=n_jobs)
    else:
        raise KeyError(config)
    return Pipeline([("cv", cv), ("vr", OneVsRestClassifier(base))])


def votes(pipe, Xs):
    """Per-substrate yes-vote fractions (each binary forest's P(yes)), before the OvR
    normalisation -- what the binomial p-values are computed from."""
    Z = pipe.named_steps["cv"].transform(Xs)
    return np.column_stack([e.predict_proba(Z)[:, 1] for e in pipe.named_steps["vr"].estimators_])


def vote_pvalues(V, ntree=NTREE):
    from scipy.stats import binom
    return binom.sf(np.rint(V * ntree).astype(int) - 1, ntree, 0.5)


def set_n_jobs(pipe, n):
    for e in pipe.named_steps["vr"].estimators_:
        e.n_jobs = n
    return pipe


def canon():
    from src.lit_validation.canon import build_canon
    return build_canon(LIT_TSV, ALIAS)


def norm_threshold(K, alpha=ALPHA):
    """The normalised-probability cut the paper's older Dirichlet test used: under a flat
    Dirichlet over K substrates one share exceeds t with probability (1-t)^(K-1); solving
    for a Bonferroni-corrected alpha/K gives t. K=12 -> 0.392401, the constant in 07c."""
    return 1.0 - (alpha / K) ** (1.0 / (K - 1))


def deployed(verbose=True):
    """Rank 1 of the 5x5 leaderboard among configurations with all 25 trials, if this
    pipeline can rebuild its fold models; else the fallback."""
    if os.environ.get("PP_DEPLOYED"):
        return os.environ["PP_DEPLOYED"]
    lb = OUT / "leaderboard.csv"
    if lb.exists():
        d = pd.read_csv(lb)
        d = d[d.n_trials == NTRIALS].sort_values("mean_acc", ascending=False)
        if len(d):
            top = d.iloc[0].shorthand
            if is_refittable(top):
                return top
            if verbose:
                print(f"[cfg] WARNING rank-1 config {top} is not a bag-of-tokens model; "
                      f"this pipeline cannot rebuild its votes. Using {FALLBACK_DEPLOYED}.")
    return FALLBACK_DEPLOYED


def texnum(n):
    return f"{int(n):,}".replace(",", "{,}")


def write_macros(path, macros, source):
    path.write_text(f"% Generated by scripts/dec2026/paper_pipeline/{source}. Do not edit.\n" +
                    "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items())))
