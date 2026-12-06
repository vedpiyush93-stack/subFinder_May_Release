"""The paper's 16 deep configs (4 frozen embeddings x LSTM / LSTMattn / JustAttn / Trans) on the
Dec-2026 data, written in the paper's artifact layout:

  artifacts/dec2026/predictions/<config>/r<seed>_f<fold>/{probs_test.npz, probs_train.npz, meta.json}
  artifacts/dec2026/independent_test/<config>.npz   (fit on all 1,069 -> 3,203 test CGCs)

Architectures, optimisers, batch sizes, early stopping and seeds come from src/deep/architectures.py
unchanged; the embeddings are the frozen corpus-only models in artifacts/embeddings/. Transporter IDs
are read at full depth (the paper's tok_comma_pipe). Three things differ from scripts/03_train_deep.py:
  * input length = the longest training locus (72 tokens); nothing is truncated
  * variant "fullpre" (used for LSTM and LSTMattn) puts the zero padding BEFORE the genes, so the
    recurrent state ends on the last gene; "full" (Trans, JustAttn) pads after, as in the paper
  * early stopping holds out 25% of each outer-training split once (train_dl's own split); the
    May-2026 driver passed the inner 75% to train_dl, which split it again
Usage:  python train_deep.py --archs LSTM --embs fasttext_cbow --variants fullpre:25
Resumable: finished folds are cached in artifacts/dec2026/results/cache/.
"""
import os, sys, json, time, re, argparse
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
from sklearn.model_selection import StratifiedKFold
from common import load, metrics, OUT, ART as _ART, reverse_locus, shuffle_domains
from src.embeddings.loader import load_word_vectors
from src.deep.architectures import DL_ARCHITECTURES, _set_keras_seed, train_dl

ap = argparse.ArgumentParser()
ap.add_argument("--variants", nargs="+", default=["full:25"],
                help="variant:nfolds, full:25 (Trans, JustAttn) or fullpre:25 (LSTM, LSTMattn)")
ap.add_argument("--archs", nargs="+", default=["LSTM", "LSTMattn", "JustAttn", "Trans"])
ap.add_argument("--embs", nargs="+", default=["fasttext_cbow", "fasttext_sg", "word2vec_cbow", "word2vec_sg"])
ap.add_argument("--device", default="auto")
ap.add_argument("--threads", type=int, default=0)
args = ap.parse_args()
args.tc = "full"   # transporter IDs at full depth for every deep model

import tensorflow as tf
if args.device == "cpu":
    tf.config.set_visible_devices([], "GPU")
if args.threads:
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
import keras

SHORT = {"fasttext_cbow": "ftCbow", "fasttext_sg": "ftSg", "word2vec_cbow": "w2vCbow", "word2vec_sg": "w2vSg"}
_SPLIT = re.compile(r"[,|]")
_TC = re.compile(r"^[0-9]+\.[A-Z](\.|$)")


def toks(s, canon=False):
    out = []
    for g in str(s).split(","):
        doms = [d for d in g.split("|") if d]
        if canon: doms = sorted(doms)
        for t in doms:
            out.append(".".join(t.split(".")[:3]) if (args.tc == "3" and _TC.match(t)) else t)
    return out


def tensor(strings, wv, L, canon, pre=False):
    """Zero-padded (n, L, d) tensor. pre=True puts the padding first, so a recurrent model
    reads the real genes last instead of ~60 zero steps after them."""
    out = np.zeros((len(strings), L, wv.vector_size), dtype=np.float32)
    for i, s in enumerate(strings):
        tk = toks(s, canon)[:L]
        off = L - len(tk) if pre else 0
        for j, t in enumerate(tk):
            try: out[i, off + j] = wv[t]
            except (KeyError, AttributeError): pass
    return out


X, y, Xt, yt, _, _ = load()
ART = _ART / "predictions"
classes = np.array(sorted(set(y))); yi = np.searchsorted(classes, y)
# Full length: the longest locus (in tokens) anywhere in train or test -- nothing is truncated.
L_FULL = max(len(toks(s)) for s in list(X) + list(Xt))
print(f"input length = {L_FULL} tokens (longest locus; no truncation)", flush=True)
# The paper's 5x5 RSKF outer folds (src/splits.py: seeds 42-46). Fold k<5 is the seed-42 split, so a
# 5-fold screen and a 25-fold run share their first five folds through the per-fold cache.
folds = []
for _s in [42, 43, 44, 45, 46]:
    folds += list(StratifiedKFold(5, shuffle=True, random_state=_s).split(X, y))
done = set()
log = OUT / "s4_deep.jsonl"
if log.exists():
    for l in open(log):
        r = json.loads(l); done.add((r["config"], r["variant"], r.get("n_folds", 5), r.get("tc", "3")))


def fit_predict(arch, wv, Xtr_s, ytr, Xte_s, variant):
    L = L_FULL
    assert variant in ("full", "fullpre"), f"unknown variant {variant}"
    canon = False
    pre = variant.endswith("pre")
    T = tensor(Xtr_s, wv, L, canon, pre)
    keras.backend.clear_session(); _set_keras_seed()
    m = DL_ARCHITECTURES[arch]((L, wv.vector_size), n_classes=len(classes))
    m, hist = train_dl(m, T, np.eye(len(classes))[ytr], arch, max_epochs=2000, verbose=0)
    pred = lambda S: m.predict(tensor(S, wv, L, canon, pre), verbose=0, batch_size=2048)
    return pred, len(hist["loss"])


for emb in args.embs:
    wv = load_word_vectors(emb)
    for arch in args.archs:
        cfg = f"{SHORT[emb]}__{arch}"
        for vspec in args.variants:
            variant, nf = (vspec.split(":") + ["25"])[:2]; nf = int(nf)
            if (cfg, variant, nf, args.tc) in done:
                print(f"skip {cfg} {variant} ({nf} folds): finished", flush=True); continue
            t0 = time.time(); cvm = []; eps = []
            fc = OUT / "cache" / (f"deep_{cfg}_{variant}.jsonl" if args.tc == "3" else f"deep_{cfg}_{variant}_tcfull.jsonl")
            fc.parent.mkdir(exist_ok=True)
            got = {json.loads(l)["fold"]: json.loads(l) for l in open(fc)} if fc.exists() else {}
            # Paper artifact layout (same as scripts/03_train_deep.py) so 04/05/07c can read it.
            adir = ART / (cfg if variant in ("full", "fullpre") else f"{cfg}__{variant}")
            for k, (tr, va) in enumerate(folds[:nf]):
                if k in got:
                    cvm.append(got[k]["m"]); eps.append(got[k]["ep"]); continue
                tf0 = time.time()
                P, ep = fit_predict(arch, wv, X[tr], yi[tr], X[va], variant)
                Pva = P(list(X[va])); wall = time.time() - tf0
                cvm.append(metrics(y[va], classes[Pva.argmax(1)])); eps.append(ep)
                od = adir / f"r{[42, 43, 44, 45, 46][k // 5]}_f{k % 5}"; od.mkdir(parents=True, exist_ok=True)
                np.savez(od / "probs_test.npz", probs=Pva.astype(np.float32), classes=np.array(classes, dtype=object), idx=va)
                np.savez(od / "probs_train.npz", probs=P(list(X[tr])).astype(np.float32), classes=np.array(classes, dtype=object), idx=tr)
                json.dump({"shorthand": cfg, "variant": variant, "tc": args.tc, "seed": [42, 43, 44, 45, 46][k // 5], "fold": k % 5,
                           "test_acc": cvm[-1]["acc"], "wall_sec": wall, "epochs": ep, "n_test": int(len(va)), "n_train": int(len(tr))},
                          open(od / "meta.json", "w"), indent=2)
                open(fc, "a").write(json.dumps({"fold": k, "m": cvm[-1], "ep": ep, "wall_sec": wall}) + "\n")
                print(f"  {cfg} {variant} fold {k+1}/{nf} acc={cvm[-1]['acc']:.4f} ({ep} epochs)", flush=True)
            P, ep = fit_predict(arch, wv, X, yi, Xt, variant)
            Pt = P(list(Xt)); pt = classes[Pt.argmax(1)]
            (ART.parent / "independent_test").mkdir(parents=True, exist_ok=True)
            np.savez(ART.parent / "independent_test" / f"{adir.name}.npz", probs=Pt.astype(np.float32),
                     classes=np.array(classes, dtype=object))
            tm = metrics(yt, pt)
            # Yuchen's check on the final model
            rng = np.random.default_rng(0)
            Pr = P([reverse_locus(s) for s in Xt]); Pd = P([shuffle_domains(s, rng) for s in Xt])
            inv = {"reverse_label_changed": int((classes[Pr.argmax(1)] != pt).sum()),
                   "domshuffle_label_changed": int((classes[Pd.argmax(1)] != pt).sum()),
                   "reverse_max_prob_diff": float(np.abs(Pr - Pt).max())}
            row = {"config": cfg, "variant": variant, "n_folds": nf, "tc": args.tc, "emb": emb, "arch": arch,
                   "cv_acc": float(np.mean([c["acc"] for c in cvm])), "cv_acc_sd": float(np.std([c["acc"] for c in cvm], ddof=1)),
                   "cv_macro_f1": float(np.mean([c["macro_f1"] for c in cvm])),
                   **{f"test_{k}": v for k, v in tm.items()}, "invariance": inv,
                   "epochs_cv": eps, "epochs_final": ep, "wall_min": (time.time() - t0) / 60}
            open(log, "a").write(json.dumps(row) + "\n")
            print(f"{cfg:20s} {variant:7s} [{nf} folds] CV acc={row['cv_acc']:.4f}±{row['cv_acc_sd']:.4f}  "
                  f"TEST acc={tm['acc']:.4f} mF1={tm['macro_f1']:.4f}  rev-changed={inv['reverse_label_changed']} "
                  f"dom-changed={inv['domshuffle_label_changed']}  ({row['wall_min']:.1f} min)", flush=True)
