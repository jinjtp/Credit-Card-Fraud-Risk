"""Cross-validated training. Saves out-of-fold and test predictions and logs the score."""

import logging
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from fraud.encoding import target_encode
from fraud.models import fit_model

log = logging.getLogger(__name__)


def prediction_paths(out_dir, member):
    """Files of one trained model. A member is '<experiment>_<model>', such as te_xgboost."""
    return out_dir / f"oof_{member}.npy", out_dir / f"test_{member}.npy"


def fold_inputs(cfg, data, tr_idx, va_idx):
    """Model inputs for one fold. Anything learned from labels uses this fold's training rows only."""
    X_tr, y_tr = data.X.iloc[tr_idx], data.y[tr_idx]
    X_va, X_te = data.X.iloc[va_idx], data.X_test
    if data.keys is not None:
        enc_tr, enc_va, enc_te = target_encode(data.keys, data.y, tr_idx, va_idx, data.keys_test,
                                               cfg.target_encoding.smooth, cfg.seed)
        X_tr = pd.concat([X_tr, enc_tr], axis=1)
        X_va = pd.concat([X_va, enc_va], axis=1)
        X_te = pd.concat([X_te, enc_te], axis=1)
    if data.X_orig is not None:     # original rows join the TRAINING part only
        X_tr = pd.concat([X_tr, data.X_orig], ignore_index=True)
        y_tr = np.r_[y_tr, data.y_orig]
    return X_tr, y_tr, X_va, X_te


def train_model(cfg, data, kind, out_dir, tuned=False):
    """Train one model on every fold, averaging over seeds. Returns the out-of-fold AUC."""
    params = cfg.params[kind]
    seeds = [cfg.seed] if kind == "logreg" else cfg.seeds       # logreg doesn't depend on the seed
    log.info("--- %s | params %s", kind, params)

    oof, pred_test = np.zeros(len(data.X)), np.zeros(len(data.X_test))
    fold_scores, start = [], time.time()
    folds = StratifiedKFold(cfg.n_folds, shuffle=True, random_state=cfg.seed).split(data.X, data.y)
    for k, (tr_idx, va_idx) in enumerate(folds):
        X_tr, y_tr, X_va, X_te = fold_inputs(cfg, data, tr_idx, va_idx)
        p_va, p_te = 0, 0
        for seed in seeds:
            predict = fit_model(kind, params, X_tr, y_tr, X_va, data.y[va_idx], cat_cols=data.cat_cols,
                                seed=seed, use_gpu=cfg.use_gpu, verbose=1000)
            p_va = p_va + predict(X_va) / len(seeds)
            p_te = p_te + predict(X_te) / len(seeds)
        oof[va_idx] = p_va
        pred_test += p_te / cfg.n_folds
        fold_scores.append(roc_auc_score(data.y[va_idx], p_va))
        log.info("  [%s] fold %d: AUC %.5f", kind, k, fold_scores[-1])

    score, spread = roc_auc_score(data.y, oof), np.std(fold_scores)
    log.info("==> %s: OOF AUC %.5f (fold std %.5f) in %.1f min", kind, score, spread, (time.time() - start) / 60)

    oof_path, test_path = prediction_paths(out_dir, f"{cfg.experiment}_{kind}")
    np.save(oof_path, oof)
    np.save(test_path, pred_test)
    _log_experiment(cfg, kind, score, spread, tuned, out_dir / "experiment_log.csv")
    return score


def _log_experiment(cfg, kind, score, spread, tuned, path):
    features = "+".join(cfg.feature_groups) or "base"
    if cfg.data.orig_file:
        features += "+orig"
    if tuned:
        features += "+tuned"
    if len(cfg.seeds) > 1:
        features += f"+seeds{len(cfg.seeds)}"
    row = pd.DataFrame([{"time": pd.Timestamp.now().strftime("%m-%d %H:%M"), "experiment": cfg.experiment,
                         "model": kind, "features": features, "sample_frac": cfg.sample_frac,
                         "oof_auc": round(score, 5), "fold_std": round(spread, 5), "public_lb": ""}])
    row.to_csv(path, mode="a", header=not path.exists(), index=False)
