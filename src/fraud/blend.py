"""Rank blend, zero-fraud rule and submission file.

AUC only cares about order, so predictions are converted to ranks (0-1) before averaging.
The weights are chosen on the out-of-fold predictions, never on the leaderboard.
"""

import itertools
import logging

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from fraud.data import TARGET
from fraud.train import prediction_paths

log = logging.getLogger(__name__)


def rank(p):
    return rankdata(p) / len(p)


def weighted(preds, weights):
    return sum(w * p for w, p in zip(weights, preds))


def best_weights(y, oof_ranks, step=0.05):
    """Try every combination of weights that sums to 1. Returns the best weights and their AUC."""
    best_w, best_auc = None, -1
    for w in itertools.product(np.arange(0, 1.0001, step), repeat=len(oof_ranks)):
        if abs(sum(w) - 1) > 1e-9:
            continue
        auc = roc_auc_score(y, weighted(oof_ranks, w))
        if auc > best_auc:
            best_w, best_auc = w, auc
    return best_w, best_auc


def load_member(out_dir, member, n_train, n_test):
    oof_path, test_path = prediction_paths(out_dir, member)
    if not (oof_path.exists() and test_path.exists()):
        raise FileNotFoundError(f"no saved predictions for {member} in {out_dir}: train it first")
    oof, test = np.load(oof_path), np.load(test_path)
    if len(oof) != n_train or len(test) != n_test:
        raise ValueError(f"{member} has {len(oof)}/{len(test)} predictions but the data has {n_train}/{n_test} "
                         "train/test rows. Was it trained with another sample_frac?")
    return oof, test


def blend_and_submit(cfg, train, test, submission_ids, out_dir, members=None):
    """Blend saved predictions (by default, this experiment's models) and write submission.csv."""
    members = members or [f"{cfg.experiment}_{kind}" for kind in cfg.models]
    y = train[TARGET].astype(int).values

    oof_ranks, test_ranks = [], []
    for member in members:
        oof, pred = load_member(out_dir, member, len(train), len(test))
        log.info("%-20s OOF AUC %.5f", member, roc_auc_score(y, oof))
        oof_ranks.append(rank(oof))
        test_ranks.append(rank(pred))

    w, auc = best_weights(y, oof_ranks)
    log.info("best weights %s -> blend OOF AUC %.5f", {m: round(float(x), 2) for m, x in zip(members, w)}, auc)
    final = weighted(test_ranks, w)

    if cfg.zero_fraud_zone:
        final = apply_zone(cfg.zero_fraud_zone, train, test, y, weighted(oof_ranks, w), final)
    if cfg.sample_frac < 1:
        log.warning("trained on a sample. Do not submit this file; set sample_frac to 1.0")
    return write_submission(test["id"], final, submission_ids, out_dir / "submission.csv")


def apply_zone(zone, train, test, y, oof, final):
    """Put test rows from the zone without fraud at the very bottom."""
    in_train = (train[zone.column] < zone.below).values
    in_test = (test[zone.column] < zone.below).values
    frauds = y[in_train].sum()
    log.info("zone %s < %g: train %d rows (fraud: %d) | test %d rows",
             zone.column, zone.below, in_train.sum(), frauds, in_test.sum())
    log.info("blend OOF %.5f -> with zone rule %.5f", roc_auc_score(y, oof), roc_auc_score(y, np.where(in_train, 0, oof)))
    if frauds:
        log.warning("the zone contains fraud in train, so the rule may hurt")
    return np.where(in_test, 0.0, final)


def write_submission(test_ids, pred, submission_ids, path):
    """Write the file in the id order of the sample submission, after checking it."""
    sub = pd.DataFrame({"id": np.asarray(test_ids), TARGET: pred})
    sub = pd.DataFrame({"id": np.asarray(submission_ids)}).merge(sub, on="id", how="left")
    if len(sub) != len(submission_ids):
        raise ValueError("row count does not match the sample submission")
    if sub[TARGET].isna().any():
        raise ValueError("some ids got no prediction")
    if not sub[TARGET].between(0, 1).all():
        raise ValueError("predictions must be in [0, 1]")
    if sub[TARGET].nunique() <= 1000:
        raise ValueError("too few distinct predictions; were labels used instead of probabilities?")
    sub.to_csv(path, index=False)
    log.info("saved %s %s", path, sub.shape)
    return sub
