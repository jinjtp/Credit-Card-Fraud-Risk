"""Feature engineering and assembly of the model inputs."""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fraud.data import BOOLS, CATS, TARGET, to01
from fraud.encoding import make_keys

log = logging.getLogger(__name__)

FREQ_COLS = ["amount_usd", "hours_since_last_txn", "velocity_score", "merchant_risk_score", "account_balance_usd"]
SMALL_INT_COLS = ["txn_count_last_24h", "cvv_retry_count", "prior_disputes", "card_age_months", "customer_age"]


@dataclass
class Dataset:
    X: pd.DataFrame
    y: np.ndarray
    X_test: pd.DataFrame
    cat_cols: list
    keys: pd.DataFrame | None = None         # target-encoding keys, None if encoding is off
    keys_test: pd.DataFrame | None = None
    X_orig: pd.DataFrame | None = None       # extra training rows from the original dataset
    y_orig: np.ndarray | None = None


def build_features(train, test, groups):
    """Returns X, X_test and the categorical column names. Uses no labels."""
    full = pd.concat([train.drop(columns=[TARGET]), test], ignore_index=True)
    for c in BOOLS:
        full[c] = to01(full[c])
    cat_cols = list(CATS)

    if "flags" in groups:       # how many of the 6 risk flags are on
        full["risk_flag_count"] = full[BOOLS].sum(axis=1)
    if "burst" in groups:       # many transactions in a short time
        full["burst_rate"] = full["txn_count_last_24h"] / (full["hours_since_last_txn"] + 0.1)
    if "amount" in groups:      # size of the purchase relative to the balance
        full["amt_to_balance"] = full["amount_usd"] / (full["account_balance_usd"] + 1)
        full["log_amount"] = np.log1p(full["amount_usd"])
    if "amt_cat" in groups:     # unusual amount for this merchant category
        category_mean = full.groupby("merchant_category")["amount_usd"].transform("mean")
        full["amt_vs_cat_mean"] = full["amount_usd"] / category_mean
    if "freq" in groups:        # synthetic data repeats exact values; count how often each appears
        for c in FREQ_COLS:
            full[c + "_freq"] = full[c].map(full[c].value_counts())
    if "inter" in groups:
        full["cvv_x_velocity"] = full["cvv_retry_count"] * full["velocity_score"]
        full["risk_x_newmerchant"] = full["merchant_risk_score"] * full["is_new_merchant"]
    if "num_as_cat" in groups:  # treat small-integer columns as categories too
        for c in SMALL_INT_COLS:
            full[c + "_cat"] = full[c].astype(str)
            cat_cols.append(c + "_cat")

    for c in cat_cols:
        full[c] = full[c].astype(str).astype("category")
    features = [c for c in full.columns if c != "id"]
    X = full.iloc[:len(train)].reset_index(drop=True)[features].copy()
    X_test = full.iloc[len(train):].reset_index(drop=True)[features].copy()
    return X, X_test, cat_cols


def prepare(cfg, train, test, orig=None):
    n = len(train)
    source = train if orig is None else pd.concat([train, orig], ignore_index=True)
    X_all, X_test, cat_cols = build_features(source, test, cfg.feature_groups)
    data = Dataset(X=X_all.iloc[:n].reset_index(drop=True), y=train[TARGET].astype(int).values,
                   X_test=X_test, cat_cols=cat_cols)

    if orig is not None:        # the flag lets the model learn any difference between original and synthetic rows
        data.X_orig = X_all.iloc[n:].reset_index(drop=True)
        data.y_orig = orig[TARGET].astype(int).values
        data.X["is_original"] = 0
        data.X_orig["is_original"] = 1
        data.X_test["is_original"] = 0

    if cfg.target_encoding.enabled:
        data.keys, data.keys_test = make_keys(train, test)
        log.info("target-encoding keys: %d", data.keys.shape[1])
    log.info("%d features | categorical: %s", data.X.shape[1], cat_cols)
    return data
