"""Target encoding of exact values and of their decimal digits."""

import pandas as pd
from sklearn.model_selection import StratifiedKFold

KEY_COLS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd",
            "velocity_score", "merchant_risk_score", "customer_age", "card_age_months"]
INNER_FOLDS = 5


def _keys(df):
    keys = {}
    for c in KEY_COLS:
        text = df[c].map(lambda v: f"{v:.2f}")
        keys[c + "_val"] = text             # the exact value
        keys[c + "_d1"] = text.str[-1]      # last decimal digit
        keys[c + "_d2"] = text.str[-2]      # first decimal digit
    return pd.DataFrame(keys)


def make_keys(train, test):
    """Text keys to encode. Keys with a single value in train carry nothing and are dropped."""
    keys = _keys(train)
    keys = keys.loc[:, keys.nunique() > 1]
    return keys, _keys(test)[keys.columns]


def te_map(keys_fit, y_fit, keys_apply, smooth):
    """Learn the smoothed fraud rate of every key value from (keys_fit, y_fit), apply it to keys_apply."""
    prior = y_fit.mean()
    out = {}
    for c in keys_fit.columns:
        g = pd.DataFrame({"k": keys_fit[c].values, "y": y_fit}).groupby("k")["y"].agg(["sum", "count"])
        rate = (g["sum"] + smooth * prior) / (g["count"] + smooth)
        out[c + "_te"] = keys_apply[c].map(rate).fillna(prior).values
    return pd.DataFrame(out, index=keys_apply.index)


def target_encode(keys, y, tr_idx, va_idx, keys_test, smooth, seed):
    """Encodings for one CV fold: training, validation and test rows."""
    keys_tr, y_tr = keys.iloc[tr_idx], y[tr_idx]
    # training rows: inner folds, so no row's encoding is computed from its own label
    inner = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=seed)
    parts = [te_map(keys_tr.iloc[a], y_tr[a], keys_tr.iloc[b], smooth) for a, b in inner.split(keys_tr, y_tr)]
    enc_tr = pd.concat(parts).loc[keys_tr.index]
    # validation and test rows: learned from all training rows of this fold
    enc_va = te_map(keys_tr, y_tr, keys.iloc[va_idx], smooth)
    enc_test = te_map(keys_tr, y_tr, keys_test, smooth)
    return enc_tr, enc_va, enc_test
