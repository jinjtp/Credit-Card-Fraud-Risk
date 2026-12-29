import numpy as np
import pandas as pd

from fraud.data import to01
from fraud.encoding import make_keys, target_encode, te_map
from fraud.features import build_features, prepare


def test_to01_reads_all_spellings():
    assert to01(pd.Series(["True", "1.0", " yes ", 1, "False", "0", "no", 0])).tolist() == [1, 1, 1, 1, 0, 0, 0, 0]


def test_features_ignore_labels(cfg, train, test):
    flipped = train.assign(is_fraud=1 - train["is_fraud"])
    a, a_test, _ = build_features(train, test, cfg.feature_groups)
    b, b_test, _ = build_features(flipped, test, cfg.feature_groups)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(a_test, b_test)
    assert "is_fraud" not in a and "id" not in a
    assert (len(a), len(a_test)) == (len(train), len(test))


def test_te_map_smooths_and_falls_back_to_prior():
    fit, apply = pd.DataFrame({"k": ["a", "a", "b", "b"]}), pd.DataFrame({"k": ["a", "b", "new"]})
    enc = te_map(fit, np.array([1, 1, 0, 0]), apply, smooth=2)
    assert enc["k_te"].tolist() == [0.75, 0.25, 0.5]


def test_validation_labels_do_not_leak_into_encodings(train, test):
    keys, keys_test = make_keys(train, test)
    y = train["is_fraud"].values
    tr_idx, va_idx = np.arange(0, 2000), np.arange(2000, 3000)
    changed = y.copy()
    changed[va_idx] = 1 - changed[va_idx]
    before = target_encode(keys, y, tr_idx, va_idx, keys_test, 20, 42)
    after = target_encode(keys, changed, tr_idx, va_idx, keys_test, 20, 42)
    for a, b in zip(before, after):
        pd.testing.assert_frame_equal(a, b)


def test_training_rows_do_not_see_their_own_label(train, test):
    """A value that appears once has no other row to learn from, so it must get a fold average."""
    keys, keys_test = make_keys(train, test)
    y = train["is_fraud"].values
    idx = np.arange(len(train))
    enc = target_encode(keys, y, idx, idx[:10], keys_test, 20, 42)[0]
    once = ~keys["account_balance_usd_val"].duplicated(keep=False)
    assert once.sum() > 100
    assert enc.loc[once, "account_balance_usd_val_te"].nunique() <= 5      # one average per inner fold


def test_original_rows_are_kept_apart(cfg, train, test):
    cfg.target_encoding.enabled = False
    data = prepare(cfg, train, test, orig=train.head(100).assign(id=-1))
    assert (len(data.X), len(data.X_orig)) == (len(train), 100)
    assert data.X["is_original"].eq(0).all() and data.X_orig["is_original"].eq(1).all()
