import numpy as np
import pandas as pd
import pytest

from fraud.config import Config, ZeroFraudZone


def make_table(n, seed, first_id=0):
    """Fake transactions with the competition's columns and a learnable fraud signal."""
    r = np.random.default_rng(seed)
    df = pd.DataFrame({
        "id": np.arange(first_id, first_id + n),
        "customer_age": r.integers(18, 80, n),
        "card_age_months": r.integers(1, 120, n),
        "amount_usd": r.lognormal(4, 1, n).round(2),
        "account_balance_usd": r.lognormal(8, 1, n).round(2),
        "hours_since_last_txn": r.exponential(12, n).round(2),
        "distance_from_home_km": r.exponential(30, n).round(2),
        "velocity_score": r.uniform(0, 100, n).round(2),
        "merchant_risk_score": r.uniform(0, 100, n).round(2),
        "txn_count_last_24h": r.integers(0, 15, n),
        "cvv_retry_count": r.integers(0, 4, n),
        "prior_disputes": r.integers(0, 3, n),
        "merchant_category": r.choice(["grocery", "travel", "electronics"], n),
        "card_type": r.choice(["credit", "debit"], n),
        "auth_method": r.choice(["pin", "otp", "none"], n),
        "channel": r.choice(["online", "pos"], n),
        "device_type": r.choice(["mobile", "desktop"], n),
    })
    for c in ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
              "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]:
        df[c] = r.random(n) < 0.2
    risk = df["merchant_risk_score"] / 25 + df["used_vpn"] * 1.5 + df["cvv_retry_count"] * 0.5
    df["is_fraud"] = ((r.random(n) < 1 / (1 + np.exp(5 - risk))) & (df["merchant_risk_score"] >= 12.8)).astype(int)
    return df


@pytest.fixture(scope="session")
def train():
    return make_table(3000, seed=0)


@pytest.fixture(scope="session")
def test():
    return make_table(1500, seed=1, first_id=3000).drop(columns="is_fraud")


@pytest.fixture
def data_dir(tmp_path, train, test):
    folder = tmp_path / "data"
    folder.mkdir()
    train.to_csv(folder / "train.csv", index=False)
    test.to_csv(folder / "test.csv", index=False)
    # reversed ids, to check that the submission follows the sample file
    test[["id"]].iloc[::-1].assign(is_fraud=0).to_csv(folder / "sample_submission.csv", index=False)
    return folder


@pytest.fixture
def cfg():
    return Config(experiment="t", models=["logreg"], params={"logreg": {"C": 0.1, "n_bins": 10}}, use_gpu=False,
                  feature_groups=["flags", "burst", "amount", "amt_cat", "freq", "inter", "num_as_cat"],
                  zero_fraud_zone=ZeroFraudZone("merchant_risk_score", 12.8))
