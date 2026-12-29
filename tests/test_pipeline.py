import numpy as np
import pandas as pd
import pytest
import yaml

from fraud.blend import best_weights, rank, write_submission
from fraud.cli import main


@pytest.fixture
def config_file(tmp_path):
    path = tmp_path / "small.yaml"
    path.write_text(yaml.safe_dump({
        "experiment": "small", "models": ["logreg"], "n_folds": 3, "use_gpu": False,
        "feature_groups": ["flags", "amount"], "params": {"logreg": {"C": 0.1, "n_bins": 10}},
        "zero_fraud_zone": {"column": "merchant_risk_score", "below": 12.8},
    }))
    return path


def test_run_writes_a_valid_submission(tmp_path, data_dir, config_file, test):
    out = tmp_path / "out"
    main(["run", "--config", str(config_file), "--data-dir", str(data_dir), "--output-dir", str(out)])

    sub = pd.read_csv(out / "submission.csv")
    assert sub["id"].tolist() == test["id"].tolist()[::-1]      # order of the sample file
    by_id = sub.set_index("id")["is_fraud"]
    assert by_id[test.loc[test["merchant_risk_score"] < 12.8, "id"]].eq(0).all()

    log = pd.read_csv(out / "experiment_log.csv")
    assert log.loc[0, "oof_auc"] > 0.7                          # the fake data has a real signal


def test_blend_reuses_saved_predictions(tmp_path, data_dir, config_file):
    common = ["--config", str(config_file), "--data-dir", str(data_dir), "--output-dir", str(tmp_path / "out")]
    main(["run", *common])
    first = (tmp_path / "out" / "submission.csv").read_bytes()
    main(["blend", *common, "--members", "small_logreg"])
    assert (tmp_path / "out" / "submission.csv").read_bytes() == first
    with pytest.raises(ValueError, match="sample_frac"):
        main(["blend", *common, "--sample-frac", "0.5"])


def test_blend_prefers_the_better_model():
    r = np.random.default_rng(0)
    y = r.integers(0, 2, 2000)
    weights, auc = best_weights(y, [rank(y + r.random(2000) * 0.5), rank(r.random(2000))])
    assert auc == 1.0 and weights[0] > weights[1]


@pytest.mark.parametrize("pred, message", [
    (np.linspace(0, 2, 1500), r"\[0, 1\]"),
    (np.arange(1500) % 2, "distinct"),
])
def test_bad_submissions_are_refused(tmp_path, pred, message):
    ids = pd.Series(range(1500))
    with pytest.raises(ValueError, match=message):
        write_submission(ids, pred, ids, tmp_path / "s.csv")
    with pytest.raises(ValueError, match="no prediction"):
        write_submission(ids[:-1], np.linspace(0, 1, 1499), ids, tmp_path / "s.csv")
