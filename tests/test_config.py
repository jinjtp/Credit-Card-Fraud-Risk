from pathlib import Path

import pytest

from fraud.config import load_config

DEFAULT = Path(__file__).parents[1] / "configs" / "te.yaml"


def test_default_config_is_valid():
    cfg = load_config(DEFAULT).validate()
    assert cfg.models == ["lightgbm", "xgboost"]
    assert cfg.zero_fraud_zone.below == 12.8


def test_misspelled_setting_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(DEFAULT.read_text(encoding="utf-8").replace("n_folds:", "n_fold:"), encoding="utf-8")
    with pytest.raises(ValueError, match="n_fold"):
        load_config(path)


def test_unknown_model_is_rejected(cfg):
    cfg.models = ["xgbost"]
    with pytest.raises(ValueError, match="xgbost"):
        cfg.validate()


def test_original_data_needs_target_encoding_off(cfg):
    cfg.data.orig_file = "orig.csv"
    with pytest.raises(ValueError, match="target encoding"):
        cfg.validate()
    cfg.target_encoding.enabled = False
    cfg.validate()
