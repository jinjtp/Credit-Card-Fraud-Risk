"""Finding and loading the competition files."""

import glob
import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

TARGET = "is_fraud"
CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOLS = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
         "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]


def to01(s):
    """True/False, 1/0, 1.0/0.0, yes/no -> 1/0"""
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes", "y", "t"]).astype(int)


def find_data_dir(configured=None):
    """The configured folder, else the first Kaggle input with train.csv and test.csv, else ./data."""
    if configured:
        candidates = [Path(configured)]
    else:
        candidates = [Path(p).parent for p in glob.glob("/kaggle/input/**/train.csv", recursive=True)]
        candidates.append(Path("data"))
    for folder in candidates:
        if (folder / "train.csv").exists() and (folder / "test.csv").exists():
            return folder
    raise FileNotFoundError(f"no train.csv and test.csv in: {', '.join(map(str, candidates))}")


def load_competition(cfg):
    """Returns train, test and the ids in the order the submission needs."""
    folder = find_data_dir(cfg.data.dir)
    train = pd.read_csv(folder / "train.csv")
    test = pd.read_csv(folder / "test.csv")
    sample_files = sorted(folder.glob("*sample_submission*.csv"))
    submission_ids = pd.read_csv(sample_files[0])["id"] if sample_files else test["id"]

    if cfg.sample_frac < 1:
        train = train.sample(frac=cfg.sample_frac, random_state=cfg.seed).reset_index(drop=True)

    log.info("data: %s", folder)
    log.info("train %s | test %s | fraud rate %.4f", train.shape, test.shape, train[TARGET].astype(int).mean())
    log.info("missing values: train %d, test %d", train.isna().sum().sum(), test.isna().sum().sum())
    return train, test, submission_ids


def load_original(cfg, train):
    """The dataset the synthetic data was generated from, with the same columns as train. None if not set."""
    if not cfg.data.orig_file:
        return None
    orig = pd.read_csv(cfg.data.orig_file).rename(columns=cfg.data.orig_rename)
    missing = [c for c in train.columns if c not in orig.columns and c != "id"]
    if missing:
        raise ValueError(f"original data lacks {missing}: add them to data.orig_rename")
    log.info("extra columns (dropped): %s", [c for c in orig.columns if c not in train.columns])

    orig["id"] = -1
    orig = orig[train.columns].dropna(subset=[TARGET]).reset_index(drop=True)
    for c in BOOLS + [TARGET]:
        log.info("%-30s raw values: %s", c, list(orig[c].astype(str).unique()[:6]))
        orig[c] = to01(orig[c])
    for c in CATS:
        unknown = set(orig[c].astype(str)) - set(train[c].astype(str))
        if unknown:
            log.warning("%s: values not in train -> %s", c, unknown)
    if cfg.sample_frac < 1:
        orig = orig.sample(frac=cfg.sample_frac, random_state=cfg.seed).reset_index(drop=True)
    log.info("original rows %d | fraud rate %.4f", len(orig), orig[TARGET].mean())
    return orig
