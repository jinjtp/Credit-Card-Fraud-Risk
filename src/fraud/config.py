"""Experiment settings, loaded from a YAML file."""

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

MODELS = ("catboost", "lightgbm", "xgboost", "logreg")
TUNABLE = ("catboost", "lightgbm", "xgboost")
FEATURE_GROUPS = ("flags", "burst", "amount", "amt_cat", "freq", "inter", "num_as_cat")


@dataclass
class TargetEncoding:
    enabled: bool = True
    smooth: float = 20


@dataclass
class ZeroFraudZone:
    column: str
    below: float


@dataclass
class DataConfig:
    dir: str | None = None
    orig_file: str | None = None
    orig_rename: dict = field(default_factory=dict)


@dataclass
class Tuning:
    models: list = field(default_factory=list)
    trials: int = 30
    minutes: float = 60
    sample: float = 0.3
    learning_rate: float = 0.08


@dataclass
class Config:
    experiment: str
    models: list
    params: dict
    seed: int = 42
    n_folds: int = 5
    seeds: list = field(default_factory=lambda: [42])
    sample_frac: float = 1.0
    use_gpu: bool = True
    feature_groups: list = field(default_factory=list)
    target_encoding: TargetEncoding = field(default_factory=TargetEncoding)
    zero_fraud_zone: ZeroFraudZone | None = None
    data: DataConfig = field(default_factory=DataConfig)
    output_dir: str | None = None
    tuning: Tuning = field(default_factory=Tuning)

    def validate(self):
        """Catch mistakes now rather than an hour into training."""
        _check_names("models", self.models, MODELS)
        _check_names("tuning.models", self.tuning.models, TUNABLE)
        _check_names("feature_groups", self.feature_groups, FEATURE_GROUPS)
        if not self.models:
            raise ValueError("models is empty")
        if not self.seeds:
            raise ValueError("seeds is empty")
        missing = [m for m in [*self.models, *self.tuning.models] if m not in self.params]
        if missing:
            raise ValueError(f"params has no entry for {missing}")
        if not 0 < self.sample_frac <= 1:
            raise ValueError("sample_frac must be in (0, 1]")
        if self.data.orig_file and self.target_encoding.enabled:
            raise ValueError("target encoding does not support the original dataset: "
                             "set target_encoding.enabled to false or data.orig_file to null")
        return self

    def resolve_output_dir(self):
        if self.output_dir:
            out = Path(self.output_dir)
        elif Path("/kaggle/working").is_dir():
            out = Path("/kaggle/working")
        else:
            out = Path("outputs")
        out.mkdir(parents=True, exist_ok=True)
        return out


def load_config(path):
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    nested = {"target_encoding": TargetEncoding, "zero_fraud_zone": ZeroFraudZone,
              "data": DataConfig, "tuning": Tuning}
    for key, cls in nested.items():
        if raw.get(key) is not None:
            raw[key] = _build(cls, raw[key], key)
        elif key != "zero_fraud_zone":
            raw.pop(key, None)      # left out or null -> defaults
    return _build(Config, raw, "config")


def _build(cls, values, where):
    unknown = set(values) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"unknown setting in {where}: {sorted(unknown)}")
    return cls(**values)


def _check_names(where, names, allowed):
    unknown = [n for n in names if n not in allowed]
    if unknown:
        raise ValueError(f"{where}: unknown {unknown}, choose from {list(allowed)}")
