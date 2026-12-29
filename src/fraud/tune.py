"""Hyperparameter search with Optuna."""

import logging

import numpy as np
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from fraud.models import fit_model

log = logging.getLogger(__name__)

SPACES = {
    "catboost": lambda t: dict(
        depth=t.suggest_int("depth", 2, 10),
        l2_leaf_reg=t.suggest_float("l2_leaf_reg", 4, 255, log=True),
        random_strength=t.suggest_float("random_strength", 0.1, 10, log=True),
        bagging_temperature=t.suggest_float("bagging_temperature", 0, 3)),
    "lightgbm": lambda t: dict(
        num_leaves=t.suggest_int("num_leaves", 15, 255, log=True),
        min_child_samples=t.suggest_int("min_child_samples", 20, 500, log=True),
        subsample=t.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=t.suggest_float("colsample_bytree", 0.3, 1.0),
        reg_lambda=t.suggest_float("reg_lambda", 1e-3, 30, log=True),
        reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True)),
    "xgboost": lambda t: dict(
        max_depth=t.suggest_int("max_depth", 1, 10),
        min_child_weight=t.suggest_float("min_child_weight", 1, 100, log=True),
        subsample=t.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=t.suggest_float("colsample_bytree", 0.3, 1.0),
        reg_lambda=t.suggest_float("reg_lambda", 1e-3, 30, log=True),
        reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True),
        gamma=t.suggest_float("gamma", 0, 5)),
}
NOT_TUNED = ("learning_rate", "subsample_freq")


def tune_models(cfg, data, out_dir):
    """Tune every model in cfg.tuning.models, update cfg.params and save the best values.

    The search sees the plain features only, without the target encodings used in training.
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    idx = np.random.RandomState(cfg.seed).choice(len(data.X), int(cfg.tuning.sample * len(data.X)), replace=False)
    X, y = data.X.iloc[idx].reset_index(drop=True), data.y[idx]
    folds = list(StratifiedKFold(3, shuffle=True, random_state=cfg.seed).split(X, y))

    for kind in cfg.tuning.models:
        better = _tune_one(optuna, cfg, kind, X, y, folds, data.cat_cols)
        cfg.params[kind] = {**cfg.params[kind], **better}

    path = out_dir / f"tuned_params_{cfg.experiment}.yaml"
    path.write_text(yaml.safe_dump({k: cfg.params[k] for k in cfg.tuning.models}, sort_keys=False), encoding="utf-8")
    log.info("parameters saved to %s", path)


def _tune_one(optuna, cfg, kind, X, y, folds, cat_cols):
    """Returns the improved parameters, or an empty dict if the current ones are still best."""
    current = cfg.params[kind]

    def objective(trial):
        params = {**current, **SPACES[kind](trial), "learning_rate": cfg.tuning.learning_rate}
        scores = []
        for tr_idx, va_idx in folds:
            predict = fit_model(kind, params, X.iloc[tr_idx], y[tr_idx], X.iloc[va_idx], y[va_idx],
                                cat_cols=cat_cols, seed=cfg.seed, use_gpu=cfg.use_gpu, max_iter=5000, patience=100)
            scores.append(roc_auc_score(y[va_idx], predict(X.iloc[va_idx])))
        return float(np.mean(scores))

    log.info("--- tuning %s (%d trials or %g min) ---", kind, cfg.tuning.trials, cfg.tuning.minutes)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg.seed))
    study.enqueue_trial({k: v for k, v in current.items() if k not in NOT_TUNED})   # trial 0 = current parameters
    study.optimize(objective, n_trials=cfg.tuning.trials, timeout=cfg.tuning.minutes * 60, show_progress_bar=True)

    before = study.trials[0].value
    log.info("%s: current params %.5f -> best %.5f (%d trials)", kind, before, study.best_value, len(study.trials))
    if study.best_value <= before:
        log.info("  no improvement, keeping the current parameters")
        return {}
    best = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in study.best_params.items()}
    log.info("  best: %s", best)
    return best
