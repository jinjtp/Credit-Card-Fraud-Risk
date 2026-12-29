"""The four models behind one function.

fit_model trains on (X_tr, y_tr), stops early on (X_va, y_va) and returns a function
that predicts fraud probabilities. Libraries are imported only when their model is used.
"""


def fit_model(kind, params, X_tr, y_tr, X_va, y_va, *, cat_cols, seed, use_gpu,
              max_iter=30000, patience=300, verbose=0):
    if kind == "logreg":
        return _logreg(params, X_tr, y_tr, cat_cols, seed)
    fit = {"catboost": _catboost, "lightgbm": _lightgbm, "xgboost": _xgboost}[kind]
    return fit(params, X_tr, y_tr, X_va, y_va, cat_cols, seed, use_gpu, max_iter, patience, verbose)


def _catboost(params, X_tr, y_tr, X_va, y_va, cat_cols, seed, use_gpu, max_iter, patience, verbose):
    from catboost import CatBoostClassifier

    def as_text(df):    # CatBoost wants text categories
        return df.astype({c: str for c in cat_cols})

    m = CatBoostClassifier(iterations=max_iter, loss_function="Logloss", eval_metric="AUC", metric_period=100,
                           early_stopping_rounds=patience, random_seed=seed, verbose=verbose,
                           task_type="GPU" if use_gpu else "CPU", cat_features=cat_cols, **params)
    m.fit(as_text(X_tr), y_tr, eval_set=(as_text(X_va), y_va), use_best_model=True)
    return lambda X: m.predict_proba(as_text(X))[:, 1]


def _lightgbm(params, X_tr, y_tr, X_va, y_va, cat_cols, seed, use_gpu, max_iter, patience, verbose):
    import lightgbm as lgb

    m = lgb.LGBMClassifier(n_estimators=max_iter, metric="auc", random_state=seed, verbose=-1, **params)
    m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
          callbacks=[lgb.early_stopping(patience, verbose=False), lgb.log_evaluation(verbose)])
    return lambda X: m.predict_proba(X)[:, 1]


def _xgboost(params, X_tr, y_tr, X_va, y_va, cat_cols, seed, use_gpu, max_iter, patience, verbose):
    import xgboost as xgb

    m = xgb.XGBClassifier(n_estimators=max_iter, tree_method="hist", device="cuda" if use_gpu else "cpu",
                          enable_categorical=True, eval_metric="auc", early_stopping_rounds=patience,
                          random_state=seed, **params)
    m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=verbose)
    return lambda X: m.predict_proba(X)[:, 1]


def _logreg(params, X_tr, y_tr, cat_cols, seed):
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder

    num_cols = [c for c in X_tr.columns if c not in cat_cols and X_tr[c].nunique() > 2]    # real numbers -> bins
    flag_cols = [c for c in X_tr.columns if c not in cat_cols and c not in num_cols]       # 0/1 flags -> as is
    # above 200,000 rows the bins come from a random subsample, so it needs a seed to be repeatable
    bins = KBinsDiscretizer(n_bins=params["n_bins"], encode="onehot", strategy="quantile", random_state=seed)
    prep = ColumnTransformer([
        ("num", bins, num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("flag", "passthrough", flag_cols),
    ])
    m = make_pipeline(prep, LogisticRegression(C=params["C"], max_iter=2000))
    m.fit(X_tr, y_tr)       # no early stopping, so the validation rows aren't used here
    return lambda X: m.predict_proba(X)[:, 1]
