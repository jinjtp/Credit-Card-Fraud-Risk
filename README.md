# Credit card fraud prediction

A LightGBM + XGBoost ensemble with leakage-safe target encoding, built and evaluated with a strict cross-validation workflow,
packaged as a Python project with a command-line tool, YAML experiment configs and tests.

Predicts the probability that a transaction is fraud, for
[Kaggle Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11).

## Layout
 
| Path | Contents |
|---|---|
| `configs/te.yaml` | All settings and model parameters |
| `src/fraud/config.py` | Loads and checks the settings |
| `src/fraud/data.py` | Finds and loads the CSV files |
| `src/fraud/features.py` | Feature groups |
| `src/fraud/encoding.py` | Target encoding |
| `src/fraud/models.py` | CatBoost, LightGBM, XGBoost, logistic regression |
| `src/fraud/tune.py` | Optuna search |
| `src/fraud/train.py` | Cross-validation, saved predictions, experiment log |
| `src/fraud/blend.py` | Blend, zero-fraud rule, submission file |
| `src/fraud/cli.py` | The `fraud` command |
| `tests/` | Run with `pytest`; uses fake data, so no download or GPU is needed |
| `notebooks/` | The original notebook used during the competition |
 
| | Score |
|---|---|
| Final 5-fold OOF AUC | **0.94917** |
| Private leaderboard AUC | **0.94651** |
| Starting point (first blend) | 0.94374 |

Findings from the first look at the data:
- **Train and test come from the same distribution**: adversarial validation (a model trained to tell train rows from test rows) scored AUC 0.50. So cross-validation should predict the leaderboard well.

| | |
|---|---|
| Training rows | 699,960 |
| Test rows | 299,984 |
| Fraud rate | 1.67% |
| Features | 13 numeric, 5 categorical, 6 boolean risk flags |
| Missing values | none |

- **Strongest single signals:** `merchant_risk_score`, `velocity_score`, `cvv_retry_count`, the six risk flags, `auth_method = No Authentication`, and the Gift Cards / Crypto / Gaming merchant categories.
- **No signal at all** in `time_of_day_hour` or `day_of_week`.
- The data is synthetic, and **exact values repeat** many times (e.g. `amount_usd = 14.68` appears 1,910 times). That turned out to be important (see target encoding below).

## Approach
 
### 1. Validation first
- One fixed split for every experiment: `StratifiedKFold(5, shuffle=True, random_state=42)`, so all scores are directly comparable.
- Every model run is appended to `experiment_log.csv` (experiment name, model, settings, OOF AUC, fold spread).
- Decisions are made on **out-of-fold (OOF) AUC**, never on the public leaderboard. The OOF-to-private gap stayed between 0.0026 and 0.0035 across all submissions, which confirmed that CV could be trusted.
- A change counts as real only if it beats noise in total **and** improves most of the 5 folds.

### 2. Features
Seven optional groups (`feature_groups` in the config): a risk-flag count, transaction burst rate, spend relative to balance and to the merchant category, how often exact values repeat, and two interactions. All are computed on train and test together, without the target, so they cannot leak.
 
### 3. Models
- **LightGBM** and **XGBoost**, trained with early stopping in each fold and averaged over 3 seeds.
- CatBoost and a binned logistic regression are also implemented, but both ended with **0 blend weight** and are not in the final configuration.
 
### 4. Hyperparameter tuning (Optuna)
- Tuned on a 30% sample with 3 folds and a faster learning rate, starting each study from the current parameters so it can only improve on them.
- **Every model preferred very shallow trees:** XGBoost moved from depth 6 to 2 and finally 1 (single-split "stumps"), LightGBM from 63 to 16 leaves, CatBoost from depth 6 to 4.
- Conclusion: **the fraud signal is almost entirely additive.** Each feature contributes on its own, and deep interactions only fit noise.
 
### 5. Target encoding (the biggest single gain)
For 8 numeric columns, each row gets the **fraud rate of its exact value** and of its **last two digits**, e.g. "rows whose amount is 27.25" or "rows whose amount ends in 5". The synthetic generator leaves patterns in these values that trees cannot find by splitting.
 
To avoid label leakage:
- Encodings are computed **inside each CV fold**, from that fold's training rows only.
- Training rows use an **inner 5-fold split**, so no row's encoding is computed from its own label.
- Rare values are **smoothed** toward the overall fraud rate: `(frauds + 20 × prior) / (rows + 20)`.

### 6. "Zero fraud" zone
All 11,613 training rows with `merchant_risk_score < 12.8` are non-fraud. The 4,980 test rows in that range are placed at the bottom of the ranking. A small gain (+0.00005 OOF). The cutoff is narrow on purpose, because wider zones overfit the training data.
 
### 7. Blending
Each model's predictions are converted to **ranks** (AUC only depends on order), and the blend weights are chosen by grid search on the OOF predictions. Final weights: LightGBM 0.45, XGBoost 0.55.

---

| Stage | Blend OOF | Private LB |
|---|---|---|
| First blend (CatBoost + LightGBM + XGBoost, default parameters) | 0.94680 | 0.94374 |
| Optuna tuning (shallow trees) | 0.94755 | 0.94447 |
| Wider tuning ranges (XGBoost depth 2) | 0.94778 | 0.94459 |
| XGBoost depth 1 + engineered features + logistic regression | 0.94793 | 0.94447 |
| **+ target encoding + zero-fraud zone** | **0.94906** | **0.94651** |
| + 3-seed averaging (final) | 0.94907 | 0.94649 |
 
### What didn't help
| Idea | Result |
|---|---|
| Adding the original (non-synthetic) dataset | No improvement in OOF |
| Hand-engineered features | ±0.0001 on the blend; only helped the depth-1 XGBoost, which can't build interactions itself |
| CatBoost | 0 blend weight after tuning |
| Binned logistic regression | Small weight before target encoding, 0 after |
| More trees / lower learning rate | No measurable change once early stopping wasn't cut off |
| Target-encoding smoothing | No improvement |
| Re-tuning LightGBM and XGBoost with target encoding included | Slightly worse (blend 0.94896 vs 0.94906): encodings on the small tuning folds are noisier than in the full CV |
| Seed averaging | +0.00001: no real score gain, kept for more stable predictions |
 
---
 
## Setup
Requires Python 3.11 or newer.

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1         
pip install -e ".[tune,dev]"        
```

`-e` installs the project in editable mode: code changes take effect without reinstalling, and the `fraud` command becomes available.

Download `train.csv`, `test.csv` and `sample_submission.csv` from the competition's Data tab and put them in `data/`.

## Usage

```bash
fraud run                           # tune, train, blend, write the submission (same as the notebook)
fraud run --no-tune                 # use the parameters already in the config
```

Or one step at a time:

```bash
fraud tune                                              # writes outputs/tuned_params_te.yaml
fraud train --params outputs/tuned_params_te.yaml       # saves predictions, adds a row to the log
fraud blend                                             # writes outputs/submission.csv
fraud blend --members te_xgboost base_catboost          # mix models from different experiments
```
 
Common options for every command:
 
| Option | What it does |
|---|---|
| `--config` | Experiment file (default `configs/te.yaml`) |
| `--data-dir` | Folder with the CSV files (default: `/kaggle/input` if found, else `data/`) |
| `--output-dir` | Where results go (default: `/kaggle/working` on Kaggle, else `outputs/`) |
| `--sample-frac` | Use a fraction of train for a quick test |
| `--cpu` | Don't use the GPU |
| `--params` | YAML file with parameters to use, such as one written by `fraud tune` |
 
Outputs: `submission.csv`, `experiment_log.csv`, and the OOF and test predictions of every model
(`oof_<experiment>_<model>.npy`, `test_<experiment>_<model>.npy`).
 
### On Kaggle
 
Upload this project as a Kaggle Dataset, then add it and the competition data to a notebook with a GPU.
Copy the project's path from the Input panel. Nothing needs installing:
 
```
%cd /kaggle/input/<path-to>/credit-card-fraud
!PYTHONPATH=src python -m fraud run --no-tune
```
 
The competition data is found automatically and results go to `/kaggle/working`.
 
### Tests
 
```bash
pytest
```
 
The tests use small fake data, so no download or GPU is needed. They check the config validation, that features don't
use the labels, that target encoding doesn't leak labels into validation or training rows, and that a full run writes a
valid submission.
 
## New experiments
 
Copy `configs/te.yaml`, change `experiment` and whatever you want to test, then run it with
`--config configs/<name>.yaml`. The name goes into the prediction files and `experiment_log.csv`,
so experiments don't overwrite each other's predictions. `submission.csv` is overwritten by each run.
 
Change one thing per experiment and keep `seed` and `n_folds` fixed, so every row in the log stays comparable.
 
### Main settings (`configs/te.yaml`)
| Setting | Final value | What it does |
|---|---|---|
| `experiment` | `te` | Label in the log and output file names |
| `seed`, `n_folds` | `42`, `5` | Fold split. **Keep fixed**, for comparing scores |
| `seeds` | `[42, 7, 2024]` | Each model is trained once per seed and averaged |
| `sample_frac` | `1.0` | Below 1.0 = quick test run |
| `models` | `[lightgbm, xgboost]` | Which models to train and blend |
| `feature_groups` | all 7 groups | Optional engineered features |
| `target_encoding` | enabled, smooth 20 | Target encoding on/off, and its smoothing strength |
| `zero_fraud_zone` | `merchant_risk_score` below 12.8 | Set to `null` to turn the rule off |
| `tuning` | models, trials, minutes, sample | What `fraud tune` searches |
| `params` | tuned values | Parameters for each model |
 
## Known limits

- Early stopping, blend weights and the zero-fraud zone are all chosen on the same rows that the
  out-of-fold AUC is measured on, so that score is slightly optimistic.
 
## Lessons learned
- **Set up validation before modeling, and trust it.** Fixed 5-fold splot and OOF AUC and then judge every change by that number.
- **Change one thing per experiment**, and check the gain fold by fold, not only in the total.
- **Let tuning reveal the data's structure.** The steady move to shallow trees showed the signal was additive, which explained why feature engineering didn't help.
- **Watch the gap between CV and the leaderboard.** A growing gap signals leakage; a stable one means the gains are real.
 
## Acknowledgements
The target encoding of values and digits and the zero-fraud zone were inspired by Altan Sener, the 2nd-place solution write-up for this competition. Both were verified on this project's own folds before use.
