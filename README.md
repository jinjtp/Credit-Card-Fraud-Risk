# Credit Card Fraud Detection: Kaggle Playground Series S6E11
Credit Card Fraud Detection: Kaggle Playground Series S6E11
Predicting whether a card transaction is fraudulent, scored by ROC-AUC. A LightGBM + XGBoost ensemble with leakage-safe target encoding, built and evaluated with a strict cross-validation workflow.

## Approach
**1. Validation first**
- One fixed split for every experiment: StratifiedKFold(5, shuffle=True, random_state=42), so all scores are directly comparable.
- Every run is appended to experiment_log.csv (experiment name, model, features, OOF AUC, fold spread).
- Decisions are made on out-of-fold (OOF) AUC, never on the public leaderboard. The OOF-to-private gap stayed between 0.0026 and 0.0035 across all submissions, which confirmed that CV could be trusted.
- A change counts as real only if it beats noise in total and improves most of the 5 folds.
  
**2. Models**
- LightGBM and XGBoost, trained with early stopping in each fold and averaged over 3 seeds.
- CatBoost and a binned logistic regression are also implemented, but both ended with 0 blend weight and are switched off in the final configuration.
  
**3. Hyperparameter tuning (Optuna)**
- Tuned on a 30% sample with 3 folds and a faster learning rate, starting each study from the current parameters so it can only improve on them.
- Every model preferred very shallow trees: XGBoost moved from depth 6 to 2 and finally 1 (single-split "stumps"), LightGBM from 63 to 16 leaves, CatBoost from depth 6 to 4.
  
Conclusion: the fraud signal is almost entirely additive. Each feature contributes on its own, and deep interactions only fit noise.

**4. Target encoding (the biggest single gain)**
For 8 numeric columns, each row gets the fraud rate of its exact value and of its last two digits, e.g. "rows whose amount is 27.25" or "rows whose amount ends in 5". The synthetic generator leaves patterns in these values that trees cannot find by splitting.
To avoid label leakage:

- Encodings are computed inside each CV fold, from that fold's training rows only.
- Training rows use an inner 5-fold split, so no row's encoding is computed from its own label.
- Rare values are smoothed toward the overall fraud rate: (frauds + 20 × prior) / (rows + 20).

Result: +0.0011 OOF AUC, an improvement on all 10 model-folds, and the private score rose from 0.94459 to 0.94651. The OOF-to-leaderboard gap shrank (0.0032 to 0.0026), the opposite of what leakage would cause.

5. "Zero fraud" zone

All 11,613 training rows with merchant_risk_score < 12.8 are non-fraud. The 4,980 test rows in that range are placed at the bottom of the ranking. A small gain (+0.00005 OOF). The cutoff is narrow on purpose, because wider zones overfit the training data.

6. Blending

Each model's predictions are converted to ranks (AUC only depends on order), and the blend weights are chosen by grid search on the OOF predictions. Final weights: LightGBM 0.45, XGBoost 0.55.

## Lessons learned
- Change one thing per experiment, and check the gain fold by fold, not only in the total.
- Let tuning reveal the data's structure. The steady move to shallow trees showed the signal was additive, which explained why feature engineering didn't help.
- On synthetic data, look at the exact values. Target encoding of values and digits was the biggest gain, but only once it was leakage-safe.
- Watch the gap between CV and the leaderboard. A growing gap signals leakage; a stable one means the gains are real.

## Acknowledgements

The target encoding of values and digits and the zero-fraud zone were inspired by Altan Sener, the 2nd-place solution write-up for this competition. Both were verified on this project's own folds before use.
