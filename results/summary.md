# Summary of results

## Sanity check vs. original Table 3 (record-level test set)

| Model | Original accuracy (%) | This run (%) |
|---|---|---|
| Logistic Regression | 99.97 | 99.97 |
| Random Forest (untuned) | 94.93 | 94.85 |
| Random Forest (tuned) | 94.75 | 94.76 |
| XGBoost | 97.81 | 97.88 |
| CatBoost | 99.45 | 99.45 |
| Multi-Layer Perceptron | 99.75 | 99.72 |

Healthy records: 352,582 (48.23%) - original 352,582 (48.2%)

Tuned RF confusion matrix (test): TN 71,691, FP 3,840, FN 3,815, TP 66,854 (original: 71,851 / 3,680 / 3,996 / 66,673)

## Dataset (Phase 1 / Phase 2)

- Source file: 1,000,000 records, 2023-01-01 to 2025-09-26
- Excluded (dated 2025): 269,000; analysed: 731,000 records, 731 days (1 Jan 2023 - 31 Dec 2024), 1000 records per day
- Users: 999; records per user: mean 731.7, range 651-810; distinct user-day pairs 462,300; up to 9 records for one user on one day
- workout_type recorded as 'None' (no workout): 104,541; other missing: none; duplicate rows: 0

## Versions used for THIS run

python 3.14.6, numpy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1, xgboost 3.4.1, catboost 1.2.10

(Original notebook environment: xgboost 2.1.3, catboost 1.2.7, numpy 1.26.4, pandas 2.2.2, scipy 1.13.1, matplotlib 3.8.4)

## Splits (Phase 3)

- record-level: {'n_train': 438600, 'n_val': 146200, 'n_test': 146200, 'healthy_pct_test': 48.337209302325576}
- user-level: {'users_train': 599, 'users_val': 200, 'users_test': 200, 'n_train': 437318, 'n_val': 146717, 'n_test': 146965, 'healthy_pct_test': 48.29245058347226}
- temporal: {'train_dates': '01 January 2023 to 14 March 2024', 'val_dates': '15 March 2024 to 07 August 2024', 'test_dates': '08 August 2024 to 31 December 2024', 'n_train': 439000, 'n_val': 146000, 'n_test': 146000, 'healthy_pct_test': 48.456849315068496}

## Table 2 - sensitivity

                            specification  healthy_pct  agreement_pct  cohen_kappa  LR_accuracy  RF_accuracy
Original (Table 1 weights; threshold 0.5)       48.233        100.000        1.000       99.969       94.764
                       Equal coefficients       47.057         87.862        0.757       99.975       94.423
               Average heart rate removed       48.945         88.520        0.770       99.975       95.485
      Average heart rate reversed (-0.15)       48.122         77.052        0.540       99.983       94.624
                           Threshold 0.45       63.517         84.716        0.697       99.980       94.879
                           Threshold 0.55       33.076         84.843        0.693       99.985       94.873
                             Median split       50.000         98.233        0.965       99.983       94.728

## Table 4 - splits

                         Record-level accuracy (%)  Record-level AUC  User-level accuracy (%)  User-level AUC  Temporal accuracy (%)  Temporal AUC
model                                                                                                                                             
CatBoost                                   99.4508            0.9999                  99.4454          0.9999                99.4274        0.9999
Logistic Regression                        99.9692            1.0000                  99.9735          1.0000                99.9664        1.0000
Multi-Layer Perceptron                     99.7189            1.0000                  99.7605          1.0000                99.6219        1.0000
Random Forest (tuned)                      94.7640            0.9913                  94.6232          0.9910                94.7767        0.9914
Random Forest (untuned)                    94.8468            0.9915                  94.6572          0.9912                94.8719        0.9916
XGBoost                                    97.8755            0.9985                  97.8893          0.9986                97.8308        0.9985

## Table 5 - calibration (record-level test set, best first)

                         test_brier  test_log_loss  test_auc  test_accuracy
model                                                                      
Multi-Layer Perceptron       0.0020         0.0062    1.0000        99.7189
Logistic Regression          0.0021         0.0091    1.0000        99.9692
CatBoost                     0.0094         0.0385    0.9999        99.4508
XGBoost                      0.0214         0.0826    0.9985        97.8755
Random Forest (untuned)      0.0474         0.1728    0.9915        94.8468
Random Forest (tuned)        0.0482         0.1755    0.9913        94.7640

**Lowest Brier score: Multi-Layer Perceptron.**

## Table 6 - hyperparameters

- Random Forest (tuned): {"n_estimators": 100, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt", "max_depth": 20, "bootstrap": true, "class_weight": "balanced"}  (search: {"n_estimators": [50, 100], "max_depth": [10, 20], "min_samples_split": [5, 10], "min_samples_leaf": [2, 4], "max_features": ["sqrt"], "bootstrap": [true]})
- Logistic Regression: {"penalty": "deprecated", "C": 1.0, "solver": "lbfgs", "max_iter": 1000}  (search: not tuned)
- XGBoost: {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.3, "subsample": 1.0, "eval_metric": "mlogloss"}  (search: not tuned)
- CatBoost: {"iterations": 1000, "depth": 6, "learning_rate": 0.138387992978096}  (search: not tuned)
- Multi-Layer Perceptron: {"hidden_layer_sizes": [100, 50], "activation": "relu", "solver": "adam", "alpha": 0.0001, "learning_rate_init": 0.001, "max_iter": 1000}  (search: not tuned)
- RF best params on record-level split: {'n_estimators': 100, 'min_samples_split': 5, 'min_samples_leaf': 2, 'max_features': 'sqrt', 'max_depth': 20, 'bootstrap': True} (CV acc 93.59%)
- RF best params on user-level split: {'n_estimators': 100, 'min_samples_split': 5, 'min_samples_leaf': 2, 'max_features': 'sqrt', 'max_depth': 20, 'bootstrap': True} (CV acc 93.52%)
- RF best params on temporal split: {'n_estimators': 100, 'min_samples_split': 5, 'min_samples_leaf': 2, 'max_features': 'sqrt', 'max_depth': 20, 'bootstrap': True} (CV acc 93.44%)

Runtime: 69.7 min