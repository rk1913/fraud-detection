# PRE_TRANSACTION Shortcut Ablation Study

> **Generated:** `2026-12-20T06:24:16.889529+00:00`  
> **Dataset Source:** `PS_20174392719_1491204439457_log.csv` (`493,534,783` bytes)  
> **Real PaySim Verified:** `True`  
> **Total Wall Time:** `2819.29 s` | **Peak RSS:** `3745.4 MB`  
> **Scope Disclaimer:** PaySim is a synthetic mobile-money simulation. None of these experiments represent live banking production performance.

## 1. Objective & Hypothesis

Determine whether PaySim's near-perfect `PRE_TRANSACTION` metrics reflect genuine behavioral fraud detection or heavy reliance on PaySim simulator-specific full-balance-draining rules (`amount == oldbalanceOrg`).

## 2. Shared Chronological Split (Unchanged From Prior Experiments)

| Partition | Rows | Fraud Count | Fraud Rate | Step Range |
| --- | ---: | ---: | ---: | --- |
| Train | 4,463,587 | 3,643 | 0.0816% | [1, 323] |
| Validation | 980,416 | 564 | 0.0575% | [324, 378] |
| Test | 918,617 | 4,006 | 0.4361% | [379, 743] |

## 3. Feature Sets Included & Excluded

| Experiment | Features | Numeric Included | Excluded vs Baseline |
| --- | ---: | --- | --- |
| `BASELINE` | 21 | `amount`, `log_amount`, `oldbalanceOrg`, `oldbalanceDest`, `log_oldbalance_org`, `log_oldbalance_dest`, `amount_to_old_balance_org_ratio`, `amount_to_old_balance_dest_ratio`, `org_balance_was_zero`, `dest_balance_was_zero`, `amount_equals_old_balance_org`, `amount_exceeds_old_balance_org`, `dest_is_merchant`, `hour_of_day`, `hour_sin`, `hour_cos` | None |
| `REMOVE_FULL_BALANCE_MATCH` | 20 | `amount`, `log_amount`, `oldbalanceOrg`, `oldbalanceDest`, `log_oldbalance_org`, `log_oldbalance_dest`, `amount_to_old_balance_org_ratio`, `amount_to_old_balance_dest_ratio`, `org_balance_was_zero`, `dest_balance_was_zero`, `amount_exceeds_old_balance_org`, `dest_is_merchant`, `hour_of_day`, `hour_sin`, `hour_cos` | `amount_equals_old_balance_org` |
| `REMOVE_BALANCE_DRAINING` | 17 | `amount`, `log_amount`, `oldbalanceOrg`, `oldbalanceDest`, `log_oldbalance_org`, `log_oldbalance_dest`, `amount_to_old_balance_dest_ratio`, `dest_balance_was_zero`, `dest_is_merchant`, `hour_of_day`, `hour_sin`, `hour_cos` | `amount_equals_old_balance_org`, `amount_exceeds_old_balance_org`, `org_balance_was_zero`, `amount_to_old_balance_org_ratio` |
| `STRICT_PRE_TRANSACTION` | 11 | `amount`, `oldbalanceOrg`, `oldbalanceDest`, `hour_of_day`, `hour_sin`, `hour_cos` | `log_amount`, `log_oldbalance_org`, `log_oldbalance_dest`, `amount_to_old_balance_org_ratio`, `amount_to_old_balance_dest_ratio`, `org_balance_was_zero`, `dest_balance_was_zero`, `amount_equals_old_balance_org`, `amount_exceeds_old_balance_org`, `dest_is_merchant` |

## 4. Frozen Test Set Results (Champion Selected on Validation Only)

| Experiment | Champion | Thr | PR-AUC | ROC-AUC | Precision | Recall | F1 | FPR | FNR | Brier | Cal MAE | Runtime (s) | Peak RSS (MB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BASELINE` | `logistic_regression_balanced` | 0.9400 | 1.0000 | 1.0000 | 1.0000 | 0.9978 | 0.9989 | 0.000000 | 0.002247 | 0.000229 | 0.005626 | 701.12 | 3535.6 |
| `REMOVE_FULL_BALANCE_MATCH` | `random_forest_balanced` | 0.5700 | 1.0000 | 1.0000 | 0.9998 | 0.9993 | 0.9995 | 0.000001 | 0.000749 | 0.000029 | 0.00191 | 698.25 | 3535.6 |
| `REMOVE_BALANCE_DRAINING` | `xgboost_weighted` | 0.9900 | 0.9392 | 0.9994 | 0.9573 | 0.8060 | 0.8752 | 0.000157 | 0.193959 | 0.005905 | 0.011338 | 734.77 | 3745.4 |
| `STRICT_PRE_TRANSACTION` | `xgboost_weighted` | 0.9900 | 0.9411 | 0.9995 | 0.9658 | 0.7903 | 0.8693 | 0.000122 | 0.209685 | 0.006382 | 0.012251 | 640.17 | 3745.4 |

## 5. Performance Change Relative to BASELINE (Frozen Test Set)

| Experiment | Δ PR-AUC | Δ ROC-AUC | Δ Precision | Δ Recall | Δ F1 | Δ FPR | Δ Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BASELINE` | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.000000 | +0.000000 |
| `REMOVE_FULL_BALANCE_MATCH` | +0.0000 | +0.0000 | -0.0003 | +0.0015 | +0.0006 | +0.000001 | -0.000200 |
| `REMOVE_BALANCE_DRAINING` | -0.0607 | -0.0006 | -0.0427 | -0.1917 | -0.1237 | +0.000157 | +0.005676 |
| `STRICT_PRE_TRANSACTION` | -0.0589 | -0.0005 | -0.0342 | -0.2074 | -0.1296 | +0.000122 | +0.006153 |

## 6. Confusion Matrices & Per-Experiment Model Comparisons

### `BASELINE` — `logistic_regression_balanced` (`21` features)

- **Rationale:** Reference point matching the prior PRE_TRANSACTION experiment.
- **Test Confusion Matrix:** `TN=914,611`, `FP=0`, `FN=9`, `TP=3,997`
- **Explainer:** `shap_linear`

| Model | Resampling | Val PR-AUC | Val F1 | Val Precision | Val Recall | Train (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `logistic_regression_balanced` | `none` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 21.66 |
| `decision_tree_balanced` | `none` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 44.55 |
| `random_forest_balanced` | `none` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 138.63 |
| `xgboost_weighted` | `none` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 10.29 |
| `xgboost_undersampled` | `undersample` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.39 |
| `xgboost_tuned` | `none` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 85.21 |

**Top Global Feature Importances (Champion):**

- `amount_equals_old_balance_org`: 0.2728 (abs_linear_coefficients)
- `type_CASH_IN`: 0.1234 (abs_linear_coefficients)
- `log_oldbalance_dest`: 0.0997 (abs_linear_coefficients)
- `dest_is_merchant`: 0.0776 (abs_linear_coefficients)
- `type_PAYMENT`: 0.0776 (abs_linear_coefficients)
- `org_balance_was_zero`: 0.0707 (abs_linear_coefficients)
- `amount_to_old_balance_org_ratio`: 0.0488 (abs_linear_coefficients)
- `type_TRANSFER`: 0.0477 (abs_linear_coefficients)

**Top SHAP Mean |Contribution| (Sampled Test Set, n<=1000):**

- `log_oldbalance_dest`: 4.984569
- `type_CASH_IN`: 4.153384
- `dest_is_merchant`: 3.730939
- `type_PAYMENT`: 3.730939
- `org_balance_was_zero`: 3.206819
- `amount_to_old_balance_dest_ratio`: 2.304889
- `amount_to_old_balance_org_ratio`: 2.212548
- `type_CASH_OUT`: 2.182122

### `REMOVE_FULL_BALANCE_MATCH` — `random_forest_balanced` (`20` features)

- **Rationale:** Directly ablates the #1 global coefficient verified to hold for 8,018/8,213 frauds and 0 legitimate TRANSFER/CASH_OUT rows. Leaves indirect encodings (`amount_to_old_balance_org_ratio`, `amount_exceeds_old_balance_org`) intact to measure whether models reconstruct the shortcut.
- **Test Confusion Matrix:** `TN=914,610`, `FP=1`, `FN=3`, `TP=4,003`
- **Explainer:** `shap_tree`

| Model | Resampling | Val PR-AUC | Val F1 | Val Precision | Val Recall | Train (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `random_forest_balanced` | `none` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 127.09 |
| `xgboost_tuned` | `none` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 90.81 |
| `xgboost_weighted` | `none` | 1.0000 | 0.9991 | 0.9982 | 1.0000 | 10.77 |
| `xgboost_undersampled` | `undersample` | 1.0000 | 0.9991 | 0.9982 | 1.0000 | 0.38 |
| `decision_tree_balanced` | `none` | 0.9982 | 0.9956 | 0.9912 | 1.0000 | 33.51 |
| `logistic_regression_balanced` | `none` | 0.6093 | 0.6072 | 0.7566 | 0.5071 | 32.83 |

**Top Global Feature Importances (Champion):**

- `amount_to_old_balance_org_ratio`: 0.3383 (model_feature_importances)
- `amount_exceeds_old_balance_org`: 0.1450 (model_feature_importances)
- `oldbalanceOrg`: 0.0672 (model_feature_importances)
- `amount`: 0.0570 (model_feature_importances)
- `type_CASH_IN`: 0.0531 (model_feature_importances)
- `log_oldbalance_org`: 0.0526 (model_feature_importances)
- `dest_is_merchant`: 0.0496 (model_feature_importances)
- `log_amount`: 0.0466 (model_feature_importances)

**Top SHAP Mean |Contribution| (Sampled Test Set, n<=1000):**

- `amount_to_old_balance_org_ratio`: 0.212135
- `amount_exceeds_old_balance_org`: 0.123705
- `dest_is_merchant`: 0.029468
- `type_PAYMENT`: 0.029219
- `type_CASH_IN`: 0.028328
- `amount`: 0.028229
- `log_amount`: 0.026877
- `type_CASH_OUT`: 0.023824

### `REMOVE_BALANCE_DRAINING` — `xgboost_weighted` (`17` features)

- **Rationale:** Removes both explicit flags (`amount_equals_old_balance_org`, `amount_exceeds_old_balance_org`, `org_balance_was_zero`) AND the continuous ratio `amount_to_old_balance_org_ratio` because ratio == 1.0 directly encodes full balance emptying.
- **Test Confusion Matrix:** `TN=914,467`, `FP=144`, `FN=777`, `TP=3,229`
- **Explainer:** `shap_tree`

| Model | Resampling | Val PR-AUC | Val F1 | Val Precision | Val Recall | Train (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `xgboost_weighted` | `none` | 0.8354 | 0.7929 | 0.8366 | 0.7535 | 10.08 |
| `random_forest_balanced` | `none` | 0.7859 | 0.7695 | 0.8565 | 0.6986 | 144.49 |
| `xgboost_tuned` | `none` | 0.7823 | 0.7292 | 0.7825 | 0.6826 | 81.51 |
| `xgboost_undersampled` | `undersample` | 0.7822 | 0.7403 | 0.7505 | 0.7305 | 0.57 |
| `decision_tree_balanced` | `none` | 0.6565 | 0.6286 | 0.8842 | 0.4876 | 27.77 |
| `logistic_regression_balanced` | `none` | 0.2827 | 0.2926 | 0.2304 | 0.4007 | 24.04 |

**Top Global Feature Importances (Champion):**

- `type_CASH_IN`: 0.3484 (model_feature_importances)
- `dest_is_merchant`: 0.1365 (model_feature_importances)
- `type_PAYMENT`: 0.0943 (model_feature_importances)
- `type_CASH_OUT`: 0.0831 (model_feature_importances)
- `log_oldbalance_org`: 0.0544 (model_feature_importances)
- `type_TRANSFER`: 0.0456 (model_feature_importances)
- `log_amount`: 0.0426 (model_feature_importances)
- `amount`: 0.0418 (model_feature_importances)

**Top SHAP Mean |Contribution| (Sampled Test Set, n<=1000):**

- `amount`: 2.690414
- `oldbalanceOrg`: 1.783271
- `dest_is_merchant`: 1.411327
- `type_CASH_OUT`: 1.098522
- `log_oldbalance_org`: 0.911751
- `type_CASH_IN`: 0.855915
- `log_amount`: 0.717945
- `amount_to_old_balance_dest_ratio`: 0.490687

### `STRICT_PRE_TRANSACTION` — `xgboost_weighted` (`11` features)

- **Rationale:** Removes every engineered ratio, log transform, binary balance flag, and `dest_is_merchant` (verified 100% redundant with `type_PAYMENT`). Tests what models can learn solely from minimal raw pre-authorization fields.
- **Test Confusion Matrix:** `TN=914,499`, `FP=112`, `FN=840`, `TP=3,166`
- **Explainer:** `shap_tree`

| Model | Resampling | Val PR-AUC | Val F1 | Val Precision | Val Recall | Train (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `xgboost_weighted` | `none` | 0.8378 | 0.7977 | 0.8589 | 0.7447 | 8.46 |
| `xgboost_undersampled` | `undersample` | 0.7769 | 0.7201 | 0.7490 | 0.6933 | 0.55 |
| `xgboost_tuned` | `none` | 0.7768 | 0.7175 | 0.6734 | 0.7677 | 69.34 |
| `random_forest_balanced` | `none` | 0.7512 | 0.7391 | 0.8348 | 0.6631 | 88.92 |
| `decision_tree_balanced` | `none` | 0.6766 | 0.6422 | 0.5943 | 0.6986 | 13.23 |
| `logistic_regression_balanced` | `none` | 0.1698 | 0.2123 | 0.1672 | 0.2908 | 12.97 |

**Top Global Feature Importances (Champion):**

- `type_CASH_IN`: 0.3800 (model_feature_importances)
- `type_PAYMENT`: 0.3195 (model_feature_importances)
- `type_CASH_OUT`: 0.0729 (model_feature_importances)
- `oldbalanceOrg`: 0.0557 (model_feature_importances)
- `type_TRANSFER`: 0.0527 (model_feature_importances)
- `amount`: 0.0482 (model_feature_importances)
- `hour_of_day`: 0.0333 (model_feature_importances)
- `oldbalanceDest`: 0.0184 (model_feature_importances)

**Top SHAP Mean |Contribution| (Sampled Test Set, n<=1000):**

- `amount`: 3.175050
- `oldbalanceOrg`: 2.416811
- `type_PAYMENT`: 1.955895
- `type_CASH_IN`: 1.161516
- `type_CASH_OUT`: 1.076235
- `oldbalanceDest`: 0.932722
- `hour_of_day`: 0.370492
- `type_TRANSFER`: 0.231723

## 7. Comparison Plots

- `reports/figures/shortcut_ablation/shortcut_ablation_metrics.png`
- `reports/figures/shortcut_ablation/shortcut_ablation_f1_brier.png`
- `reports/figures/shortcut_ablation/shortcut_ablation_deltas.png`
- Per-experiment SHAP & feature importance figures in `reports/figures/shortcut_ablation/<experiment_id>/`

## 8. Shortcut Investigation & Key Takeaways (Verified Results)

1. **Removing only `amount_equals_old_balance_org` is insufficient:**
   - In `REMOVE_FULL_BALANCE_MATCH`, `logistic_regression_balanced` dropped sharply (`val PR-AUC`: `1.0000` → `0.6093`), proving it depended heavily on the explicit binary flag.
   - However, **tree ensembles stayed at `1.0000`**, simply shifting weight to the continuous indirect encoding `amount_to_old_balance_org_ratio` (RF #1 global importance: `33.83%`, #1 mean `|SHAP|`: `0.2121`) and `amount_exceeds_old_balance_org` (#2 global importance: `14.50%`, #2 mean `|SHAP|`: `0.1237`).
2. **Removing all direct & indirect balance-draining features causes a large, genuine drop:**
   - In `REMOVE_BALANCE_DRAINING` (17 features), `logistic_regression_balanced` fell to `val PR-AUC = 0.2827` (`val F1 = 0.2926`).
   - Champion `xgboost_weighted` dropped to **Test `PR-AUC = 0.9392` (`-0.0607`), `Recall = 0.8060` (`-0.1917`), `F1 = 0.8752` (`-0.1237`), `Brier = 0.005905` (`+0.005676`), `FP=144`, `FN=777`**.
3. **Even raw `(amount, oldbalanceOrg)` still permits partial diagonal approximation by deep trees:**
   - In `STRICT_PRE_TRANSACTION` (11 raw features), `logistic_regression_balanced` collapsed to **`val PR-AUC = 0.1698` (`val F1 = 0.2123`)** because a linear hyperplane cannot express `amount == oldbalanceOrg` from raw columns.
   - By contrast, `xgboost_weighted` (`max_depth=6`, `val PR-AUC = 0.8378`) **outperformed** `xgboost_tuned` (`max_depth=4`, `val PR-AUC = 0.7768`), consistent with deeper axis-aligned trees staircasing the diagonal `amount ≈ oldbalanceOrg` boundary directly from raw `amount` (SHAP #1: `3.175`) and `oldbalanceOrg` (SHAP #2: `2.417`).
   - Champion frozen test results: **`PR-AUC = 0.9411` (`-0.0589`), `Recall = 0.7903` (`-0.2074`), `F1 = 0.8693` (`-0.1296`), `Brier = 0.006382` (`+0.006153`), `FP=112`, `FN=840`**.
4. **Why Test PR-AUC (`~0.94`) exceeds Validation PR-AUC (`~0.84`) in Experiments 3 & 4:**
   - Test fraud prevalence (`0.4361%`) is **7.6× higher** than validation (`0.0575%`). Because PR-AUC depends directly on class prevalence, a similar false-positive rate yields substantially higher precision on the test period.
5. **Bottom Line:**
   - PaySim's near-perfect `1.0000` scores are **dominated by the `amount == oldbalanceOrg` simulator rule**.
   - Even after removing all explicit/engineered draining features, **residual synthetic structure** (`amount ≈ oldbalanceOrg` + fraud restricted to `TRANSFER`/`CASH_OUT`) still drives nonlinear tree performance far above real-world banking baselines. Do **not** deploy any PaySim-trained model on live banking traffic.
