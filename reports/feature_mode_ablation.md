# Feature Mode Ablation Report

> **Generated:** `2026-12-20T05:31:14.455423+00:00`  
> **Dataset Source:** `PS_20174392719_1491204439457_log.csv`  
> **Real PaySim Verified:** `True`  
> **Scope Disclaimer:** Neither experiment represents real banking production performance. PaySim is a synthetic mobile-money simulation.

## 1. Shared Chronological Split (Verified Identical Across Both Modes)

| Partition | Rows | Fraud Count | Fraud Rate | Step Range |
| --- | ---: | ---: | ---: | --- |
| Train | 4,463,587 | 3,643 | 0.0816% | [1, 323] |
| Validation | 980,416 | 564 | 0.0575% | [324, 378] |
| Test | 918,617 | 4,006 | 0.4361% | [379, 743] |

Split strategy: `step_boundary_chronological`

## 2. Frozen Test Set Comparison

| Metric | PRE_TRANSACTION | POST_SETTLEMENT_LOG | Delta (Post - Pre) |
| --- | ---: | ---: | ---: |
| Champion Model | `logistic_regression_balanced` | `decision_tree_balanced` | — |
| Feature Count | 21 | 32 | +11 |
| Frozen Threshold (val-only) | 0.9400 | 0.9999 | +0.0599 |
| **Test PR-AUC** | 1.0000 | 0.9985 | -0.0015 |
| Test ROC-AUC | 1.0000 | 0.9992 | -0.0008 |
| Test Precision | 1.0000 | 1.0000 | +0.0000 |
| Test Recall | 0.9978 | 0.9953 | -0.0025 |
| Test F1 | 0.9989 | 0.9976 | -0.0013 |
| Test FPR | 0.000000 | 0.000000 | +0.000000 |
| Test Brier Score | 0.000229 | 0.000195 | -0.000034 |
| Mean Abs Calibration Error | 0.005626 | 0.008802 | — |
| Inference Latency (ms/row) | 0.0003 | 0.0002 | -0.0001 |
| Train Time (s) | 22.29 | 85.67 | — |

## 3. Separate SHAP Top Attributions

> Feature contributions explain model outputs statistically relative to each model's baseline; they do **not** represent causal reasons for fraud.

### PRE_TRANSACTION (`reports/figures/pre_transaction/shap_summary.png`)

| Rank | Feature | Mean \|SHAP\| |
| ---: | --- | ---: |
| 1 | `log_oldbalance_dest` | 4.984569 |
| 2 | `type_CASH_IN` | 4.153384 |
| 3 | `dest_is_merchant` | 3.730939 |
| 4 | `type_PAYMENT` | 3.730939 |
| 5 | `org_balance_was_zero` | 3.206819 |
| 6 | `amount_to_old_balance_dest_ratio` | 2.304889 |
| 7 | `amount_to_old_balance_org_ratio` | 2.212548 |
| 8 | `type_CASH_OUT` | 2.182122 |
| 9 | `log_oldbalance_org` | 1.243417 |
| 10 | `amount_exceeds_old_balance_org` | 1.091698 |

### POST_SETTLEMENT_LOG (`reports/figures/post_settlement_log/shap_summary.png`)

| Rank | Feature | Mean \|SHAP\| |
| ---: | --- | ---: |
| 1 | `amount_equals_old_balance_org` | 0.480625 |
| 2 | `org_balance_was_zero` | 0.010390 |
| 3 | `receiver_balance_change` | 0.008598 |
| 4 | `amount` | 0.008316 |
| 5 | `oldbalanceDest` | 0.006535 |
| 6 | `sender_balance_change` | 0.005515 |
| 7 | `log_amount` | 0.004987 |
| 8 | `abs_receiver_balance_error` | 0.004355 |
| 9 | `receiver_balance_error` | 0.003991 |
| 10 | `hour_cos` | 0.003313 |

## 4. Simulator-Specific / Post-Transaction Shortcut Signals

| POST Rank | Feature | Mean \|SHAP\| | Why Unavailable Pre-Auth |
| ---: | --- | ---: | --- |
| 3 | `receiver_balance_change` | 0.008598 | Depends on post-transaction balance (newbalanceOrig/newbalanceDest); unavailable prior to authorization and prone to PaySim simulator artifacts. |
| 6 | `sender_balance_change` | 0.005515 | Depends on post-transaction balance (newbalanceOrig/newbalanceDest); unavailable prior to authorization and prone to PaySim simulator artifacts. |
| 8 | `abs_receiver_balance_error` | 0.004355 | Depends on post-transaction balance (newbalanceOrig/newbalanceDest); unavailable prior to authorization and prone to PaySim simulator artifacts. |
| 9 | `receiver_balance_error` | 0.003991 | Depends on post-transaction balance (newbalanceOrig/newbalanceDest); unavailable prior to authorization and prone to PaySim simulator artifacts. |

## 5. Limitations & Interpretation

- **Pre-authorization realism:** Only `PRE_TRANSACTION` reflects inputs observable before funds move. Any performance lift in `POST_SETTLEMENT_LOG` must be treated as post-settlement / simulator-artifact lift rather than achievable pre-authorization performance.
- **Synthetic data caveat:** PaySim is an agent-based simulation. Neither experiment validates deployment performance on live banking payment rails.
- **Delayed production labels:** Live precision/recall require verified chargeback/investigation labels that arrive days or weeks after scoring.

## 6. Research Findings — Simulator-Specific Shortcuts & Temporal Prior Shift

1. **Critical Pre-Transaction Simulator Shortcut (`amount_equals_old_balance_org`):**
   - Verified directly on all `6,362,620` PaySim rows (`oldbalanceOrg > 1e-6`, `|amount - oldbalanceOrg| <= 0.01`):
     - **Fraud rows:** `8,018 / 8,213` (**97.63%**)
     - **Legitimate rows (all types):** `1 / 6,354,407`
     - **Legitimate `TRANSFER` / `CASH_OUT` rows:** **`0`**
   - Because PaySim's generator almost universally empties 100% of `oldbalanceOrg` on fraudulent transfers/cash-outs and almost never does so on legitimate ones, **every model family in `PRE_TRANSACTION`** achieved `val_pr_auc = 1.0000` and `val_f1 = 1.0000`.
   - `amount_equals_old_balance_org` was the **#1 global coefficient** in `PRE_TRANSACTION` (`logistic_regression_balanced`, `27.28%` normalized weight, raw coef `28.24`) and the **#1 mean `|SHAP|` feature** in `POST_SETTLEMENT_LOG` (`0.4806`, ~46× larger than #2 `0.0104`).
   - *Why `amount_equals_old_balance_org` ranked #17 in `PRE_TRANSACTION` mean `|SHAP|`*: on a random 1,000-row sample with only ~4 frauds, the binary flag is `0` on ~996 rows; on fraudulent rows it produces a massive positive log-odds shift.
2. **Tie-Break Note (`decision_tree_balanced` vs ensembles):**
   - In `PRE_TRANSACTION`, all 6 executed models tied at `val_pr_auc = 1.0000`, `val_f1 = 1.0000` (`logistic_regression_balanced` selected first: test `TP=3,997, FP=0, FN=9, TN=914,611`).
   - In `POST_SETTLEMENT_LOG`, 5 models tied at `val_pr_auc = 1.0000`, `val_f1 = 1.0000` (`decision_tree_balanced` selected first: test `TP=3,987, FP=0, FN=19, TN=914,611`). Its slightly lower test PR-AUC (`0.9985` vs `1.0000`) reflects near-binary leaf probabilities (`thr = 0.999909`) slightly overfitting validation splits.
3. **Chronological Class-Prior Shift:**
   - Fraud rate jumps sharply in later PaySim steps: `0.0816%` (train `[1, 323]`) → `0.0575%` (val `[324, 378]`) → **`0.4361%` (test `[379, 743]`, 5.3× train / 7.6× val)**.
4. **Account-Type Redundancy Verified:**
   - `type == "PAYMENT"` matches `nameDest.startswith("M")` across all `6,362,620` rows with **`0` mismatches**. All `2,151,495` merchant rows have zero recorded destination balances.
5. **Memory-Guarded Skipped Experiments (Logged, Not Silently Ignored):**
   - `logistic_regression_smote` and `random_forest_oversampled` were skipped in both modes because training split size (`4,463,587` rows) exceeded the `1,000,000`-row RAM guard.

