# ML Methodology, Leakage Prevention & Ablation Findings

## Objective

Estimate calibrated conditional fraud probability:

$$P(Y = 1 \mid X)$$

where `Y = 1` indicates fraud (`isFraud == 1`). Scores are **advisory only for manual review**, never automatic financial blocking.

## Feature Availability Modes

### 1. `PRE_TRANSACTION` (21 features — pre-authorization baseline)
Excludes `newbalanceOrig`, `newbalanceDest`, and all 11 post-transaction derived features. Includes 16 numeric pre-auth features (`amount`, `log_amount`, `oldbalanceOrg`, `oldbalanceDest`, `log_oldbalance_org`, `log_oldbalance_dest`, `amount_to_old_balance_org_ratio`, `amount_to_old_balance_dest_ratio`, `org_balance_was_zero`, `dest_balance_was_zero`, `amount_equals_old_balance_org`, `amount_exceeds_old_balance_org`, `dest_is_merchant`, `hour_of_day`, `hour_sin`, `hour_cos`) + 5 one-hot `type_*` features.

### 2. `REMOVE_BALANCE_DRAINING` (17 features — experimental shortcut-ablated model)
Removes all direct and indirect full-sender-balance-draining features from `PRE_TRANSACTION`:
- `amount_equals_old_balance_org` (direct exact-match rule)
- `amount_exceeds_old_balance_org` (indirect boundary flag)
- `org_balance_was_zero` (sender zero-balance indicator)
- `amount_to_old_balance_org_ratio` (continuous proxy encoding `amount == oldbalanceOrg` at ratio `1.0`)

### 3. `POST_SETTLEMENT_LOG` (32 features — forensic ablation only)
Adds `newbalanceOrig`, `newbalanceDest`, balance deltas, balance errors, and drain indicators. Unavailable prior to transaction authorization and prone to simulator accounting artifacts.

## Shared Leakage Controls

1. **`isFlaggedFraud` excluded** (`TP=16, FP=0, FN=8,197, TN=6,354,407` on real PaySim — 100% precision rule outcome).
2. **Raw account IDs (`nameOrig`, `nameDest`) excluded** from numeric modeling and database storage.
3. **Exact merchant redundancy documented:** `type == "PAYMENT"` matches `nameDest.startswith("M")` across all `6,362,620` rows with `0` mismatches.
4. **Raw monotonically increasing `step` excluded** from model features to avoid non-generalizable temporal cutoffs.

## Chronological Split & Temporal Distribution Shift

`chronological_train_val_test_split()` sorts by `step` and snaps partition boundaries to whole hour steps (identical across all dual-mode and shortcut ablation runs):

| Partition | Rows | Fraud Count | Fraud Rate | Step Range |
| --- | ---: | ---: | ---: | --- |
| Train (70%) | `4,463,587` | `3,643` | `0.0816%` | `[1, 323]` |
| Validation (15%) | `980,416` | `564` | `0.0575%` | `[324, 378]` |
| Test (15%) | `918,617` | `4,006` | `0.4361%` | `[379, 743]` |

**Temporal shift implication:** Because test fraud prevalence (`0.4361%`) is **7.6× higher** than validation (`0.0575%`), prevalence-dependent metrics such as **PR-AUC** appear higher on the test period than on validation in `REMOVE_BALANCE_DRAINING` (`0.8354` val → `0.9392` test) and `STRICT_PRE_TRANSACTION` (`0.8378` val → `0.9411` test).

## Shortcut Ablation & Proxy Leakage Discovery

| Experiment | Features | Linear (`LR`) Val PR-AUC | Tree Champion Val PR-AUC | Frozen Test PR-AUC | Frozen Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `BASELINE` | 21 | `1.0000` | `1.0000` | `1.0000` | `0.9989` |
| `REMOVE_FULL_BALANCE_MATCH` | 20 | `0.6093` | `1.0000` (`RF`) | `1.0000` | `0.9995` |
| `REMOVE_BALANCE_DRAINING` | 17 | `0.2827` | `0.8354` (`XGB d=6`) | `0.9392` | `0.8752` |
| `STRICT_PRE_TRANSACTION` | 11 | `0.1698` | `0.8378` (`XGB d=6`) | `0.9411` | `0.8693` |

Three layers of PaySim simulator leakage were demonstrated experimentally:
1. **Explicit shortcut:** `amount == oldbalanceOrg` holds for `8,018 / 8,213` frauds (`97.63%`) vs. `1 / 6,354,407` legitimate rows (`0` legitimate `TRANSFER`/`CASH_OUT`).
2. **Engineered proxy leakage:** Dropping only `amount_equals_old_balance_org` barely affects trees because `amount_to_old_balance_org_ratio == 1.0` encodes the same rule.
3. **Raw interaction leakage:** Even on 11 raw fields (`STRICT_PRE_TRANSACTION`), depth-6 XGBoost (`0.8378`) outperforms depth-4 tuned XGBoost (`0.7768`), whereas linear regression collapses to `0.1698` — confirming nonlinear staircasing of `amount ≈ oldbalanceOrg`.

## Evaluation, Resampling & Explainability

- Resampling (`RandomUnderSampler`) runs strictly inside training folds; `logistic_regression_smote` and `random_forest_oversampled` were skipped by the `1,000,000`-row RAM guard and recorded in `skipped_experiments`.
- Model selection (`val_pr_auc`, tie-break `val_f1`) and threshold optimization use validation data exclusively; the test set is evaluated once after freezing.
- Separate SHAP plots (`TreeExplainer` / `LinearExplainer`) are generated per experiment. SHAP reflects statistical model attributions relative to baseline — **not** causal reasons for fraud.
- **PaySim is synthetic:** No experiment in this repository establishes production performance on real banking transactions.
