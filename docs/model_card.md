# Model Card — Intelligent Fraud Detection System

> **Status:** Full real PaySim experiments (`6,362,620` rows, `PS_20174392719_1491204439457_log.csv`, `471 MB`) are complete, including dual feature-mode ablation and 4-way `PRE_TRANSACTION` shortcut ablation. Three SHA-256 verified model bundles are available (`pre_transaction`, `remove_balance_draining`, `post_settlement_log`). **Not deployed to live banking systems.**

## Model Profiles

| Profile (`ACTIVE_MODEL_PROFILE`) | Features | Champion | Artifact Path | Intended Research Role |
| --- | ---: | --- | --- | --- |
| `pre_transaction` | 21 | `logistic_regression_balanced` | `models/artifacts/pre_transaction/` | Pre-authorization baseline (includes PaySim draining shortcuts) |
| `remove_balance_draining` | 17 | `xgboost_weighted` | `models/artifacts/remove_balance_draining/` | Experimental model with direct & ratio draining shortcuts removed |
| `post_settlement_log` | 32 | `decision_tree_balanced` | `models/artifacts/post_settlement_log/` | Post-settlement forensic baseline only (**not** pre-authorization deployable) |

The API loads strictly the profile named in `ACTIVE_MODEL_PROFILE` (or explicit `MODEL_ARTIFACT_PATH` / `MODEL_METADATA_PATH` when unset). Invalid values fail loudly — **never silently switch models**.

## Shared Chronological Split (Identical Across All Experiments)

- **Train:** `4,463,587` rows, `3,643` fraud (`0.0816%`), `step [1, 323]`
- **Validation:** `980,416` rows, `564` fraud (`0.0575%`), `step [324, 378]`
- **Test (Frozen):** `918,617` rows, `4,006` fraud (`0.4361%` — **5.3× train / 7.6× val**), `step [379, 743]`

## Dual Feature-Mode Ablation (Frozen Test Set)

Source: [reports/feature_mode_ablation.md](../reports/feature_mode_ablation.md)

| Metric | `PRE_TRANSACTION` | `POST_SETTLEMENT_LOG` | Delta (Post - Pre) |
| --- | ---: | ---: | ---: |
| Champion | `logistic_regression_balanced` | `decision_tree_balanced` | — |
| Version | `pre_transaction_v20261220_050415` | `post_settlement_log_v20261220_050415` | — |
| Threshold (val-only) | `0.9400` | `0.9999` | `+0.0599` |
| PR-AUC | `1.0000` (`0.999973`) | `0.9985` (`0.998508`) | `-0.0015` |
| ROC-AUC | `1.0000` | `0.9992` (`0.999199`) | `-0.0008` |
| Precision | `1.0000` | `1.0000` | `+0.0000` |
| Recall | `0.9978` (`0.997753`) | `0.9953` (`0.995257`) | `-0.0025` |
| F1-Score | `0.9989` (`0.998875`) | `0.9976` (`0.997623`) | `-0.0013` |
| FPR | `0.000000` | `0.000000` | `+0.000000` |
| Brier Score | `0.000229` | `0.000195` | `-0.000034` |
| Confusion Matrix (`TN/FP/FN/TP`) | `914,611 / 0 / 9 / 3,997` | `914,611 / 0 / 19 / 3,987` | — |

## Four-Way `PRE_TRANSACTION` Shortcut Ablation (Frozen Test Set)

Source: [reports/shortcut_ablation.md](../reports/shortcut_ablation.md)

| Experiment | Features | Champion | Thr | Val PR-AUC | Test PR-AUC (Δ) | Test ROC-AUC | Test P | Test R | Test F1 (Δ) | Test Brier | `TN/FP/FN/TP` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `BASELINE` | 21 | `logistic_regression_balanced` | `0.94` | `1.0000` | `1.0000` (`+0.0000`) | `1.0000` | `1.0000` | `0.9978` | `0.9989` (`+0.0000`) | `0.000229` | `914,611 / 0 / 9 / 3,997` |
| `REMOVE_FULL_BALANCE_MATCH` | 20 | `random_forest_balanced` | `0.57` | `1.0000` | `1.0000` (`+0.0000`) | `1.0000` | `0.9998` | `0.9993` | `0.9995` (`+0.0006`) | `0.000029` | `914,610 / 1 / 3 / 4,003` |
| `REMOVE_BALANCE_DRAINING` | 17 | `xgboost_weighted` | `0.99` | `0.8354` | `0.9392` (`-0.0607`) | `0.9994` | `0.9573` | `0.8060` | `0.8752` (`-0.1237`) | `0.005905` | `914,467 / 144 / 777 / 3,229` |
| `STRICT_PRE_TRANSACTION` | 11 | `xgboost_weighted` | `0.99` | `0.8378` | `0.9411` (`-0.0589`) | `0.9995` | `0.9658` | `0.7903` | `0.8693` (`-0.1296`) | `0.006382` | `914,499 / 112 / 840 / 3,166` |

## Simulator-Specific Shortcuts, Proxy Leakage & Limitations

- **Primary PaySim shortcut:** `amount == oldbalanceOrg` (within `$0.01`, `oldbalanceOrg > 0`) occurs in **`8,018 / 8,213` frauds (`97.63%`)**, only **`1 / 6,354,407` legitimate rows**, and **`0` legitimate `TRANSFER`/`CASH_OUT` rows**.
- **Proxy reconstruction:** Dropping only `amount_equals_old_balance_org` (`REMOVE_FULL_BALANCE_MATCH`) collapsed `logistic_regression_balanced` (`val PR-AUC`: `1.0000` → `0.6093`), while tree ensembles reconstructed the rule via `amount_to_old_balance_org_ratio` (`33.83%` RF importance) and `amount_exceeds_old_balance_org` (`14.50%`).
- **Residual synthetic structure in raw columns:** In `STRICT_PRE_TRANSACTION` (11 raw features), `logistic_regression_balanced` collapsed to `val PR-AUC = 0.1698`, while depth-6 `xgboost_weighted` (`0.8378`) outperformed depth-4 `xgboost_tuned` (`0.7768`), consistent with deeper trees staircasing `amount ≈ oldbalanceOrg` from raw `(amount, oldbalanceOrg)`.
- **Post-settlement shortcuts:** In `POST_SETTLEMENT_LOG`, 4 post-tx features (`receiver_balance_change`, `sender_balance_change`, `abs_receiver_balance_error`, `receiver_balance_error`) ranked in top 10 SHAP drivers.
- **Temporal distribution shift:** Fraud prevalence jumps **7.6×** from validation (`0.0575%`) to test (`0.4361%`), raising test PR-AUC above validation PR-AUC for Experiments 3 & 4.
- **Synthetic dataset:** PaySim generates only `TRANSFER` and `CASH_OUT` fraud. **None of these metrics establish real banking production performance.**

## Intended Use & Ethics

- Intended strictly for **advisory risk-scoring research and manual-review workflow demonstrations**.
- Never use for automated financial blocking, account freezing, or live banking deployment without retraining, calibration, fairness audits, and regulatory compliance on proprietary transaction logs.
- Always distinguish statistical SHAP attributions from causal reasons for fraud.
