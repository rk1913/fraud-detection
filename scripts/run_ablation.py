"""CLI entrypoint for the controlled PRE_TRANSACTION vs POST_SETTLEMENT_LOG ablation.

Verifies the real PaySim CSV exists and passes integrity checks BEFORE training.
Stops immediately with exit code 2 if the dataset is missing.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_data import DatasetNotFoundError
from src.training.ablation import run_ablation_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run controlled PRE_TRANSACTION vs POST_SETTLEMENT_LOG ablation on PaySim."
    )
    parser.add_argument("--data", type=str, default=None, help="Path to real PaySim CSV.")
    parser.add_argument("--nrows", type=int, default=None, help="Optional row limit.")
    parser.add_argument("--sample-fraction", type=float, default=None, help="Optional fraction (0,1) to subsample.")
    parser.add_argument("--quick", action="store_true", help="Run fast 4-model baseline comparison per mode.")
    parser.add_argument("--no-tune", action="store_true", help="Skip XGBoost hyperparameter tuning.")
    parser.add_argument(
        "--threshold-objective",
        choices=["f1", "cost", "recall_at_precision", "precision_at_recall"],
        default="f1",
        help="Validation-only threshold optimization objective.",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    args = parse_args()
    try:
        report = run_ablation_pipeline(
            dataset_path=Path(args.data) if args.data else None,
            nrows=args.nrows,
            sample_fraction=args.sample_fraction,
            quick=args.quick,
            threshold_objective=args.threshold_objective,
            run_tuning=not args.no_tune,
            is_real_paysim=True,
        )
    except DatasetNotFoundError as exc:
        print(f"\n[STOPPED] {exc}\n", file=sys.stderr)
        return 2

    pre = report["modes"]["pre_transaction"]
    post = report["modes"]["post_settlement_log"]
    print("\n=== FEATURE MODE ABLATION SUMMARY ===")
    print(f"PRE_TRANSACTION     | {pre['model_name']} | PR-AUC={pre['test_pr_auc']:.4f} | F1={pre['test_f1']:.4f} | Brier={pre['test_brier_score']:.6f}")
    print(f"POST_SETTLEMENT_LOG | {post['model_name']} | PR-AUC={post['test_pr_auc']:.4f} | F1={post['test_f1']:.4f} | Brier={post['test_brier_score']:.6f}")
    print("Report written to: reports/feature_mode_ablation.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
