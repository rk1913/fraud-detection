"""CLI entrypoint to run the end-to-end training & experiment pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_data import DatasetNotFoundError
from src.training.train import run_training_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Intelligent Fraud Detection models on PaySim.")
    parser.add_argument("--data", type=str, default=None, help="Path to PaySim CSV (overrides DATASET_PATH).")
    parser.add_argument("--nrows", type=int, default=None, help="Optional max rows to load.")
    parser.add_argument("--sample-fraction", type=float, default=None, help="Optional fraction (0,1) to subsample.")
    parser.add_argument("--quick", action="store_true", help="Run fast 4-model baseline comparison.")
    parser.add_argument("--no-tune", action="store_true", help="Skip XGBoost hyperparameter tuning.")
    parser.add_argument(
        "--threshold-objective",
        choices=["f1", "cost", "recall_at_precision", "precision_at_recall"],
        default="f1",
        help="Validation objective for decision threshold selection.",
    )
    parser.add_argument(
        "--feature-mode",
        choices=["pre_transaction", "post_settlement_log"],
        default="post_settlement_log",
        help="Feature availability mode (pre_transaction vs post_settlement_log).",
    )
    parser.add_argument("--version", type=str, default=None, help="Explicit model version tag.")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    args = parse_args()
    try:
        sidecar = run_training_pipeline(
            dataset_path=Path(args.data) if args.data else None,
            nrows=args.nrows,
            sample_fraction=args.sample_fraction,
            quick=args.quick,
            threshold_objective=args.threshold_objective,
            model_version=args.version,
            feature_mode=args.feature_mode,
            run_tuning=not args.no_tune,
        )
    except DatasetNotFoundError as exc:
        print(f"\n[ERROR] {exc}\n", file=sys.stderr)
        return 2

    eval_m = sidecar["evaluation_metrics"]["test_metrics"]
    print("\n=== TRAINING & FINAL TEST SUMMARY ===")
    print(f"Champion model : {sidecar['model_name']} ({sidecar['model_version']})")
    print(f"Frozen threshold: {sidecar['threshold']:.4f}")
    print(f"Test PR-AUC    : {eval_m['pr_auc']:.4f}")
    print(f"Test ROC-AUC   : {eval_m['roc_auc']:.4f}")
    print(f"Test Precision : {eval_m['precision']:.4f}")
    print(f"Test Recall    : {eval_m['recall']:.4f}")
    print(f"Test F1        : {eval_m['f1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
