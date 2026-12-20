"""CLI entrypoint for the 4-way PRE_TRANSACTION shortcut ablation study on PaySim."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_data import DatasetNotFoundError
from src.training.shortcut_ablation import run_shortcut_ablation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PRE_TRANSACTION shortcut ablation study on real PaySim data."
    )
    parser.add_argument("--data", type=str, default=None, help="Path to PaySim CSV.")
    parser.add_argument("--nrows", type=int, default=None, help="Optional row limit.")
    parser.add_argument("--quick", action="store_true", help="Fast baseline candidate budget.")
    parser.add_argument("--no-tune", action="store_true", help="Skip XGBoost tuning.")
    parser.add_argument(
        "--threshold-objective",
        choices=["f1", "cost", "recall_at_precision", "precision_at_recall"],
        default="f1",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    args = parse_args()
    try:
        report = run_shortcut_ablation(
            dataset_path=Path(args.data) if args.data else None,
            nrows=args.nrows,
            quick=args.quick,
            run_tuning=not args.no_tune,
            threshold_objective=args.threshold_objective,
            is_real_paysim=True,
        )
    except DatasetNotFoundError as exc:
        print(f"\n[STOPPED] {exc}\n", file=sys.stderr)
        return 2

    print("\n=== PRE_TRANSACTION SHORTCUT ABLATION SUMMARY ===")
    for e in report["experiments"]:
        tm = e["test_metrics"]
        print(
            f"{e['label']:28s} | {e['champion_model']:28s} | "
            f"PR-AUC={tm['pr_auc']:.4f} | ROC-AUC={tm['roc_auc']:.4f} | "
            f"P={tm['precision']:.4f} | R={tm['recall']:.4f} | F1={tm['f1']:.4f} | "
            f"Brier={tm['brier_score']:.6f}"
        )
    print(f"Total runtime: {report['total_runtime_s']:.2f}s | Peak RSS: {report['peak_rss_mb']:.1f} MB")
    print("Report written to: reports/shortcut_ablation.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
