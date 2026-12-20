"""CLI entrypoint to evaluate a saved model artifact bundle."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.data.load_data import DatasetNotFoundError
from src.training.evaluate import evaluate_saved_model


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Evaluate saved fraud model artifact.")
    parser.add_argument("--data", type=str, default=None, help="Path to PaySim CSV.")
    parser.add_argument("--nrows", type=int, default=None, help="Optional row limit.")
    args = parser.parse_args()

    settings = get_settings()
    output_json = settings.resolved_reports_dir / "re_evaluation_report.json"
    try:
        result = evaluate_saved_model(
            dataset_path=Path(args.data) if args.data else None,
            nrows=args.nrows,
            output_json=output_json,
        )
    except DatasetNotFoundError as exc:
        print(f"\n[ERROR] {exc}\n", file=sys.stderr)
        return 2

    print(json.dumps(result["metrics"], indent=2))
    print(f"Saved evaluation report to {output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
