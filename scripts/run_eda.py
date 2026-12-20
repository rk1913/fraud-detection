"""CLI entrypoint to validate a PaySim CSV and generate EDA report + plots."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.data.load_data import DatasetNotFoundError, load_paysim_data
from src.data.validate_data import validate_paysim_dataframe
from src.evaluation.plots import generate_eda_figures


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Validate PaySim data and generate EDA artifacts.")
    parser.add_argument("--data", type=str, default=None, help="Path to PaySim CSV.")
    parser.add_argument("--nrows", type=int, default=None, help="Optional row limit.")
    args = parser.parse_args()

    settings = get_settings()
    try:
        df = load_paysim_data(path=args.data, nrows=args.nrows, require_target=True)
    except DatasetNotFoundError as exc:
        print(f"\n[ERROR] {exc}\n", file=sys.stderr)
        return 2

    report = validate_paysim_dataframe(df, require_target=True)
    report_path = report.save_json(settings.resolved_reports_dir / "data_quality_report.json")
    figs = generate_eda_figures(df, settings.resolved_figures_dir)

    print(f"Rows: {report.row_count:,} | Columns: {report.column_count}")
    print(f"Fraud rate: {report.fraud_rate * 100:.4f}% ({report.class_distribution})")
    print(f"Duplicates: {report.duplicate_rows:,} | Missing total: {sum(report.missing_values.values()):,}")
    print(f"Saved report: {report_path}")
    print(f"Generated {len(figs)} EDA figures in {settings.resolved_figures_dir}")
    return 0 if report.passed_critical_checks else 1


if __name__ == "__main__":
    raise SystemExit(main())
