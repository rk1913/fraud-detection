"""Unit tests for the 4-way PRE_TRANSACTION shortcut ablation study."""

from __future__ import annotations

from pathlib import Path

from src.training.shortcut_ablation import SHORTCUT_EXPERIMENTS, run_shortcut_ablation


def test_shortcut_feature_sets_are_strict_subsets() -> None:
    by_id = {e["id"]: e for e in SHORTCUT_EXPERIMENTS}
    assert set(by_id) == {
        "baseline",
        "remove_full_balance_match",
        "remove_balance_draining",
        "strict_pre_transaction",
    }
    base = set(by_id["baseline"]["numeric_features"])
    assert len(base) == 16

    rem_match = set(by_id["remove_full_balance_match"]["numeric_features"])
    assert "amount_equals_old_balance_org" not in rem_match
    assert len(rem_match) == 15

    rem_drain = set(by_id["remove_balance_draining"]["numeric_features"])
    for forbidden in (
        "amount_equals_old_balance_org",
        "amount_exceeds_old_balance_org",
        "org_balance_was_zero",
        "amount_to_old_balance_org_ratio",
    ):
        assert forbidden not in rem_drain
    assert len(rem_drain) == 12

    strict = set(by_id["strict_pre_transaction"]["numeric_features"])
    assert strict == {
        "amount",
        "oldbalanceOrg",
        "oldbalanceDest",
        "hour_of_day",
        "hour_sin",
        "hour_cos",
    }
    assert strict.issubset(rem_drain)


def test_shortcut_ablation_runner_on_fixture(
    tmp_path: Path,
    test_only_fixture_csv: Path,
) -> None:
    rep_dir = tmp_path / "reports"
    art_dir = tmp_path / "artifacts"
    report = run_shortcut_ablation(
        dataset_path=test_only_fixture_csv,
        quick=True,
        run_tuning=False,
        is_real_paysim=False,
        base_reports_dir=rep_dir,
        base_artifacts_dir=art_dir,
    )
    assert len(report["experiments"]) == 4
    assert (rep_dir / "shortcut_ablation.json").is_file()
    assert (rep_dir / "shortcut_ablation.md").is_file()
    assert (rep_dir / "figures" / "shortcut_ablation" / "shortcut_ablation_metrics.png").is_file()
    assert (rep_dir / "figures" / "shortcut_ablation" / "shortcut_ablation_f1_brier.png").is_file()
    assert (rep_dir / "figures" / "shortcut_ablation" / "shortcut_ablation_deltas.png").is_file()
    for e in report["experiments"]:
        assert (art_dir / e["id"] / "model_metadata.json").is_file()
        assert e["peak_rss_mb"] > 0
        assert "delta_vs_baseline" in e
