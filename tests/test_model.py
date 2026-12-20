"""Tests for artifact validation, checksum security, prediction range, and determinism."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from api.predictor import FraudPredictorService
from src.data.load_data import DatasetNotFoundError
from src.evaluation.metrics import compute_classification_metrics, optimize_threshold
from src.training.ablation import run_ablation_pipeline
from src.training.artifact import ArtifactValidationError, load_model_bundle


def test_ablation_refuses_missing_dataset(tmp_path: Path) -> None:
    missing = tmp_path / "missing_paysim.csv"
    with pytest.raises(DatasetNotFoundError) as exc:
        run_ablation_pipeline(
            dataset_path=missing,
            base_reports_dir=tmp_path / "reports",
            base_artifacts_dir=tmp_path / "artifacts",
        )
    assert str(missing) in str(exc.value)


def test_ablation_runner_uses_identical_split_and_separate_artifacts(
    tmp_path: Path,
    test_only_fixture_csv: Path,
) -> None:
    rep_dir = tmp_path / "reports"
    art_dir = tmp_path / "artifacts"
    report = run_ablation_pipeline(
        dataset_path=test_only_fixture_csv,
        quick=True,
        run_tuning=False,
        is_real_paysim=False,
        base_reports_dir=rep_dir,
        base_artifacts_dir=art_dir,
    )
    assert report["is_real_paysim"] is False
    pre = report["modes"]["pre_transaction"]
    post = report["modes"]["post_settlement_log"]
    assert post["feature_count"] > pre["feature_count"]
    assert (rep_dir / "ablation_comparison.json").is_file()
    assert (rep_dir / "feature_mode_ablation.md").is_file()
    assert (art_dir / "pre_transaction" / "fraud_model_bundle.joblib").is_file()
    assert (art_dir / "post_settlement_log" / "fraud_model_bundle.joblib").is_file()
    assert (rep_dir / "ablation" / "pre_transaction" / "evaluation_report.json").is_file()
    assert (rep_dir / "ablation" / "post_settlement_log" / "evaluation_report.json").is_file()
    assert len(pre["top_shap_features"]) > 0
    assert len(post["top_shap_features"]) > 0


def test_saved_bundle_loads_and_validates(trained_test_bundle_paths: dict[str, Path]) -> None:
    bundle = load_model_bundle(
        trained_test_bundle_paths["artifact_path"],
        trained_test_bundle_paths["metadata_path"],
        verify_checksum=True,
    )
    assert bundle["model_version"] == "test-fixture-v1"
    assert 0.0 < bundle["threshold"] < 1.0
    assert bundle["training_metadata"]["is_real_paysim"] is False
    assert (trained_test_bundle_paths["reports_dir"] / "experiment_comparison.csv").is_file()
    assert (trained_test_bundle_paths["reports_dir"] / "evaluation_report.json").is_file()
    assert (trained_test_bundle_paths["figures_dir"] / "test_confusion_matrix.png").is_file()


def test_corrupted_artifact_refused(tmp_path: Path, trained_test_bundle_paths: dict[str, Path]) -> None:
    fake_art = tmp_path / "tampered.joblib"
    fake_art.write_bytes(b"corrupted-bytes")
    with pytest.raises(ArtifactValidationError):
        load_model_bundle(fake_art, trained_test_bundle_paths["metadata_path"], verify_checksum=True)


def test_predictor_probability_range_and_determinism(
    trained_test_bundle_paths: dict[str, Path],
    test_only_fixture_df,
) -> None:
    service = FraudPredictorService(
        artifact_path=trained_test_bundle_paths["artifact_path"],
        metadata_path=trained_test_bundle_paths["metadata_path"],
    )
    assert service.load() is True
    sample = test_only_fixture_df.drop(columns=["isFraud", "isFlaggedFraud"]).head(10)
    preds_1, _ = service.predict_dataframe(sample, include_explanation=True)
    preds_2, _ = service.predict_dataframe(sample, include_explanation=False)

    assert len(preds_1) == 10
    for p1, p2 in zip(preds_1, preds_2):
        assert 0.0 <= p1["fraud_probability"] <= 1.0
        assert p1["fraud_probability"] == p2["fraud_probability"]
        assert p1["predicted_class"] in (0, 1)
        assert p1["risk_category"] in ("LOW", "MEDIUM", "HIGH")
        assert "explanation" in p1
        assert len(p1["explanation"]["top_features"]) > 0


def test_threshold_optimization_and_metrics() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0], dtype=np.int8)
    y_prob = np.array([0.05, 0.1, 0.2, 0.15, 0.85, 0.9, 0.4, 0.7, 0.12, 0.08])
    res = optimize_threshold(y_true, y_prob, objective="f1")
    assert 0.0 < res["best_threshold"] < 1.0
    m = compute_classification_metrics(y_true, y_prob, threshold=res["best_threshold"])
    assert m["pr_auc"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["f1"] == 1.0
