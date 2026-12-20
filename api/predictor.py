"""Model inference service wrapping a validated saved artifact bundle."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.config import MODEL_PROFILES, SYNTHETIC_DATASET_WARNING, get_settings
from src.evaluation.explainability import ModelExplainer
from src.evaluation.metrics import classify_risk_category
from src.training.artifact import ArtifactValidationError, load_model_bundle

logger = logging.getLogger(__name__)


class FraudPredictorService:
    """Loads the frozen inference pipeline once at startup and serves predictions."""

    def __init__(
        self,
        artifact_path: Optional[Path] = None,
        metadata_path: Optional[Path] = None,
    ) -> None:
        settings = get_settings()
        self.config_error: Optional[str] = None
        if artifact_path is not None and metadata_path is not None:
            self.artifact_path: Optional[Path] = artifact_path
            self.metadata_path: Optional[Path] = metadata_path
            self.model_profile: str = "explicit_path"
        else:
            try:
                art, meta, profile = settings.resolve_active_model_paths()
                self.artifact_path = art
                self.metadata_path = meta
                self.model_profile = profile
            except ValueError as exc:
                self.artifact_path = None
                self.metadata_path = None
                self.model_profile = "invalid"
                self.config_error = str(exc)
                logger.error("Invalid model configuration: %s", exc)

        self.risk_low_max = settings.risk_low_max
        self.risk_medium_max = settings.risk_medium_max
        self.enable_shap = settings.enable_shap_on_single_predict

        self._bundle: Optional[dict[str, Any]] = None
        self._explainer: Optional[ModelExplainer] = None
        self.load_error: Optional[str] = self.config_error

    def load(self) -> bool:
        """Load and validate the saved artifact bundle (never silently switches models)."""
        if self.config_error is not None or self.artifact_path is None:
            self._bundle = None
            self._explainer = None
            self.load_error = self.config_error or "Model artifact path is not configured."
            return False

        try:
            bundle = load_model_bundle(self.artifact_path, self.metadata_path, verify_checksum=True)
            self._bundle = bundle
            self._explainer = ModelExplainer(
                estimator=bundle["estimator"],
                feature_names=bundle["feature_names"],
                background_matrix=bundle.get("background_sample"),
            )
            self.load_error = None
            logger.info(
                "Loaded model artifact '%s' version '%s' profile='%s' feature_mode='%s' (threshold=%.4f, explainer=%s)",
                bundle["model_name"],
                bundle["model_version"],
                self.model_profile,
                bundle["training_metadata"].get("feature_mode", "unknown"),
                bundle["threshold"],
                self._explainer.method_name,
            )
            return True
        except ArtifactValidationError as exc:
            self._bundle = None
            self._explainer = None
            self.load_error = str(exc)
            logger.warning("Model artifact unavailable: %s", exc)
            return False

    @property
    def is_loaded(self) -> bool:
        return self._bundle is not None

    def _require_bundle(self) -> dict[str, Any]:
        if self._bundle is None:
            raise ArtifactValidationError(
                self.load_error
                or "Model artifact is not loaded. Train and save a model before scoring."
            )
        return self._bundle

    @property
    def model_version(self) -> str:
        return str(self._require_bundle()["model_version"])

    @property
    def model_name(self) -> str:
        return str(self._require_bundle()["model_name"])

    @property
    def feature_mode(self) -> Optional[str]:
        if self._bundle is None:
            return None
        return str(self._bundle["training_metadata"].get("feature_mode", "unknown"))

    @property
    def model_warning(self) -> str:
        if self._bundle is None:
            return self.load_error or "No model artifact loaded."
        mode = str(self._bundle["training_metadata"].get("feature_mode", "unknown"))
        if mode in MODEL_PROFILES:
            return MODEL_PROFILES[mode]["warning"]
        if self.model_profile in MODEL_PROFILES:
            return MODEL_PROFILES[self.model_profile]["warning"]
        return str(self._bundle["training_metadata"].get("feature_availability_note", ""))

    @property
    def synthetic_dataset_warning(self) -> str:
        return SYNTHETIC_DATASET_WARNING

    @property
    def threshold(self) -> float:
        return float(self._require_bundle()["threshold"])

    def get_model_info(self) -> dict[str, Any]:
        bundle = self._require_bundle()
        return {
            "model_loaded": True,
            "model_version": bundle["model_version"],
            "model_name": bundle["model_name"],
            "model_profile": self.model_profile,
            "feature_mode": str(bundle["training_metadata"].get("feature_mode", "unknown")),
            "threshold": float(bundle["threshold"]),
            "feature_names": bundle["feature_names"],
            "expected_input_schema": bundle["expected_input_schema"],
            "training_metadata": bundle["training_metadata"],
            "global_feature_importance": bundle["global_feature_importance"],
            "shap_summary": bundle.get("shap_summary", []),
            "model_warning": self.model_warning,
            "synthetic_dataset_warning": self.synthetic_dataset_warning,
        }

    def get_evaluation_metrics(self) -> dict[str, Any]:
        bundle = self._require_bundle()
        return {
            "model_version": bundle["model_version"],
            "model_name": bundle["model_name"],
            "model_profile": self.model_profile,
            "feature_mode": str(bundle["training_metadata"].get("feature_mode", "unknown")),
            "threshold": float(bundle["threshold"]),
            "is_real_paysim": bool(bundle["training_metadata"].get("is_real_paysim", False)),
            "model_warning": self.model_warning,
            "synthetic_dataset_warning": self.synthetic_dataset_warning,
            "evaluation_metrics": bundle["evaluation_metrics"],
        }

    def get_drift_reference_stats(self) -> dict[str, dict[str, float]]:
        if self._bundle is None:
            return {}
        return dict(self._bundle.get("drift_reference_stats", {}))

    def predict_dataframe(
        self,
        df: pd.DataFrame,
        include_explanation: bool = False,
    ) -> tuple[list[dict[str, Any]], float]:
        """Run preprocessor + estimator on a DataFrame of transaction rows."""
        bundle = self._require_bundle()
        t0 = time.perf_counter()

        X_mat = np.asarray(bundle["preprocessor"].transform(df), dtype=np.float32)
        probs = np.clip(bundle["estimator"].predict_proba(X_mat)[:, 1], 0.0, 1.0)
        threshold = float(bundle["threshold"])
        model_version = str(bundle["model_version"])
        model_name = str(bundle["model_name"])
        mode = str(bundle["training_metadata"].get("feature_mode", "unknown"))
        warning = self.model_warning
        total_ms = (time.perf_counter() - t0) * 1000.0

        results: list[dict[str, Any]] = []
        for idx, prob in enumerate(probs):
            p = float(prob)
            item: dict[str, Any] = {
                "fraud_probability": round(p, 6),
                "predicted_class": int(p >= threshold),
                "risk_category": classify_risk_category(
                    p, low_max=self.risk_low_max, medium_max=self.risk_medium_max
                ),
                "applied_threshold": threshold,
                "model_version": model_version,
                "model_name": model_name,
                "model_profile": self.model_profile,
                "feature_mode": mode,
                "model_warning": warning,
                "synthetic_dataset_warning": self.synthetic_dataset_warning,
            }
            if include_explanation and self.enable_shap and self._explainer is not None:
                item["explanation"] = self._explainer.explain_instance(X_mat[idx], top_k=8)
            results.append(item)

        return results, round(total_ms, 3)
