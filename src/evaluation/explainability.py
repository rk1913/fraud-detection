"""Model explainability using SHAP and native feature importances.

Important distinction:
SHAP values quantify how much each input feature shifted the model's log-odds or
probability output relative to a baseline reference. They are statistical model
explanations, NOT causal claims about why fraud occurred.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)

EXPLANATION_DISCLAIMER = (
    "Feature contributions reflect how each input shifted this model's output relative "
    "to its baseline prediction. They explain model behavior, not causal reasons for fraud."
)


def extract_global_feature_importance(
    estimator: Any,
    feature_names: list[str],
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Extract normalized global feature importance from tree or linear estimators."""
    raw_values: Optional[np.ndarray] = None
    method = "unavailable"

    if hasattr(estimator, "feature_importances_"):
        raw_values = np.asarray(estimator.feature_importances_, dtype=np.float64)
        method = "model_feature_importances"
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=np.float64)
        raw_values = np.abs(coef.ravel())
        method = "abs_linear_coefficients"

    if raw_values is None or len(raw_values) != len(feature_names):
        return []

    total = float(np.sum(np.abs(raw_values)))
    norm_values = raw_values / total if total > 0 else raw_values
    order = np.argsort(np.abs(norm_values))[::-1][:top_k]

    return [
        {
            "feature": feature_names[idx],
            "importance": round(float(norm_values[idx]), 6),
            "raw_importance": round(float(raw_values[idx]), 6),
            "method": method,
        }
        for idx in order
    ]


class ModelExplainer:
    """Computes fast, bounded single-row and summary SHAP explanations."""

    def __init__(
        self,
        estimator: Any,
        feature_names: list[str],
        background_matrix: Optional[np.ndarray] = None,
    ) -> None:
        self.estimator = estimator
        self.feature_names = feature_names
        self.background_matrix = background_matrix
        self._shap_explainer: Any = None
        self._explainer_kind: str = "fallback"
        self._init_explainer()

    def _init_explainer(self) -> None:
        try:
            import shap  # noqa: PLC0415
        except ImportError:
            logger.warning("SHAP is not installed; using linear/global fallback explanations.")
            return

        cls_name = type(self.estimator).__name__
        try:
            if any(k in cls_name for k in ("XGB", "RandomForest", "DecisionTree", "GradientBoosting")):
                self._shap_explainer = shap.TreeExplainer(self.estimator)
                self._explainer_kind = "shap_tree"
            elif "LogisticRegression" in cls_name and self.background_matrix is not None:
                bg = self.background_matrix[: min(200, len(self.background_matrix))]
                self._shap_explainer = shap.LinearExplainer(self.estimator, bg)
                self._explainer_kind = "shap_linear"
            else:
                self._explainer_kind = "fallback"
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.warning("Could not initialize SHAP explainer for %s: %s", cls_name, exc)
            self._shap_explainer = None
            self._explainer_kind = "fallback"

    @property
    def method_name(self) -> str:
        return self._explainer_kind

    def _extract_positive_class_shap(self, shap_values: Any, n_rows: int) -> np.ndarray:
        """Normalize SHAP output shapes across binary XGBoost/sklearn versions."""
        if isinstance(shap_values, list):
            arr = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0], dtype=np.float64)
        else:
            arr = np.asarray(shap_values, dtype=np.float64)
            if arr.ndim == 3 and arr.shape[-1] == 2:
                arr = arr[:, :, 1]
        if arr.ndim == 1:
            arr = arr.reshape(n_rows, -1)
        return arr

    def _extract_base_value(self) -> float:
        if self._shap_explainer is None:
            return 0.0
        ev = getattr(self._shap_explainer, "expected_value", 0.0)
        arr = np.asarray(ev, dtype=np.float64).ravel()
        if len(arr) >= 2:
            return float(arr[1])
        if len(arr) == 1:
            return float(arr[0])
        return 0.0

    def compute_shap_matrix(self, X_matrix: np.ndarray) -> Optional[np.ndarray]:
        """Compute SHAP contribution matrix for a bounded sample of rows."""
        if self._shap_explainer is None:
            return None
        try:
            values = self._shap_explainer.shap_values(X_matrix)
            return self._extract_positive_class_shap(values, len(X_matrix))
        except Exception as exc:  # pragma: no cover
            logger.warning("SHAP computation failed: %s", exc)
            return None

    def explain_instance(
        self,
        x_row: np.ndarray,
        top_k: int = 8,
    ) -> dict[str, Any]:
        """Explain a single preprocessed transaction vector (shape 1 x n_features)."""
        row_2d = np.asarray(x_row, dtype=np.float64).reshape(1, -1)

        shap_mat = self.compute_shap_matrix(row_2d)
        if shap_mat is not None and shap_mat.shape[1] == len(self.feature_names):
            contrib = shap_mat[0]
            base_value = self._extract_base_value()
            order = np.argsort(np.abs(contrib))[::-1][:top_k]
            top_features = [
                {
                    "feature": self.feature_names[idx],
                    "feature_value": round(float(row_2d[0, idx]), 6),
                    "contribution": round(float(contrib[idx]), 6),
                    "direction": "increases_risk" if contrib[idx] >= 0 else "decreases_risk",
                }
                for idx in order
            ]
            return {
                "method": self._explainer_kind,
                "base_value": round(base_value, 6),
                "top_features": top_features,
                "disclaimer": EXPLANATION_DISCLAIMER,
            }

        # Fallback: linear coefficient * value or global importance proxy
        if hasattr(self.estimator, "coef_"):
            coef = np.asarray(self.estimator.coef_, dtype=np.float64).ravel()
            contrib = coef * row_2d[0]
            order = np.argsort(np.abs(contrib))[::-1][:top_k]
            return {
                "method": "linear_coef_times_value",
                "base_value": round(float(np.asarray(self.estimator.intercept_).ravel()[0]), 6),
                "top_features": [
                    {
                        "feature": self.feature_names[idx],
                        "feature_value": round(float(row_2d[0, idx]), 6),
                        "contribution": round(float(contrib[idx]), 6),
                        "direction": "increases_risk" if contrib[idx] >= 0 else "decreases_risk",
                    }
                    for idx in order
                ],
                "disclaimer": EXPLANATION_DISCLAIMER,
            }

        global_imp = extract_global_feature_importance(self.estimator, self.feature_names, top_k=top_k)
        return {
            "method": "global_importance_fallback",
            "base_value": 0.0,
            "top_features": [
                {
                    "feature": item["feature"],
                    "feature_value": round(
                        float(row_2d[0, self.feature_names.index(item["feature"])]), 6
                    ),
                    "contribution": item["importance"],
                    "direction": "global_importance",
                }
                for item in global_imp
            ],
            "disclaimer": EXPLANATION_DISCLAIMER,
        }
