"""PSI-based numerical, categorical, and prediction drift detection."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from ml_platform.config.settings import MonitoringConfig
from ml_platform.features.preprocessing import ChurnDataCleaner
from ml_platform.monitoring.baseline import ReferenceBaseline

DriftSeverity = Literal["no_drift", "moderate_drift", "significant_drift"]
OverallDriftStatus = Literal[
    "degraded",
    "insufficient_data",
    "baseline_unavailable",
    "no_drift",
    "moderate_drift",
    "significant_drift",
]


class FeatureDriftResult(BaseModel):
    """PSI drift assessment for a single feature."""

    model_config = ConfigDict(extra="forbid")

    feature_name: str
    feature_type: Literal["numerical", "categorical"]
    psi: float
    severity: DriftSeverity
    drifted: bool


class PredictionDriftResult(BaseModel):
    """PSI and rate comparison for predicted churn probabilities."""

    model_config = ConfigDict(extra="forbid")

    psi: float
    severity: DriftSeverity
    drifted: bool
    baseline_positive_rate: float
    current_positive_rate: float
    baseline_mean_probability: float
    current_mean_probability: float


class DriftReport(BaseModel):
    """Aggregated drift evaluation returned by /api/v1/monitoring/drift."""

    model_config = ConfigDict(extra="forbid")

    status: OverallDriftStatus
    sample_count: int
    min_samples_required: int
    drifted_features_count: int
    moderate_drift_features_count: int
    feature_drifts: list[FeatureDriftResult]
    prediction_drift: PredictionDriftResult | None
    thresholds: dict[str, float]
    baseline_info: dict[str, Any] | None


def compute_psi(
    expected_proportions: NDArray[np.float64] | list[float],
    actual_proportions: NDArray[np.float64] | list[float],
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) with epsilon smoothing against zero bins."""
    expected = np.asarray(expected_proportions, dtype=float)
    actual = np.asarray(actual_proportions, dtype=float)
    if expected.shape != actual.shape or expected.size == 0:
        raise ValueError("Expected and actual distributions must have identical non-empty shape.")

    expected_safe = np.clip(expected, eps, None)
    actual_safe = np.clip(actual, eps, None)
    expected_safe = expected_safe / np.sum(expected_safe)
    actual_safe = actual_safe / np.sum(actual_safe)

    psi = float(np.sum((actual_safe - expected_safe) * np.log(actual_safe / expected_safe)))
    return round(max(psi, 0.0), 6)


def _classify_severity(
    psi: float,
    moderate_threshold: float,
    significant_threshold: float,
) -> DriftSeverity:
    if psi > significant_threshold:
        return "significant_drift"
    if psi >= moderate_threshold:
        return "moderate_drift"
    return "no_drift"


def _bucket_numeric_proportions(
    values: NDArray[np.float64],
    cut_points: list[float],
) -> NDArray[np.float64]:
    clean = values[~np.isnan(values)]
    if clean.size == 0:
        return np.ones(len(cut_points) + 1, dtype=float) / (len(cut_points) + 1)
    edges = [-np.inf, *cut_points, np.inf]
    counts, _ = np.histogram(clean, bins=edges)
    return (counts / clean.size).astype(float)


def evaluate_drift(
    baseline: ReferenceBaseline | None,
    current_features_df: pd.DataFrame,
    current_probabilities: NDArray[np.float64],
    config: MonitoringConfig,
    decision_threshold: float = 0.50,
) -> DriftReport:
    """Evaluate numerical, categorical, and prediction drift against reference baseline."""
    thresholds = {
        "moderate_drift_threshold": config.moderate_drift_threshold,
        "numerical_drift_threshold": config.numerical_drift_threshold,
        "categorical_drift_threshold": config.categorical_drift_threshold,
        "prediction_drift_threshold": config.prediction_drift_threshold,
    }
    sample_count = len(current_features_df)
    if baseline is None:
        return DriftReport(
            status="baseline_unavailable",
            sample_count=sample_count,
            min_samples_required=config.min_samples_for_drift,
            drifted_features_count=0,
            moderate_drift_features_count=0,
            feature_drifts=[],
            prediction_drift=None,
            thresholds=thresholds,
            baseline_info=None,
        )

    baseline_info = {
        "dataset_sha256": baseline.dataset_sha256,
        "model_name": baseline.model_name,
        "model_version": baseline.model_version,
        "generated_at_utc": baseline.generated_at_utc,
        "reference_row_count": baseline.row_count,
    }

    if (
        sample_count < config.min_samples_for_drift
        or current_probabilities.size < config.min_samples_for_drift
    ):
        return DriftReport(
            status="insufficient_data",
            sample_count=sample_count,
            min_samples_required=config.min_samples_for_drift,
            drifted_features_count=0,
            moderate_drift_features_count=0,
            feature_drifts=[],
            prediction_drift=None,
            thresholds=thresholds,
            baseline_info=baseline_info,
        )

    numeric_cols = tuple(baseline.numeric_features.keys())
    categorical_cols = tuple(baseline.categorical_features.keys())
    cleaner = ChurnDataCleaner(
        numeric_columns=numeric_cols,
        categorical_columns=categorical_cols,
    )
    cleaned = cleaner.transform(current_features_df)

    feature_drifts: list[FeatureDriftResult] = []
    for col, num_ref in baseline.numeric_features.items():
        arr = pd.to_numeric(cleaned[col], errors="coerce").to_numpy(dtype=float)
        actual_props = _bucket_numeric_proportions(arr, num_ref.cut_points)
        psi = compute_psi(num_ref.bin_proportions, actual_props)
        severity = _classify_severity(
            psi,
            moderate_threshold=config.moderate_drift_threshold,
            significant_threshold=config.numerical_drift_threshold,
        )
        feature_drifts.append(
            FeatureDriftResult(
                feature_name=col,
                feature_type="numerical",
                psi=psi,
                severity=severity,
                drifted=severity == "significant_drift",
            )
        )

    for col, cat_ref in baseline.categorical_features.items():
        series = cleaned[col].fillna("__missing__").astype(str)
        actual_counts = {str(k): int(v) for k, v in series.value_counts().items()}
        total = max(len(series), 1)

        categories = sorted(set(cat_ref.proportions.keys()) | set(actual_counts.keys()))
        expected_vec = [cat_ref.proportions.get(cat, 0.0) for cat in categories]
        actual_vec = [actual_counts.get(cat, 0) / total for cat in categories]
        psi = compute_psi(expected_vec, actual_vec)
        severity = _classify_severity(
            psi,
            moderate_threshold=config.moderate_drift_threshold,
            significant_threshold=config.categorical_drift_threshold,
        )
        feature_drifts.append(
            FeatureDriftResult(
                feature_name=col,
                feature_type="categorical",
                psi=psi,
                severity=severity,
                drifted=severity == "significant_drift",
            )
        )

    pred_ref = baseline.prediction_baseline
    actual_pred_props = _bucket_numeric_proportions(current_probabilities, pred_ref.cut_points)
    pred_psi = compute_psi(pred_ref.bin_proportions, actual_pred_props)
    pred_severity = _classify_severity(
        pred_psi,
        moderate_threshold=config.moderate_drift_threshold,
        significant_threshold=config.prediction_drift_threshold,
    )
    prediction_drift = PredictionDriftResult(
        psi=pred_psi,
        severity=pred_severity,
        drifted=pred_severity == "significant_drift",
        baseline_positive_rate=pred_ref.positive_rate,
        current_positive_rate=round(float(np.mean(current_probabilities >= decision_threshold)), 6),
        baseline_mean_probability=pred_ref.mean_probability,
        current_mean_probability=round(float(np.mean(current_probabilities)), 6),
    )

    drifted_count = sum(1 for f in feature_drifts if f.severity == "significant_drift")
    moderate_count = sum(1 for f in feature_drifts if f.severity == "moderate_drift")

    if drifted_count > 0 or prediction_drift.severity == "significant_drift":
        overall_status: OverallDriftStatus = "significant_drift"
    elif moderate_count > 0 or prediction_drift.severity == "moderate_drift":
        overall_status = "moderate_drift"
    else:
        overall_status = "no_drift"

    return DriftReport(
        status=overall_status,
        sample_count=sample_count,
        min_samples_required=config.min_samples_for_drift,
        drifted_features_count=drifted_count,
        moderate_drift_features_count=moderate_count,
        feature_drifts=feature_drifts,
        prediction_drift=prediction_drift,
        thresholds=thresholds,
        baseline_info=baseline_info,
    )
