"""Model validation gates executed before approving a registered MLflow model."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from ml_platform.evaluation.metrics import EvaluationMetrics

REQUIRED_ENV_KEYS = (
    "python_version",
    "platform",
    "mlflow_version",
    "numpy_version",
    "pandas_version",
    "scikit_learn_version",
    "xgboost_version",
)


@dataclass(frozen=True)
class GateCheckResult:
    """Result of an individual model validation gate."""

    gate_name: str
    passed: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelValidationReport:
    """Aggregated outcome across all Phase 2 model validation gates."""

    passed: bool
    gates: list[GateCheckResult]
    failure_reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "gates": [g.to_dict() for g in self.gates],
            "failure_reasons": self.failure_reasons,
        }


def _check_recall_gate(test_metrics: EvaluationMetrics, min_recall_floor: float) -> GateCheckResult:
    passed = math.isfinite(test_metrics.recall) and test_metrics.recall >= min_recall_floor
    reason = (
        f"test_recall={test_metrics.recall:.4f} >= min_recall_floor={min_recall_floor:.4f}"
        if passed
        else f"test_recall={test_metrics.recall:.4f} < min_recall_floor={min_recall_floor:.4f}"
    )
    return GateCheckResult(gate_name="gate_1_recall", passed=passed, reason=reason)


def _check_metric_sanity_gate(test_metrics: EvaluationMetrics) -> GateCheckResult:
    checks = {
        "pr_auc": test_metrics.pr_auc,
        "roc_auc": test_metrics.roc_auc,
        "recall": test_metrics.recall,
    }
    invalid = [
        f"{name}={value}"
        for name, value in checks.items()
        if not math.isfinite(value) or value < 0.0 or value > 1.0
    ]
    if test_metrics.pr_auc <= 0.0 or test_metrics.roc_auc <= 0.0:
        invalid.append("pr_auc and roc_auc must be strictly positive")

    passed = len(invalid) == 0
    reason = (
        "All required metrics (PR-AUC, ROC-AUC, Recall) are finite and within valid bounds."
        if passed
        else f"Invalid metrics detected: {', '.join(invalid)}"
    )
    return GateCheckResult(gate_name="gate_2_metric_sanity", passed=passed, reason=reason)


def _check_artifact_validity_gate(
    model_uri: str,
    representative_input: pd.DataFrame,
    tracking_uri: str | None = None,
) -> GateCheckResult:
    if representative_input.empty:
        return GateCheckResult(
            gate_name="gate_3_artifact_validity",
            passed=False,
            reason="Representative input example is empty.",
        )
    try:
        if tracking_uri is not None:
            mlflow.set_tracking_uri(tracking_uri)
        loaded_model = mlflow.sklearn.load_model(model_uri)
        if hasattr(loaded_model, "predict_proba"):
            outputs = np.asarray(loaded_model.predict_proba(representative_input), dtype=float)
            probs = outputs[:, 1] if outputs.ndim == 2 else outputs
        else:
            probs = np.asarray(loaded_model.predict(representative_input), dtype=float)

        if probs.shape[0] != len(representative_input):
            return GateCheckResult(
                gate_name="gate_3_artifact_validity",
                passed=False,
                reason=(
                    f"Prediction row count {probs.shape[0]} does not match "
                    f"input row count {len(representative_input)}."
                ),
            )
        if np.any(np.isnan(probs)) or np.any((probs < 0.0) | (probs > 1.0)):
            return GateCheckResult(
                gate_name="gate_3_artifact_validity",
                passed=False,
                reason="Loaded MLflow model produced NaN or out-of-range predictions.",
            )
    except Exception as exc:
        return GateCheckResult(
            gate_name="gate_3_artifact_validity",
            passed=False,
            reason=f"Failed to load or predict with MLflow model '{model_uri}': {exc}",
        )

    return GateCheckResult(
        gate_name="gate_3_artifact_validity",
        passed=True,
        reason=f"Loaded '{model_uri}' and verified valid predictions on {len(representative_input)} rows.",
    )


def _check_reproducibility_metadata_gate(lineage_metadata: dict[str, Any]) -> GateCheckResult:
    missing: list[str] = []
    dataset_sha = lineage_metadata.get("dataset_sha256")
    if not isinstance(dataset_sha, str) or not dataset_sha.strip():
        missing.append("dataset_sha256")

    seed = lineage_metadata.get("seed")
    if seed is None or not isinstance(seed, int):
        missing.append("seed")

    training_config = lineage_metadata.get("training_config")
    if not isinstance(training_config, dict) or len(training_config) == 0:
        missing.append("training_config")

    env = lineage_metadata.get("environment")
    if not isinstance(env, dict):
        missing.append("environment")
    else:
        for env_key in REQUIRED_ENV_KEYS:
            val = env.get(env_key)
            if not isinstance(val, str) or not val.strip():
                missing.append(f"environment.{env_key}")

    passed = len(missing) == 0
    reason = (
        "All required reproducibility metadata fields are present."
        if passed
        else f"Missing or empty reproducibility metadata: {', '.join(missing)}"
    )
    return GateCheckResult(
        gate_name="gate_4_reproducibility_metadata", passed=passed, reason=reason
    )


def evaluate_validation_gates(
    test_metrics: EvaluationMetrics,
    min_recall_floor: float,
    model_uri: str,
    representative_input: pd.DataFrame,
    lineage_metadata: dict[str, Any],
    tracking_uri: str | None = None,
) -> ModelValidationReport:
    """Run all Phase 2 validation gates before promoting a model to @approved."""
    gates = [
        _check_recall_gate(test_metrics=test_metrics, min_recall_floor=min_recall_floor),
        _check_metric_sanity_gate(test_metrics=test_metrics),
        _check_artifact_validity_gate(
            model_uri=model_uri,
            representative_input=representative_input,
            tracking_uri=tracking_uri,
        ),
        _check_reproducibility_metadata_gate(lineage_metadata=lineage_metadata),
    ]
    failure_reasons = [g.reason for g in gates if not g.passed]
    return ModelValidationReport(
        passed=len(failure_reasons) == 0,
        gates=gates,
        failure_reasons=failure_reasons,
    )
