"""Unit tests for Phase 2 model validation gates."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.dummy import DummyClassifier

from ml_platform.evaluation.metrics import EvaluationMetrics
from ml_platform.mlops.gates import evaluate_validation_gates
from ml_platform.utils.reproducibility import get_environment_metadata


def _sample_metrics(
    recall: float = 0.78, pr_auc: float = 0.67, roc_auc: float = 0.84
) -> EvaluationMetrics:
    return EvaluationMetrics(
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        recall=recall,
        precision=0.51,
        f1=0.62,
        accuracy=0.74,
        positive_rate=0.26,
        predicted_positive_rate=0.40,
        threshold=0.5,
        confusion_matrix={"tn": 75, "fp": 28, "fn": 8, "tp": 29},
        classification_report={},
    )


def _valid_lineage() -> dict[str, Any]:
    return {
        "dataset_sha256": "abc123",
        "seed": 42,
        "training_config": {"seed": 42},
        "environment": get_environment_metadata(),
    }


def _log_dummy_model(tmp_path: Path) -> tuple[str, str, pd.DataFrame]:
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    exp_id = mlflow.create_experiment(
        "gate-test-exp",
        artifact_location=(tmp_path / "artifacts").resolve().as_uri(),
    )
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [0.1, 0.2, 0.3, 0.4]})
    y = [0, 1, 0, 1]
    clf = DummyClassifier(strategy="prior").fit(X, y)
    with mlflow.start_run(experiment_id=exp_id):
        info = mlflow.sklearn.log_model(clf, artifact_path="model")
        model_uri = str(info.model_uri)
    return tracking_uri, model_uri, X


def test_validation_gates_pass_for_valid_model(tmp_path: Path) -> None:
    tracking_uri, model_uri, X = _log_dummy_model(tmp_path)
    report = evaluate_validation_gates(
        test_metrics=_sample_metrics(),
        min_recall_floor=0.50,
        model_uri=model_uri,
        representative_input=X,
        lineage_metadata=_valid_lineage(),
        tracking_uri=tracking_uri,
    )
    assert report.passed is True
    assert report.failure_reasons == []
    assert len(report.gates) == 4


def test_validation_gates_fail_on_low_recall(tmp_path: Path) -> None:
    tracking_uri, model_uri, X = _log_dummy_model(tmp_path)
    report = evaluate_validation_gates(
        test_metrics=_sample_metrics(recall=0.35),
        min_recall_floor=0.50,
        model_uri=model_uri,
        representative_input=X,
        lineage_metadata=_valid_lineage(),
        tracking_uri=tracking_uri,
    )
    assert report.passed is False
    assert any(g.gate_name == "gate_1_recall" and not g.passed for g in report.gates)


def test_validation_gates_fail_on_invalid_metrics(tmp_path: Path) -> None:
    tracking_uri, model_uri, X = _log_dummy_model(tmp_path)
    report = evaluate_validation_gates(
        test_metrics=_sample_metrics(pr_auc=float("nan")),
        min_recall_floor=0.50,
        model_uri=model_uri,
        representative_input=X,
        lineage_metadata=_valid_lineage(),
        tracking_uri=tracking_uri,
    )
    assert report.passed is False
    assert any(g.gate_name == "gate_2_metric_sanity" and not g.passed for g in report.gates)


def test_validation_gates_fail_on_bad_model_uri(tmp_path: Path) -> None:
    tracking_uri, _, X = _log_dummy_model(tmp_path)
    report = evaluate_validation_gates(
        test_metrics=_sample_metrics(),
        min_recall_floor=0.50,
        model_uri="runs:/nonexistent_run_id/model",
        representative_input=X,
        lineage_metadata=_valid_lineage(),
        tracking_uri=tracking_uri,
    )
    assert report.passed is False
    assert any(g.gate_name == "gate_3_artifact_validity" and not g.passed for g in report.gates)


def test_validation_gates_fail_on_missing_metadata(tmp_path: Path) -> None:
    tracking_uri, model_uri, X = _log_dummy_model(tmp_path)
    report = evaluate_validation_gates(
        test_metrics=_sample_metrics(),
        min_recall_floor=0.50,
        model_uri=model_uri,
        representative_input=X,
        lineage_metadata={"dataset_sha256": "", "seed": None},
        tracking_uri=tracking_uri,
    )
    assert report.passed is False
    assert any(
        g.gate_name == "gate_4_reproducibility_metadata" and not g.passed for g in report.gates
    )
