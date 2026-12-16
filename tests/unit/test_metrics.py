"""Unit tests for deterministic churn evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from ml_platform.evaluation.metrics import compute_classification_metrics


def test_compute_classification_metrics_values() -> None:
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_proba = np.array([0.1, 0.2, 0.9, 0.8, 0.6, 0.4])

    metrics = compute_classification_metrics(y_true=y_true, y_proba=y_proba, threshold=0.5)
    assert metrics.confusion_matrix == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    assert np.isclose(metrics.recall, 2 / 3, atol=1e-5)
    assert np.isclose(metrics.precision, 2 / 3, atol=1e-5)
    assert np.isclose(metrics.accuracy, 4 / 6, atol=1e-5)
    assert 0.0 <= metrics.pr_auc <= 1.0
    assert 0.0 <= metrics.roc_auc <= 1.0


def test_compute_metrics_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="empty"):
        compute_classification_metrics(np.array([]), np.array([]))

    with pytest.raises(ValueError, match=r"Mismatch|mismatch"):
        compute_classification_metrics(np.array([0, 1]), np.array([0.5]))

    with pytest.raises(ValueError, match="NaN"):
        compute_classification_metrics(np.array([0, 1]), np.array([0.2, np.nan]))

    with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
        compute_classification_metrics(np.array([0, 1]), np.array([0.2, 1.2]))

    with pytest.raises(ValueError, match="both binary classes"):
        compute_classification_metrics(np.array([0, 0]), np.array([0.1, 0.2]))

    with pytest.raises(ValueError, match="Threshold"):
        compute_classification_metrics(np.array([0, 1]), np.array([0.1, 0.9]), threshold=1.0)
