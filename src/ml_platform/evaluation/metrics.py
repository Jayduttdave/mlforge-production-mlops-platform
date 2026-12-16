"""Deterministic classification metrics for imbalanced churn evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class EvaluationMetrics:
    """Structured binary churn evaluation metrics."""

    pr_auc: float
    roc_auc: float
    recall: float
    precision: float
    f1: float
    accuracy: float
    positive_rate: float
    predicted_positive_rate: float
    threshold: float
    confusion_matrix: dict[str, int]
    classification_report: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_classification_metrics(
    y_true: NDArray[np.int_],
    y_proba: NDArray[np.float64],
    threshold: float = 0.5,
) -> EvaluationMetrics:
    """Compute churn evaluation metrics with PR-AUC and Recall prioritized."""
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"Threshold must be strictly between 0 and 1, got {threshold}.")

    y_true_arr = np.asarray(y_true, dtype=int)
    y_proba_arr = np.asarray(y_proba, dtype=float)

    if y_true_arr.size == 0 or y_proba_arr.size == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")
    if y_true_arr.shape[0] != y_proba_arr.shape[0]:
        raise ValueError(
            f"Shape mismatch: y_true has {y_true_arr.shape[0]} rows, "
            f"y_proba has {y_proba_arr.shape[0]} rows."
        )
    if np.any(np.isnan(y_proba_arr)):
        raise ValueError("Predicted probabilities contain NaN values.")
    if np.any((y_proba_arr < 0.0) | (y_proba_arr > 1.0)):
        raise ValueError("Predicted probabilities must lie within [0.0, 1.0].")
    unique_classes = np.unique(y_true_arr)
    if unique_classes.size < 2 or not set(unique_classes.tolist()).issubset({0, 1}):
        raise ValueError("y_true must contain both binary classes {0, 1} for ROC-AUC/PR-AUC.")

    y_pred = (y_proba_arr >= threshold).astype(int)

    pr_auc = float(average_precision_score(y_true_arr, y_proba_arr))
    roc_auc = float(roc_auc_score(y_true_arr, y_proba_arr))
    recall = float(recall_score(y_true_arr, y_pred, zero_division=0))
    precision = float(precision_score(y_true_arr, y_pred, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred, zero_division=0))
    accuracy = float(accuracy_score(y_true_arr, y_pred))

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    report = classification_report(
        y_true_arr,
        y_pred,
        target_names=["no_churn", "churn"],
        output_dict=True,
        zero_division=0,
    )

    return EvaluationMetrics(
        pr_auc=round(pr_auc, 6),
        roc_auc=round(roc_auc, 6),
        recall=round(recall, 6),
        precision=round(precision, 6),
        f1=round(f1, 6),
        accuracy=round(accuracy, 6),
        positive_rate=round(float(np.mean(y_true_arr)), 6),
        predicted_positive_rate=round(float(np.mean(y_pred)), 6),
        threshold=threshold,
        confusion_matrix={
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        classification_report=report,
    )
