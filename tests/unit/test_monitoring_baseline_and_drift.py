"""Unit tests for Phase 7 reference baseline, PSI drift detection, and bounded storage."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml_platform.config.settings import MonitoringConfig, TrainingConfig
from ml_platform.data.schema import DatasetSchema
from ml_platform.monitoring.baseline import (
    generate_reference_baseline,
    load_reference_baseline,
    save_reference_baseline,
)
from ml_platform.monitoring.drift import compute_psi, evaluate_drift
from ml_platform.monitoring.store import BoundedMonitoringStore
from ml_platform.training.train import run_training


def test_reference_baseline_generation_and_roundtrip(
    fast_training_config: TrainingConfig,
    synthetic_churn_df: pd.DataFrame,
    default_schema: DatasetSchema,
    tmp_path: Path,
) -> None:
    result = run_training(fast_training_config)
    pipeline = joblib.load(result.artifacts.model_path)
    baseline = generate_reference_baseline(
        df=synthetic_churn_df,
        schema=default_schema,
        model_pipeline=pipeline,
        dataset_sha256="abc123sha",
        model_name="MLForge-Churn-Model",
        model_version="2",
        psi_bins=10,
    )

    assert baseline.dataset_sha256 == "abc123sha"
    assert baseline.model_name == "MLForge-Churn-Model"
    assert baseline.model_version == "2"
    assert baseline.row_count == len(synthetic_churn_df)
    assert len(baseline.feature_names) == 19
    assert "customerID" not in baseline.feature_names
    assert "Churn" not in baseline.feature_names
    assert {"tenure", "MonthlyCharges", "TotalCharges"} == set(baseline.numeric_features.keys())
    assert baseline.prediction_baseline.positive_rate >= 0.0
    assert baseline.prediction_baseline.positive_rate <= 1.0

    saved_path = save_reference_baseline(baseline, tmp_path / "reference_baseline.json")
    loaded = load_reference_baseline(saved_path)
    assert loaded.model_dump() == baseline.model_dump()


def test_psi_calculation_and_drift_states(
    fast_training_config: TrainingConfig,
    synthetic_churn_df: pd.DataFrame,
    default_schema: DatasetSchema,
) -> None:
    assert compute_psi([0.5, 0.5], [0.5, 0.5]) == 0.0
    assert compute_psi([0.8, 0.2], [0.1, 0.9]) > 0.20

    result = run_training(fast_training_config)
    pipeline = joblib.load(result.artifacts.model_path)
    baseline = generate_reference_baseline(
        df=synthetic_churn_df,
        schema=default_schema,
        model_pipeline=pipeline,
        dataset_sha256="abc123sha",
        model_name="MLForge-Churn-Model",
        model_version="2",
    )
    cfg = MonitoringConfig(min_samples_for_drift=30)

    # Unavailable baseline returns explicit safe status
    missing_report = evaluate_drift(
        baseline=None,
        current_features_df=synthetic_churn_df.drop(columns=["customerID", "Churn"]),
        current_probabilities=np.full(len(synthetic_churn_df), 0.3),
        config=cfg,
    )
    assert missing_report.status == "baseline_unavailable"

    # Insufficient sample count does not falsely report no_drift
    small_df = synthetic_churn_df.drop(columns=["customerID", "Churn"]).iloc[:10].copy()
    small_probs = pipeline.predict_proba(small_df)[:, 1]
    insufficient_report = evaluate_drift(
        baseline=baseline,
        current_features_df=small_df,
        current_probabilities=small_probs,
        config=cfg,
    )
    assert insufficient_report.status == "insufficient_data"
    assert insufficient_report.sample_count == 10
    assert insufficient_report.min_samples_required == 30

    # Same reference sample produces no_drift
    same_df = synthetic_churn_df.drop(columns=["customerID", "Churn"]).copy()
    same_probs = pipeline.predict_proba(same_df)[:, 1]
    no_drift_report = evaluate_drift(
        baseline=baseline,
        current_features_df=same_df,
        current_probabilities=same_probs,
        config=cfg,
    )
    assert no_drift_report.status == "no_drift"
    assert no_drift_report.drifted_features_count == 0
    assert no_drift_report.prediction_drift is not None
    assert no_drift_report.prediction_drift.drifted is False

    # Heavily shifted numerical, categorical, and predicted probability distributions trigger significant_drift
    drifted_df = synthetic_churn_df.drop(columns=["customerID", "Churn"]).iloc[:120].copy()
    drifted_df["tenure"] = 1
    drifted_df["MonthlyCharges"] = 115.0
    drifted_df["Contract"] = "Month-to-month"
    drifted_df["PaymentMethod"] = "Electronic check"
    drifted_probs = np.full(len(drifted_df), 0.92, dtype=float)

    drift_report = evaluate_drift(
        baseline=baseline,
        current_features_df=drifted_df,
        current_probabilities=drifted_probs,
        config=cfg,
    )
    assert drift_report.status == "significant_drift"
    assert drift_report.drifted_features_count >= 1
    assert drift_report.prediction_drift is not None
    assert drift_report.prediction_drift.drifted is True


def test_bounded_monitoring_store_retention_and_anonymization(
    tmp_path: Path,
    synthetic_churn_df: pd.DataFrame,
) -> None:
    db_path = tmp_path / "monitoring.db"
    store = BoundedMonitoringStore(db_path=db_path, max_records=10)

    sample_df = synthetic_churn_df.iloc[:25].copy()
    rows = sample_df.to_dict(orient="records")  # deliberately includes customerID and Churn
    probs = [0.8 if i % 2 == 0 else 0.2 for i in range(25)]
    preds = [1 if p >= 0.5 else 0 for p in probs]

    store.record_predictions(
        model_name="MLForge-Churn-Model",
        model_version="2",
        endpoint="/api/v1/predict/batch",
        batch_size=25,
        latency_ms=14.2,
        feature_rows=rows,
        probabilities=probs,
        predictions=preds,
    )

    summary = store.get_summary(
        window_size=5,
        default_model_name="MLForge-Churn-Model",
        default_model_version="2",
    )
    assert summary.total_predictions == 10
    assert summary.current_window_count == 5

    recent_df, recent_probs = store.get_recent_window(window_size=20)
    assert len(recent_df) == 10
    assert recent_probs.size == 10
    assert "customerID" not in recent_df.columns
    assert "Churn" not in recent_df.columns
