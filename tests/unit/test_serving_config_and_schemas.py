"""Unit tests for Phase 3 serving configuration and Pydantic request schemas."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from ml_platform.serving.config import load_serving_runtime_config
from ml_platform.serving.schemas import (
    EXAMPLE_CHURN_FEATURES,
    FEATURE_COLUMNS,
    BatchPredictRequest,
    ChurnFeaturesRequest,
)


def test_serving_runtime_config_defaults_and_env_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_serving_runtime_config(Path("configs/training/default.yaml"))
    assert cfg.model_name == "MLForge-Churn-Model"
    assert cfg.model_alias == "approved"
    assert cfg.max_batch_size == 100
    assert cfg.port == 8000

    monkeypatch.setenv("MLFORGE_SERVING_MODEL_ALIAS", "production")
    monkeypatch.setenv("MLFORGE_SERVING_MAX_BATCH_SIZE", "50")
    monkeypatch.setenv("MLFORGE_SERVING_PORT", "9000")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///override.db")

    overridden = load_serving_runtime_config(Path("configs/training/default.yaml"))
    assert overridden.model_alias == "production"
    assert overridden.max_batch_size == 50
    assert overridden.port == 9000
    assert overridden.tracking_uri == "sqlite:///override.db"


def test_churn_features_schema_accepts_valid_and_blank_total_charges() -> None:
    assert len(FEATURE_COLUMNS) == 19
    req = ChurnFeaturesRequest.model_validate(EXAMPLE_CHURN_FEATURES)
    assert req.SeniorCitizen == 0

    blank_total = {**EXAMPLE_CHURN_FEATURES, "tenure": 0, "TotalCharges": " "}
    assert ChurnFeaturesRequest.model_validate(blank_total).TotalCharges == " "

    null_total = {**EXAMPLE_CHURN_FEATURES, "tenure": 0, "TotalCharges": None}
    assert ChurnFeaturesRequest.model_validate(null_total).TotalCharges is None


@pytest.mark.parametrize(
    "bad_payload",
    [
        {k: v for k, v in EXAMPLE_CHURN_FEATURES.items() if k != "Contract"},
        {**EXAMPLE_CHURN_FEATURES, "customerID": "CUST-0001"},
        {**EXAMPLE_CHURN_FEATURES, "Churn": "Yes"},
        {**EXAMPLE_CHURN_FEATURES, "unexpected_field": 123},
        {**EXAMPLE_CHURN_FEATURES, "SeniorCitizen": True},
        {**EXAMPLE_CHURN_FEATURES, "SeniorCitizen": 2},
        {**EXAMPLE_CHURN_FEATURES, "tenure": -1},
        {**EXAMPLE_CHURN_FEATURES, "MonthlyCharges": 0.0},
        {**EXAMPLE_CHURN_FEATURES, "TotalCharges": "not-a-number"},
        {**EXAMPLE_CHURN_FEATURES, "TotalCharges": -10.0},
        {**EXAMPLE_CHURN_FEATURES, "Contract": "Weekly"},
    ],
)
def test_churn_features_schema_rejects_invalid_inputs(bad_payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ChurnFeaturesRequest.model_validate(bad_payload)


def test_batch_request_rejects_empty_instances() -> None:
    with pytest.raises(ValidationError):
        BatchPredictRequest.model_validate({"instances": []})
