"""End-to-end integration tests verifying HTTP API parity with MLflow model & latency sanity."""

from __future__ import annotations

import time
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from ml_platform.config.settings import MlflowConfig, TrainingConfig
from ml_platform.serving.app import create_app
from ml_platform.serving.config import ServingRuntimeConfig
from ml_platform.serving.schemas import EXAMPLE_CHURN_FEATURES, FEATURE_COLUMNS
from ml_platform.training.train import run_training


def test_e2e_api_matches_direct_mlflow_model_and_latency_sanity(
    fast_training_config: TrainingConfig,
    tmp_path: Path,
) -> None:
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow_e2e.db').as_posix()}"
    cfg = fast_training_config.model_copy(
        update={
            "mlflow": MlflowConfig(
                enabled=True,
                tracking_uri=tracking_uri,
                artifact_location=str(tmp_path / "mlartifacts"),
                experiment_name="MLForge-E2E-Test",
                registered_model_name="MLForge-Churn-Model-E2E",
                project_version="0.3.0",
                promote_to_production=False,
            )
        }
    )
    train_res = run_training(cfg)
    assert train_res.mlflow_outcome is not None

    serving_cfg = ServingRuntimeConfig(
        host="127.0.0.1",
        port=8000,
        model_name="MLForge-Churn-Model-E2E",
        model_alias="approved",
        max_batch_size=100,
        decision_threshold=0.50,
        tracking_uri=tracking_uri,
    )

    sample_rows = [
        EXAMPLE_CHURN_FEATURES,
        {
            **EXAMPLE_CHURN_FEATURES,
            "tenure": 60,
            "Contract": "Two year",
            "InternetService": "DSL",
            "MonthlyCharges": 45.0,
            "TotalCharges": 2700.0,
        },
        {
            **EXAMPLE_CHURN_FEATURES,
            "tenure": 0,
            "TotalCharges": " ",
        },
    ]

    # Direct MLflow model scoring
    mlflow.set_tracking_uri(tracking_uri)
    direct_model = mlflow.sklearn.load_model("models:/MLForge-Churn-Model-E2E@approved")
    direct_df = pd.DataFrame(sample_rows).loc[:, list(FEATURE_COLUMNS)]
    direct_probs = direct_model.predict_proba(direct_df)[:, 1]

    # FastAPI HTTP scoring
    app = create_app(config=serving_cfg)
    t0 = time.perf_counter()
    with TestClient(app) as client:
        load_ms = (time.perf_counter() - t0) * 1000.0
        assert client.get("/ready").status_code == 200

        # Single prediction parity
        t1 = time.perf_counter()
        single_resp = client.post("/api/v1/predict", json=sample_rows[0])
        single_ms = (time.perf_counter() - t1) * 1000.0
        assert single_resp.status_code == 200
        assert np.isclose(single_resp.json()["probability"], float(direct_probs[0]), atol=1e-6)

        # Batch prediction parity + sanity latency
        t2 = time.perf_counter()
        batch_resp = client.post("/api/v1/predict/batch", json={"instances": sample_rows})
        batch_ms = (time.perf_counter() - t2) * 1000.0
        assert batch_resp.status_code == 200
        api_probs = [item["probability"] for item in batch_resp.json()["predictions"]]
        assert np.allclose(api_probs, direct_probs, atol=1e-6)

    # Reasonable local performance bounds
    assert load_ms < 15000.0
    assert single_ms < 2000.0
    assert batch_ms < 2000.0
