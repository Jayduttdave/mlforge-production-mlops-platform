"""API tests for FastAPI routes, error handling, batch limits, and readiness probes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from ml_platform.config.settings import MlflowConfig, TrainingConfig
from ml_platform.serving.app import create_app
from ml_platform.serving.config import ServingRuntimeConfig
from ml_platform.serving.model_manager import ModelManager, PredictionError
from ml_platform.serving.schemas import EXAMPLE_CHURN_FEATURES
from ml_platform.training.train import run_training


def _setup_mlflow_model(
    fast_training_config: TrainingConfig,
    tmp_path: Path,
) -> tuple[ServingRuntimeConfig, str]:
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow_api.db').as_posix()}"
    cfg = fast_training_config.model_copy(
        update={
            "mlflow": MlflowConfig(
                enabled=True,
                tracking_uri=tracking_uri,
                artifact_location=str(tmp_path / "mlartifacts"),
                experiment_name="MLForge-API-Test",
                registered_model_name="MLForge-Churn-Model-API",
                project_version="0.3.0",
                promote_to_production=False,
            )
        }
    )
    res = run_training(cfg)
    assert res.mlflow_outcome is not None
    serving_cfg = ServingRuntimeConfig(
        host="127.0.0.1",
        port=8000,
        model_name="MLForge-Churn-Model-API",
        model_alias="approved",
        max_batch_size=3,
        decision_threshold=0.50,
        tracking_uri=tracking_uri,
    )
    return serving_cfg, res.mlflow_outcome.model_version


def test_health_ready_and_model_info_endpoints(
    fast_training_config: TrainingConfig,
    tmp_path: Path,
) -> None:
    serving_cfg, expected_version = _setup_mlflow_model(fast_training_config, tmp_path)
    app = create_app(config=serving_cfg)

    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert root_resp.json()["status"] == "running"

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "ok"}

        ready_resp = client.get("/ready")
        assert ready_resp.status_code == 200
        assert ready_resp.json()["model_loaded"] is True
        assert ready_resp.json()["version"] == expected_version

        info_resp = client.get("/api/v1/model/info")
        assert info_resp.status_code == 200
        info = info_resp.json()
        assert info["model_name"] == "MLForge-Churn-Model-API"
        assert info["alias"] == "approved"
        assert info["version"] == expected_version
        assert info["status"] == "loaded"
        assert len(info["signature_inputs"]) == 19
        assert "customerID" not in info["signature_inputs"]
        assert "Churn" not in info["signature_inputs"]

        openapi_resp = client.get("/openapi.json")
        assert openapi_resp.status_code == 200


def test_predict_and_batch_endpoints(
    fast_training_config: TrainingConfig,
    tmp_path: Path,
) -> None:
    serving_cfg, expected_version = _setup_mlflow_model(fast_training_config, tmp_path)
    app = create_app(config=serving_cfg)

    with TestClient(app) as client:
        single_resp = client.post("/api/v1/predict", json=EXAMPLE_CHURN_FEATURES)
        assert single_resp.status_code == 200
        body = single_resp.json()
        assert body["prediction"] in (0, 1)
        assert body["prediction_label"] in ("No", "Yes")
        assert 0.0 <= body["probability"] <= 1.0
        assert body["model"]["version"] == expected_version
        assert body["latency_ms"] >= 0.0

        # Batch of 2 within max_batch_size=3
        batch_resp = client.post(
            "/api/v1/predict/batch",
            json={
                "instances": [
                    EXAMPLE_CHURN_FEATURES,
                    {**EXAMPLE_CHURN_FEATURES, "tenure": 0, "TotalCharges": " "},
                ]
            },
        )
        assert batch_resp.status_code == 200
        batch_body = batch_resp.json()
        assert batch_body["count"] == 2
        assert len(batch_body["predictions"]) == 2
        assert batch_body["model"]["alias"] == "approved"

        # Oversized batch (> 3) rejected cleanly
        oversized = client.post(
            "/api/v1/predict/batch",
            json={"instances": [EXAMPLE_CHURN_FEATURES] * 4},
        )
        assert oversized.status_code == 422
        assert oversized.json()["error_code"] == "BATCH_SIZE_EXCEEDED"

        # Invalid payload rejected cleanly
        invalid = client.post(
            "/api/v1/predict",
            json={**EXAMPLE_CHURN_FEATURES, "customerID": "12345"},
        )
        assert invalid.status_code == 422
        assert invalid.json()["error_code"] == "VALIDATION_ERROR"


def test_unloaded_model_returns_503_safely(tmp_path: Path) -> None:
    missing_cfg = ServingRuntimeConfig(
        host="127.0.0.1",
        port=8000,
        model_name="NonExistent-Model",
        model_alias="approved",
        max_batch_size=10,
        decision_threshold=0.50,
        tracking_uri=f"sqlite:///{(tmp_path / 'empty.db').as_posix()}",
    )
    app = create_app(config=missing_cfg)

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        ready = client.get("/ready")
        assert ready.status_code == 503
        assert ready.json()["error_code"] == "MODEL_NOT_READY"
        assert "sqlite" not in ready.text.lower()

        pred = client.post("/api/v1/predict", json=EXAMPLE_CHURN_FEATURES)
        assert pred.status_code == 503
        assert pred.json()["error_code"] == "MODEL_NOT_READY"

        info = client.get("/api/v1/model/info")
        assert info.status_code == 503


def test_prediction_failure_returns_safe_500(
    fast_training_config: TrainingConfig,
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    serving_cfg, _ = _setup_mlflow_model(fast_training_config, tmp_path)
    manager = ModelManager(
        tracking_uri=serving_cfg.tracking_uri,
        model_name=serving_cfg.model_name,
        model_alias=serving_cfg.model_alias,
    )
    app = create_app(config=serving_cfg, model_manager=manager)

    with TestClient(app) as client:

        def _boom(_df: Any) -> Any:
            raise PredictionError("Simulated internal error")

        monkeypatch.setattr(manager, "predict_proba_batch", _boom)
        resp = client.post("/api/v1/predict", json=EXAMPLE_CHURN_FEATURES)
        assert resp.status_code == 500
        assert resp.json()["error_code"] == "PREDICTION_FAILED"
        assert "Traceback" not in resp.text
