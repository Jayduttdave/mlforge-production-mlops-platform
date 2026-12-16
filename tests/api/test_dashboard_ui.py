"""Integration & API tests for the MLForge Control Center dashboard (/dashboard)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ml_platform.config.settings import MlflowConfig, MonitoringConfig, TrainingConfig
from ml_platform.data.schema import DatasetSchema
from ml_platform.monitoring.baseline import generate_reference_baseline, save_reference_baseline
from ml_platform.serving.app import create_app
from ml_platform.serving.config import ServingRuntimeConfig
from ml_platform.serving.model_manager import ModelLoadError, ModelManager
from ml_platform.serving.schemas import EXAMPLE_CHURN_FEATURES, FEATURE_COLUMNS
from ml_platform.training.train import run_training


def _setup_dashboard_app_config(
    fast_training_config: TrainingConfig,
    synthetic_churn_df: pd.DataFrame,
    default_schema: DatasetSchema,
    tmp_path: Path,
    *,
    min_samples_for_drift: int = 5,
    rate_limit_enabled: bool = False,
    rate_limit_requests: int = 120,
    api_auth_enabled: bool = False,
    api_key: str | None = None,
) -> ServingRuntimeConfig:
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow_dash.db').as_posix()}"
    cfg = fast_training_config.model_copy(
        update={
            "mlflow": MlflowConfig(
                enabled=True,
                tracking_uri=tracking_uri,
                artifact_location=str(tmp_path / "mlartifacts"),
                experiment_name="MLForge-Dashboard-Test",
                registered_model_name="MLForge-Churn-Model-Dash",
                project_version="0.9.0",
                promote_to_production=False,
            )
        }
    )
    train_res = run_training(cfg)
    assert train_res.mlflow_outcome is not None
    pipeline = joblib.load(train_res.artifacts.model_path)

    baseline = generate_reference_baseline(
        df=synthetic_churn_df,
        schema=default_schema,
        model_pipeline=pipeline,
        dataset_sha256="dash-test-sha",
        model_name="MLForge-Churn-Model-Dash",
        model_version=train_res.mlflow_outcome.model_version,
    )
    baseline_path = save_reference_baseline(baseline, tmp_path / "reference_baseline.json")

    return ServingRuntimeConfig(
        host="127.0.0.1",
        port=8000,
        model_name="MLForge-Churn-Model-Dash",
        model_alias="approved",
        max_batch_size=100,
        decision_threshold=0.50,
        tracking_uri=tracking_uri,
        monitoring=MonitoringConfig(
            enabled=True,
            baseline_path=baseline_path,
            db_path=tmp_path / "monitoring_dash.db",
            window_size=100,
            min_samples_for_drift=min_samples_for_drift,
        ),
        rate_limit_enabled=rate_limit_enabled,
        rate_limit_requests=rate_limit_requests,
        rate_limit_window_seconds=60,
        api_auth_enabled=api_auth_enabled,
        api_key=api_key,
    )


def test_dashboard_routes_swagger_redoc_openapi_and_components(
    fast_training_config: TrainingConfig,
    synthetic_churn_df: pd.DataFrame,
    default_schema: DatasetSchema,
    tmp_path: Path,
) -> None:
    serving_cfg = _setup_dashboard_app_config(
        fast_training_config, synthetic_churn_df, default_schema, tmp_path
    )
    app = create_app(config=serving_cfg)

    with TestClient(app) as client:
        # 1. Dashboard loads cleanly with security headers
        dash_resp = client.get("/dashboard")
        assert dash_resp.status_code == 200
        assert "text/html" in dash_resp.headers["content-type"]
        assert "MLForge Control Center" in dash_resp.text
        assert dash_resp.headers["X-Content-Type-Options"] == "nosniff"
        assert dash_resp.headers["X-Frame-Options"] == "DENY"

        # 2. Dashboard modular assets resolve cleanly & block invalid paths
        for asset_name, expected_mime in (
            ("styles.css", "text/css"),
            ("api_client.js", "javascript"),
            ("components.js", "javascript"),
            ("app.js", "javascript"),
        ):
            asset_resp = client.get(f"/dashboard/assets/{asset_name}")
            assert asset_resp.status_code == 200
            assert expected_mime in asset_resp.headers["content-type"]

        assert client.get("/dashboard/assets/nonexistent.js").status_code == 404

        # Verify all 13 required components & 19 feature inputs are present in components.js
        comp_js = client.get("/dashboard/assets/components.js").text
        for comp_name in (
            "StatusBadge",
            "MetricCard",
            "ModelCard",
            "PredictionResult",
            "PredictionForm",
            "DriftTable",
            "MonitoringChart",
            "InfrastructureCard",
            "SecurityControl",
            "PipelineStep",
            "ArchitectureDiagram",
            "ErrorState",
            "LoadingState",
        ):
            assert f"function {comp_name}" in comp_js
        for feat in FEATURE_COLUMNS:
            assert f'"{feat}"' in comp_js or f"'{feat}'" in comp_js

        # 3. Swagger UI, ReDoc & OpenAPI remain intact
        assert client.get("/docs").status_code == 200
        assert client.get("/redoc").status_code == 200
        openapi_resp = client.get("/openapi.json")
        assert openapi_resp.status_code == 200
        paths = openapi_resp.json()["paths"]
        assert "/api/v1/predict" in paths
        assert "/api/v1/predict/batch" in paths
        assert "/dashboard/api/context" in paths


def test_dashboard_e2e_telemetry_predictions_validation_and_drift(
    fast_training_config: TrainingConfig,
    synthetic_churn_df: pd.DataFrame,
    default_schema: DatasetSchema,
    tmp_path: Path,
) -> None:
    serving_cfg = _setup_dashboard_app_config(
        fast_training_config,
        synthetic_churn_df,
        default_schema,
        tmp_path,
        min_samples_for_drift=5,
    )
    app = create_app(config=serving_cfg)

    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/ready").json()["model_loaded"] is True
        info = client.get("/api/v1/model/info").json()
        assert info["model_name"] == "MLForge-Churn-Model-Dash"
        assert len(info["signature_inputs"]) == 19

        ctx = client.get("/dashboard/api/context").json()
        assert ctx["environment"] == "LOCAL"
        assert ctx["infrastructure"]["aws_live"] is False
        assert ctx["registry"]["reachable"] is True
        assert ctx["registry"]["aliases"]["approved"] == info["version"]
        assert "api_key" not in ctx["serving"]

        # Single prediction
        pred_resp = client.post("/api/v1/predict", json=EXAMPLE_CHURN_FEATURES)
        assert pred_resp.status_code == 200
        assert 0.0 <= pred_resp.json()["probability"] <= 1.0

        # Batch prediction (4 records -> total 5 >= min_samples_for_drift)
        batch_resp = client.post(
            "/api/v1/predict/batch",
            json={"instances": [EXAMPLE_CHURN_FEATURES for _ in range(4)]},
        )
        assert batch_resp.status_code == 200
        assert batch_resp.json()["count"] == 4

        # 422 validation error when customerID is supplied
        bad_payload = dict(EXAMPLE_CHURN_FEATURES)
        bad_payload["customerID"] = "CUST-999"
        assert client.post("/api/v1/predict", json=bad_payload).status_code == 422

        # Monitoring & Drift endpoints return real updated data
        mon_resp = client.get("/api/v1/monitoring/summary")
        assert mon_resp.status_code == 200
        assert mon_resp.json()["total_predictions"] == 5

        drift_resp = client.get("/api/v1/monitoring/drift")
        assert drift_resp.status_code == 200
        drift_json = drift_resp.json()
        assert drift_json["sample_count"] == 5
        assert len(drift_json["feature_drifts"]) == 19


def test_dashboard_auth_rate_limiting_and_unavailable_backend(
    fast_training_config: TrainingConfig,
    synthetic_churn_df: pd.DataFrame,
    default_schema: DatasetSchema,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_cfg = _setup_dashboard_app_config(
        fast_training_config,
        synthetic_churn_df,
        default_schema,
        tmp_path,
    )

    # 1. Auth enabled: UI shell loads cleanly while API context/predict enforce 401/200
    auth_cfg = replace(
        base_cfg,
        api_auth_enabled=True,
        api_key="dash-secret-key",
        monitoring=MonitoringConfig(
            enabled=True,
            baseline_path=base_cfg.monitoring.baseline_path,
            db_path=tmp_path / "mon_auth.db",
        ),
    )
    auth_app = create_app(config=auth_cfg)
    with TestClient(auth_app) as client:
        assert client.get("/dashboard").status_code == 200
        assert client.get("/dashboard/assets/app.js").status_code == 200
        assert client.get("/dashboard/api/context").status_code == 401
        assert (
            client.get(
                "/dashboard/api/context", headers={"X-API-Key": "dash-secret-key"}
            ).status_code
            == 200
        )

    # 2. Rate limiting: 429 triggered on exceeded quota
    rl_cfg = replace(
        base_cfg,
        rate_limit_enabled=True,
        rate_limit_requests=2,
        monitoring=MonitoringConfig(
            enabled=True,
            baseline_path=base_cfg.monitoring.baseline_path,
            db_path=tmp_path / "mon_rl.db",
        ),
    )
    rl_app = create_app(config=rl_cfg)
    with TestClient(rl_app) as client:
        assert client.post("/api/v1/predict", json=EXAMPLE_CHURN_FEATURES).status_code == 200
        assert client.post("/api/v1/predict", json=EXAMPLE_CHURN_FEATURES).status_code == 200
        limited = client.post("/api/v1/predict", json=EXAMPLE_CHURN_FEATURES)
        assert limited.status_code == 429
        assert "Retry-After" in limited.headers

    # 3. Unavailable model backend: /dashboard and /health return 200 while /ready & /predict return 503
    class _BrokenManager(ModelManager):
        def load(self) -> Any:
            raise ModelLoadError("MLflow unavailable")

    broken_mgr = _BrokenManager(
        tracking_uri="sqlite:///missing.db",
        model_name="MLForge-Churn-Model",
        model_alias="approved",
    )
    broken_cfg = ServingRuntimeConfig(
        host="127.0.0.1",
        port=8000,
        model_name="MLForge-Churn-Model",
        model_alias="approved",
        max_batch_size=100,
        decision_threshold=0.5,
        tracking_uri="sqlite:///missing.db",
        monitoring=MonitoringConfig(enabled=False),
        rate_limit_enabled=False,
    )
    monkeypatch.setenv("MLFORGE_ENVIRONMENT", "DOCKER")
    broken_app = create_app(config=broken_cfg, model_manager=broken_mgr)
    with TestClient(broken_app) as client:
        assert client.get("/dashboard").status_code == 200
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.get("/api/v1/model/info").status_code == 503
        assert client.post("/api/v1/predict", json=EXAMPLE_CHURN_FEATURES).status_code == 503
        assert client.get("/dashboard/api/context").json()["environment"] == "DOCKER"
