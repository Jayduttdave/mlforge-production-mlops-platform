"""API & config tests for Phase 7 /metrics, request correlation, monitoring routes, and stack configs."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import yaml
from fastapi.testclient import TestClient

from ml_platform.config.settings import MlflowConfig, MonitoringConfig, TrainingConfig
from ml_platform.data.schema import DatasetSchema
from ml_platform.monitoring.baseline import generate_reference_baseline, save_reference_baseline
from ml_platform.serving.app import create_app
from ml_platform.serving.config import ServingRuntimeConfig
from ml_platform.serving.schemas import EXAMPLE_CHURN_FEATURES
from ml_platform.training.train import run_training


def _setup_monitored_serving(
    fast_training_config: TrainingConfig,
    synthetic_churn_df: pd.DataFrame,
    default_schema: DatasetSchema,
    tmp_path: Path,
    min_samples_for_drift: int = 5,
) -> tuple[ServingRuntimeConfig, Path]:
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow_mon.db').as_posix()}"
    cfg = fast_training_config.model_copy(
        update={
            "mlflow": MlflowConfig(
                enabled=True,
                tracking_uri=tracking_uri,
                artifact_location=str(tmp_path / "mlartifacts"),
                experiment_name="MLForge-Monitoring-API-Test",
                registered_model_name="MLForge-Churn-Model-Mon",
                project_version="0.7.0",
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
        dataset_sha256="test-dataset-sha",
        model_name="MLForge-Churn-Model-Mon",
        model_version=train_res.mlflow_outcome.model_version,
    )
    baseline_path = save_reference_baseline(baseline, tmp_path / "reference_baseline.json")
    db_path = tmp_path / "monitoring.db"

    serving_cfg = ServingRuntimeConfig(
        host="127.0.0.1",
        port=8000,
        model_name="MLForge-Churn-Model-Mon",
        model_alias="approved",
        max_batch_size=50,
        decision_threshold=0.50,
        tracking_uri=tracking_uri,
        monitoring=MonitoringConfig(
            enabled=True,
            baseline_path=baseline_path,
            db_path=db_path,
            window_size=100,
            min_samples_for_drift=min_samples_for_drift,
            moderate_drift_threshold=0.10,
            numerical_drift_threshold=0.20,
            categorical_drift_threshold=0.20,
            prediction_drift_threshold=0.20,
            max_records=500,
            psi_bins=10,
        ),
    )
    return serving_cfg, baseline_path


def test_request_correlation_headers_and_structured_logs(
    fast_training_config: TrainingConfig,
    synthetic_churn_df: pd.DataFrame,
    default_schema: DatasetSchema,
    tmp_path: Path,
    capsys: Any,
) -> None:
    serving_cfg, _ = _setup_monitored_serving(
        fast_training_config, synthetic_churn_df, default_schema, tmp_path
    )
    app = create_app(config=serving_cfg)

    with TestClient(app) as client:
        # 1. Generated request ID
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        auto_id = health_resp.headers["X-Request-ID"]
        assert str(uuid.UUID(auto_id)) == auto_id

        # 2. Valid caller-supplied X-Request-ID preserved
        custom_resp = client.post(
            "/api/v1/predict",
            json=EXAMPLE_CHURN_FEATURES,
            headers={"X-Request-ID": "caller-corr-99"},
        )
        assert custom_resp.status_code == 200
        assert custom_resp.headers["X-Request-ID"] == "caller-corr-99"

        # 3. Malformed caller header replaced with fresh UUID
        bad_resp = client.get(
            "/ready",
            headers={"X-Request-ID": "invalid header value with spaces!"},
        )
        assert bad_resp.status_code == 200
        sanitized_id = bad_resp.headers["X-Request-ID"]
        assert sanitized_id != "invalid header value with spaces!"
        assert str(uuid.UUID(sanitized_id)) == sanitized_id

    stdout_output = capsys.readouterr().out
    json_records = []
    for line in stdout_output.splitlines():
        line_stripped = line.strip()
        if line_stripped.startswith("{"):
            json_records.append(json.loads(line_stripped))

    assert any(
        rec.get("message") == "prediction_completed"
        and rec.get("request_id") == "caller-corr-99"
        and rec.get("model_version") is not None
        for rec in json_records
    )
    assert "customerID" not in stdout_output


def test_metrics_summary_and_drift_endpoints(
    fast_training_config: TrainingConfig,
    synthetic_churn_df: pd.DataFrame,
    default_schema: DatasetSchema,
    tmp_path: Path,
) -> None:
    serving_cfg, _ = _setup_monitored_serving(
        fast_training_config,
        synthetic_churn_df,
        default_schema,
        tmp_path,
        min_samples_for_drift=10,
    )
    app = create_app(config=serving_cfg)

    with TestClient(app) as client:
        # Initially below minimum sample requirement
        empty_summary = client.get("/api/v1/monitoring/summary")
        assert empty_summary.status_code == 200
        assert empty_summary.json()["total_predictions"] == 0

        initial_drift = client.get("/api/v1/monitoring/drift")
        assert initial_drift.status_code == 200
        assert initial_drift.json()["status"] == "insufficient_data"

        # Score 1 single + 12 batch predictions with heavily drifted payload
        assert client.post("/api/v1/predict", json=EXAMPLE_CHURN_FEATURES).status_code == 200

        drifted_instance = dict(EXAMPLE_CHURN_FEATURES)
        drifted_instance["tenure"] = 1
        drifted_instance["MonthlyCharges"] = 115.0
        drifted_instance["TotalCharges"] = 115.0
        drifted_instance["Contract"] = "Month-to-month"
        batch_resp = client.post(
            "/api/v1/predict/batch",
            json={"instances": [drifted_instance for _ in range(12)]},
        )
        assert batch_resp.status_code == 200

        summary_resp = client.get("/api/v1/monitoring/summary")
        assert summary_resp.status_code == 200
        summary_data = summary_resp.json()
        assert summary_data["total_predictions"] == 13
        assert summary_data["current_window_count"] == 13
        assert summary_data["positive_predictions"] + summary_data["negative_predictions"] == 13

        drift_resp = client.get("/api/v1/monitoring/drift")
        assert drift_resp.status_code == 200
        drift_data = drift_resp.json()
        assert drift_data["status"] == "significant_drift"
        assert drift_data["sample_count"] == 13
        assert drift_data["drifted_features_count"] >= 1
        assert "customerID" not in json.dumps(drift_data)

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics_text = metrics_resp.text
        assert "mlforge_http_requests_total" in metrics_text
        assert "mlforge_predictions_total" in metrics_text
        assert "mlforge_batch_predictions_total" in metrics_text
        assert "mlforge_drift_status_code" in metrics_text
        assert "request_id=" not in metrics_text


def test_prometheus_grafana_and_compose_monitoring_configs() -> None:
    prom = yaml.safe_load(Path("monitoring/prometheus/prometheus.yml").read_text(encoding="utf-8"))
    scrape_jobs = {job["job_name"]: job for job in prom["scrape_configs"]}
    assert "mlforge-api" in scrape_jobs
    assert scrape_jobs["mlforge-api"]["metrics_path"] == "/metrics"
    assert "api:8000" in scrape_jobs["mlforge-api"]["static_configs"][0]["targets"]

    ds = yaml.safe_load(
        Path("monitoring/grafana/provisioning/datasources/prometheus.yml").read_text(
            encoding="utf-8"
        )
    )
    assert ds["datasources"][0]["url"] == "http://prometheus:9090"

    dashboards_cfg = yaml.safe_load(
        Path("monitoring/grafana/provisioning/dashboards/dashboards.yml").read_text(
            encoding="utf-8"
        )
    )
    assert dashboards_cfg["providers"][0]["options"]["path"] == "/var/lib/grafana/dashboards"

    dashboard = json.loads(
        Path("monitoring/grafana/dashboards/mlforge_observability.json").read_text(encoding="utf-8")
    )
    panel_titles = {p["title"] for p in dashboard["panels"]}
    assert "HTTP Request Rate" in panel_titles
    assert "Total Predictions" in panel_titles
    assert "Overall Drift Status" in panel_titles

    compose = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert "monitoring" in services["prometheus"]["profiles"]
    assert "monitoring" in services["grafana"]["profiles"]
