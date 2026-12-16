"""API security, failure-handling, degradation, timeout, and shutdown tests for Phase 8."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from ml_platform.config.settings import MonitoringConfig, TrainingConfig
from ml_platform.monitoring.store import BoundedMonitoringStore
from ml_platform.serving.app import create_app
from ml_platform.serving.config import ServingRuntimeConfig
from ml_platform.serving.model_manager import LoadedModelMetadata, ModelLoadError, PredictionError
from ml_platform.serving.schemas import EXAMPLE_CHURN_FEATURES, FEATURE_COLUMNS


class _StubHealthyManager:
    """Fast deterministic model manager stub for isolating API security/reliability tests."""

    def __init__(self, latency_seconds: float = 0.0) -> None:
        self._ready = True
        self._latency_seconds = latency_seconds
        self._fail_next = False
        self._metadata = LoadedModelMetadata(
            model_name="MLForge-Stub-Model",
            alias="approved",
            version="2",
            run_id="run-stub-123",
            model_uri="models:/MLForge-Stub-Model@approved",
            model_type="LogisticRegression",
            dataset_sha256="16320c9c",
            signature_inputs=FEATURE_COLUMNS,
            loaded_at_utc="2026-12-13T00:00:00+00:00",
            load_time_ms=1.0,
        )

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def metadata(self) -> LoadedModelMetadata:
        return self._metadata

    def load(self) -> LoadedModelMetadata:
        return self._metadata

    def close(self) -> None:
        self._ready = False

    def predict_proba_batch(self, df: pd.DataFrame) -> np.ndarray[Any, np.dtype[np.float64]]:
        if self._latency_seconds > 0.0:
            time.sleep(self._latency_seconds)
        if self._fail_next:
            self._fail_next = False
            raise PredictionError("Prediction failed during model inference.")
        return np.full(len(df), 0.72, dtype=float)


class _StubFailingLoadManager(_StubHealthyManager):
    def __init__(self) -> None:
        super().__init__()
        self._ready = False

    def load(self) -> LoadedModelMetadata:
        raise ModelLoadError("Failed to load model 'models:/MLForge-Churn-Model@approved'.")


def _make_runtime_config(tmp_path: Path, **overrides: Any) -> ServingRuntimeConfig:
    defaults: dict[str, Any] = {
        "host": "127.0.0.1",
        "port": 8000,
        "model_name": "MLForge-Stub-Model",
        "model_alias": "approved",
        "max_batch_size": 5,
        "decision_threshold": 0.50,
        "tracking_uri": f"sqlite:///{(tmp_path / 'unused_mlflow.db').as_posix()}",
        "monitoring": MonitoringConfig(
            enabled=True,
            baseline_path=tmp_path / "missing_baseline.json",
            db_path=tmp_path / "monitoring.db",
            min_samples_for_drift=5,
        ),
        "rate_limit_enabled": False,
        "api_auth_enabled": False,
    }
    defaults.update(overrides)
    return ServingRuntimeConfig(**defaults)


def test_security_headers_oversized_body_and_input_bounds(tmp_path: Path) -> None:
    cfg = _make_runtime_config(tmp_path, max_request_bytes=1200, max_batch_size=2)
    app = create_app(config=cfg, model_manager=_StubHealthyManager())  # type: ignore[arg-type]

    with TestClient(app) as client:
        ok_resp = client.post("/api/v1/predict", json=EXAMPLE_CHURN_FEATURES)
        assert ok_resp.status_code == 200
        assert ok_resp.headers["X-Content-Type-Options"] == "nosniff"
        assert ok_resp.headers["X-Frame-Options"] == "DENY"
        assert ok_resp.headers["Referrer-Policy"] == "no-referrer"
        assert ok_resp.headers["Cache-Control"] == "no-store"

        # Batch exceeding max_request_bytes -> 413 with security headers + request_id
        big_batch = {"instances": [EXAMPLE_CHURN_FEATURES for _ in range(4)]}
        large_resp = client.post("/api/v1/predict/batch", json=big_batch)
        assert large_resp.status_code == 413
        body = large_resp.json()
        assert body["error_code"] == "PAYLOAD_TOO_LARGE"
        assert body["request_id"] == large_resp.headers["X-Request-ID"]
        assert large_resp.headers["X-Frame-Options"] == "DENY"

        # Exceeding batch limit (stays under 1200 bytes only if limit=1, let's verify 422 separately)
        # Reject extra field customerID and overlong TotalCharges string
        bad_payload = dict(EXAMPLE_CHURN_FEATURES)
        bad_payload["customerID"] = "CUST-123"
        assert client.post("/api/v1/predict", json=bad_payload).status_code == 422

        long_total = dict(EXAMPLE_CHURN_FEATURES)
        long_total["TotalCharges"] = "1" * 65
        assert client.post("/api/v1/predict", json=long_total).status_code == 422

        # Monitoring query parameter bounded validation
        assert client.get("/api/v1/monitoring/summary?window_size=999999").status_code == 422
        assert client.get("/api/v1/monitoring/drift?window_size=0").status_code == 422


def test_rate_limiting_and_probe_exemption_and_spoof_resistance(tmp_path: Path) -> None:
    cfg = _make_runtime_config(
        tmp_path,
        rate_limit_enabled=True,
        rate_limit_requests=2,
        rate_limit_window_seconds=60,
    )
    app = create_app(config=cfg, model_manager=_StubHealthyManager())  # type: ignore[arg-type]

    with TestClient(app) as client:
        assert client.post("/api/v1/predict", json=EXAMPLE_CHURN_FEATURES).status_code == 200
        assert client.post("/api/v1/predict", json=EXAMPLE_CHURN_FEATURES).status_code == 200

        # Spoofing X-Forwarded-For must NOT bypass peer IP bucket
        limited = client.post(
            "/api/v1/predict",
            json=EXAMPLE_CHURN_FEATURES,
            headers={"X-Forwarded-For": "203.0.113.99"},
        )
        assert limited.status_code == 429
        assert "Retry-After" in limited.headers
        assert limited.json()["error_code"] == "RATE_LIMIT_EXCEEDED"
        assert limited.json()["request_id"] == limited.headers["X-Request-ID"]

        # /health and /ready remain usable while rate-limited
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200


def test_optional_api_key_authentication_and_no_secret_logging(
    tmp_path: Path,
    capsys: Any,
) -> None:
    secret_key = "mlforge-secret-phase8-test-key"
    cfg = _make_runtime_config(
        tmp_path,
        api_auth_enabled=True,
        api_key=secret_key,
    )
    app = create_app(config=cfg, model_manager=_StubHealthyManager())  # type: ignore[arg-type]

    with TestClient(app) as client:
        # Unauthenticated probes remain reachable
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200

        # Protected routes reject missing or wrong credentials
        assert client.post("/api/v1/predict", json=EXAMPLE_CHURN_FEATURES).status_code == 401
        assert client.get("/metrics", headers={"X-API-Key": "wrong-key"}).status_code == 401
        assert (
            client.get(
                "/api/v1/monitoring/summary", headers={"Authorization": "Bearer wrong"}
            ).status_code
            == 401
        )

        # Valid X-API-Key & Bearer credentials succeed
        assert (
            client.post(
                "/api/v1/predict",
                json=EXAMPLE_CHURN_FEATURES,
                headers={"X-API-Key": secret_key},
            ).status_code
            == 200
        )
        assert (
            client.get(
                "/metrics",
                headers={"Authorization": f"Bearer {secret_key}"},
            ).status_code
            == 200
        )

    captured_out = capsys.readouterr().out
    assert secret_key not in captured_out
    assert "wrong-key" not in captured_out


def test_mlflow_unavailable_model_failure_and_graceful_shutdown(
    fast_training_config: TrainingConfig,
    tmp_path: Path,
) -> None:
    # Real MLflow nonexistent URI fails cleanly without exposing sqlite/local paths
    broken_cfg = _make_runtime_config(
        tmp_path,
        model_name="NonExistent-Model",
        model_alias="approved",
        tracking_uri=f"sqlite:///{(tmp_path / 'empty_registry.db').as_posix()}",
    )
    broken_app = create_app(config=broken_cfg)
    with TestClient(broken_app) as client:
        assert client.get("/health").status_code == 200
        ready_resp = client.get("/ready")
        assert ready_resp.status_code == 503
        assert "empty_registry.db" not in ready_resp.text
        assert "Traceback" not in ready_resp.text

    # Failing startup manager + lifespan cleanup check
    cfg = _make_runtime_config(tmp_path / "sub")
    mgr = _StubFailingLoadManager()
    app = create_app(config=cfg, model_manager=mgr)  # type: ignore[arg-type]
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503

    store: BoundedMonitoringStore = app.state.monitoring_store
    assert store._closed is True


def test_monitoring_degradation_and_timeout_and_transient_recovery(tmp_path: Path) -> None:
    mgr = _StubHealthyManager()
    # Point monitoring DB at a directory so SQLite initialization fails cleanly
    bad_db_dir = tmp_path / "unwritable_db_dir"
    bad_db_dir.mkdir()
    cfg = _make_runtime_config(
        tmp_path,
        monitoring=MonitoringConfig(
            enabled=True,
            baseline_path=tmp_path / "missing_baseline.json",
            db_path=bad_db_dir,
            min_samples_for_drift=5,
        ),
    )
    app = create_app(config=cfg, model_manager=mgr)  # type: ignore[arg-type]

    with TestClient(app) as client:
        # Prediction still works even when monitoring DB is degraded
        pred_resp = client.post("/api/v1/predict", json=EXAMPLE_CHURN_FEATURES)
        assert pred_resp.status_code == 200

        # Monitoring endpoints report degraded state safely
        sum_resp = client.get("/api/v1/monitoring/summary")
        assert sum_resp.status_code == 200
        assert sum_resp.json()["status"] == "degraded"

        drift_resp = client.get("/api/v1/monitoring/drift")
        assert drift_resp.status_code == 200
        assert drift_resp.json()["status"] == "degraded"

        metrics_text = client.get("/metrics").text
        assert "mlforge_monitoring_write_errors_total" in metrics_text
        assert "mlforge_monitoring_store_degraded 1.0" in metrics_text

        # Transient prediction exception returns safe 500, increments error metric, and recovers next call
        mgr._fail_next = True
        fail_resp = client.post("/api/v1/predict", json=EXAMPLE_CHURN_FEATURES)
        assert fail_resp.status_code == 500
        fail_body = fail_resp.json()
        assert fail_body["error_code"] == "PREDICTION_FAILED"
        assert "Traceback" not in json.dumps(fail_body)

        recover_resp = client.post("/api/v1/predict", json=EXAMPLE_CHURN_FEATURES)
        assert recover_resp.status_code == 200

    # Request timeout test (slow inference triggers 504 GATEWAY_TIMEOUT cleanly)
    slow_cfg = _make_runtime_config(
        tmp_path / "timeout_case",
        request_timeout_seconds=0.08,
    )
    slow_app = create_app(
        config=slow_cfg,
        model_manager=_StubHealthyManager(latency_seconds=0.22),  # type: ignore[arg-type]
    )
    with TestClient(slow_app) as slow_client:
        timeout_resp = slow_client.post("/api/v1/predict", json=EXAMPLE_CHURN_FEATURES)
        assert timeout_resp.status_code == 504
        assert timeout_resp.json()["error_code"] == "REQUEST_TIMEOUT"
        assert timeout_resp.headers["X-Frame-Options"] == "DENY"
        # Allow simulated slow thread to complete before pytest tears down stdout capture
        time.sleep(0.25)
