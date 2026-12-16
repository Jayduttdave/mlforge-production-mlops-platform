"""Unit tests for Phase 8 configuration, rate limiter, timeouts, store resilience, alerts, and containers."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import mlflow
import pandas as pd
import pytest
import yaml

from ml_platform.config.settings import EnvSettings, MonitoringConfig, load_training_config
from ml_platform.monitoring.store import BoundedMonitoringStore, MonitoringStoreError
from ml_platform.observability.logging import JsonFormatter
from ml_platform.serving.config import ServingRuntimeConfig, load_serving_runtime_config
from ml_platform.serving.model_manager import ModelLoadError, ModelManager
from ml_platform.serving.schemas import EXAMPLE_CHURN_FEATURES
from ml_platform.serving.security import InMemorySlidingWindowRateLimiter, verify_api_key


def test_phase8_env_settings_and_auth_startup_fail_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MLFORGE_MAX_REQUEST_BYTES", "65536")
    monkeypatch.setenv("MLFORGE_RATE_LIMIT_REQUESTS", "10")
    monkeypatch.setenv("MLFORGE_RATE_LIMIT_WINDOW_SECONDS", "30")
    monkeypatch.setenv("MLFORGE_API_AUTH_ENABLED", "true")
    monkeypatch.setenv("MLFORGE_API_KEY", "")

    with pytest.raises(ValueError, match="MLFORGE_API_KEY"):
        load_serving_runtime_config(config_path=None)

    monkeypatch.setenv("MLFORGE_API_KEY", "test-runtime-secret-token")
    runtime_cfg = load_serving_runtime_config(config_path=None)
    assert runtime_cfg.max_request_bytes == 65536
    assert runtime_cfg.rate_limit_requests == 10
    assert runtime_cfg.rate_limit_window_seconds == 30
    assert runtime_cfg.api_auth_enabled is True
    assert "test-runtime-secret-token" not in repr(runtime_cfg)

    with pytest.raises(ValueError, match="MLFORGE_API_KEY"):
        ServingRuntimeConfig(
            host="127.0.0.1",
            port=8000,
            model_name="M",
            model_alias="approved",
            max_batch_size=10,
            decision_threshold=0.5,
            tracking_uri="sqlite:///mlflow.db",
            api_auth_enabled=True,
            api_key=None,
        )


def test_monitoring_path_rejects_traversal_and_null_bytes() -> None:
    with pytest.raises(ValueError, match="traversal"):
        MonitoringConfig(baseline_path=Path("../secrets/baseline.json"))
    with pytest.raises(ValueError, match="null bytes"):
        MonitoringConfig(db_path=Path("artifacts/bad\x00db.sqlite"))


def test_constant_time_api_key_verification_and_rate_limiter_bounds() -> None:
    assert verify_api_key("alpha-key", "alpha-key") is True
    assert verify_api_key("wrong-key", "alpha-key") is False
    assert verify_api_key(None, "alpha-key") is False

    limiter = InMemorySlidingWindowRateLimiter(max_requests=2, window_seconds=60, max_clients=3)
    assert limiter.check("client-a").allowed is True
    assert limiter.check("client-a").allowed is True
    denied = limiter.check("client-a")
    assert denied.allowed is False
    assert denied.retry_after_seconds >= 1

    # Bounded LRU client bucket eviction never exceeds max_clients
    limiter.check("client-b")
    limiter.check("client-c")
    limiter.check("client-d")
    assert len(limiter._buckets) <= 3


def test_model_manager_handles_timeout_and_invalid_signature() -> None:
    manager = ModelManager(
        tracking_uri="sqlite:///nonexistent_mlflow_test.db",
        model_name="MLForge-Churn-Model",
        model_alias="approved",
        load_timeout_seconds=0.15,
    )

    release_event = threading.Event()

    def _slow_load(*args: Any, **kwargs: Any) -> Any:
        release_event.wait(timeout=1.0)
        raise RuntimeError("aborted mock load")

    try:
        with (
            patch.object(mlflow, "set_tracking_uri", side_effect=_slow_load),
            pytest.raises(ModelLoadError, match="Timed out"),
        ):
            manager.load()
    finally:
        release_event.set()
    assert manager.is_ready is False

    # Missing/mismatched input signature rejected cleanly
    bad_info = MagicMock()
    bad_info.signature = None
    with pytest.raises(ModelLoadError, match="signature"):
        ModelManager._extract_signature_inputs(bad_info)

    dummy_model = MagicMock()
    dummy_model.predict_proba.return_value = [[0.4, 0.6]]
    with pytest.raises(ModelLoadError, match="19 predictive features"):
        ModelManager._validate_loaded_model(dummy_model, ("tenure",))


def test_monitoring_store_degrades_gracefully_on_corrupt_or_unwritable_db(
    tmp_path: Path,
) -> None:
    # Passing a directory path as db_path triggers OSError/OperationalError during init
    bad_db_dir = tmp_path / "dir_as_db"
    bad_db_dir.mkdir()
    store = BoundedMonitoringStore(db_path=bad_db_dir, timeout_seconds=0.5)
    assert store.is_degraded is True

    with pytest.raises(MonitoringStoreError):
        store.record_predictions(
            model_name="M",
            model_version="1",
            endpoint="/api/v1/predict",
            batch_size=1,
            latency_ms=1.0,
            feature_rows=[EXAMPLE_CHURN_FEATURES],
            probabilities=[0.5],
            predictions=[1],
        )

    # Corrupt existing SQLite file
    corrupt_path = tmp_path / "corrupt.db"
    corrupt_path.write_text("not-a-valid-sqlite-header", encoding="utf-8")
    corrupt_store = BoundedMonitoringStore(db_path=corrupt_path, timeout_seconds=0.5)
    assert corrupt_store.is_degraded is True
    corrupt_store.close()


def test_json_formatter_redacts_secrets_and_tokens() -> None:
    formatter = JsonFormatter()
    fake_aws_key = "AKIA" + "1234567890ABCDEF"
    record = logging.LogRecord(
        name="ml_platform.test",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg=f"Attempt with Bearer super-secret-jwt and {fake_aws_key}",
        args=(),
        exc_info=None,
    )
    record.api_key = "leak-me"
    record.aws_secret_access_key = "leak-aws"
    formatted = formatter.format(record)
    assert "super-secret-jwt" not in formatted
    assert fake_aws_key not in formatted
    assert "leak-me" not in formatted
    assert "leak-aws" not in formatted


def test_prometheus_alerts_and_compose_dockerfile_hardening() -> None:
    cfg = load_training_config(
        Path("configs/training/default.yaml"), env_settings=EnvSettings(_env_file=None)
    )
    alerts_doc = yaml.safe_load(
        Path("monitoring/prometheus/alerts.yml").read_text(encoding="utf-8")
    )
    rules = alerts_doc["groups"][0]["rules"]
    alert_names = {r["alert"] for r in rules}
    assert {
        "MLForgeHighErrorRate",
        "MLForgeHighLatencyP95",
        "MLForgeSignificantDrift",
        "MLForgeApiUnavailable",
        "MLForgeHighPredictionFailureRate",
        "MLForgeMonitoringStoreDegraded",
    }.issubset(alert_names)

    prom_cfg = yaml.safe_load(
        Path("monitoring/prometheus/prometheus.yml").read_text(encoding="utf-8")
    )
    assert "alerts.yml" in prom_cfg["rule_files"]
    assert cfg.monitoring.alerts.high_error_rate_threshold == 0.05

    dockerfile_text = Path("Dockerfile").read_text(encoding="utf-8")
    assert "STOPSIGNAL SIGTERM" in dockerfile_text

    compose = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))
    api = compose["services"]["api"]
    assert api["read_only"] is True
    assert "no-new-privileges:true" in api["security_opt"]
    assert "ALL" in api["cap_drop"]
    assert "ports" not in compose["services"]["postgres"]
    assert "127.0.0.1:" in compose["services"]["mlflow"]["ports"][0]

    # Verify unused DataFrame type import isn't stale (sanity on dummy dict shape)
    assert len(pd.DataFrame([EXAMPLE_CHURN_FEATURES]).columns) == 19
