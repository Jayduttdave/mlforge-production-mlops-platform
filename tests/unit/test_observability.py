"""Unit tests for Phase 7 request correlation, structured logging, and Prometheus metrics."""

from __future__ import annotations

import json
import logging
import uuid

from prometheus_client.parser import text_string_to_metric_families

from ml_platform.observability.logging import (
    JsonFormatter,
    get_request_id,
    sanitize_request_id,
    set_request_id,
)
from ml_platform.observability.metrics import ObservabilityMetrics


def test_sanitize_request_id_accepts_valid_and_rejects_malformed() -> None:
    assert sanitize_request_id("req-abc_123.v1") == "req-abc_123.v1"
    assert sanitize_request_id("  trace-42  ") == "trace-42"

    for invalid in (None, "", "   ", "bad\nid", "has spaces!", "<script>", "a" * 65):
        generated = sanitize_request_id(invalid)
        parsed = uuid.UUID(generated)
        assert str(parsed) == generated


def test_json_formatter_includes_correlation_and_excludes_sensitive_fields() -> None:
    formatter = JsonFormatter()
    token = set_request_id("corr-test-001")
    try:
        record = logging.LogRecord(
            name="ml_platform.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="prediction_completed",
            args=(),
            exc_info=None,
        )
        record.method = "POST"
        record.path = "/api/v1/predict"
        record.status_code = 200
        record.latency_ms = 12.34
        record.model_version = "2"
        # Simulate forbidden attributes attached to a record
        record.customerID = "CUST-SECRET-999"
        record.password = "super-secret"
        record.payload = {"MonthlyCharges": 99.9}

        parsed = json.loads(formatter.format(record))
        assert parsed["request_id"] == "corr-test-001"
        assert parsed["message"] == "prediction_completed"
        assert parsed["method"] == "POST"
        assert parsed["model_version"] == "2"
        assert parsed["latency_ms"] == 12.34
        assert "customerID" not in parsed
        assert "password" not in parsed
        assert "payload" not in parsed
        assert "CUST-SECRET-999" not in json.dumps(parsed)
    finally:
        set_request_id("-")
        del token

    assert get_request_id() == "-"


def test_prometheus_metrics_exposition_and_low_cardinality_labels() -> None:
    metrics = ObservabilityMetrics()
    metrics.record_http_request("POST", "/api/v1/predict", 200, 0.025)
    metrics.record_prediction(
        model_name="MLForge-Churn-Model",
        model_version="2",
        endpoint="/api/v1/predict",
        outcome="Yes",
        latency_seconds=0.012,
        count=1,
    )
    metrics.record_batch_request(
        model_name="MLForge-Churn-Model",
        model_version="2",
        status="success",
    )
    metrics.update_summary_gauges(positive_rate=0.4)
    metrics.update_drift_gauges(status="no_drift", drifted_features_count=0, prediction_psi=0.03)

    payload_bytes, content_type = metrics.render()
    assert "text/plain" in content_type

    text_payload = payload_bytes.decode("utf-8")
    families = {family.name: family for family in text_string_to_metric_families(text_payload)}

    expected_families = {
        "mlforge_http_requests",
        "mlforge_http_request_latency_seconds",
        "mlforge_http_requests_in_progress",
        "mlforge_predictions",
        "mlforge_prediction_latency_seconds",
        "mlforge_batch_predictions",
        "mlforge_drift_status_code",
        "mlforge_drifted_features_count",
        "mlforge_prediction_drift_psi",
        "mlforge_monitoring_positive_rate",
    }
    for name in expected_families:
        assert name in families, f"Missing expected Prometheus metric family: {name}"

    for family in families.values():
        for sample in family.samples:
            assert "request_id" not in sample.labels
            assert "customerID" not in sample.labels
