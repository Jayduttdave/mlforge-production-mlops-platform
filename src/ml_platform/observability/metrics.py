"""Low-cardinality Prometheus metrics registry for HTTP, prediction, and drift telemetry."""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

DRIFT_STATUS_CODES: dict[str, int] = {
    "degraded": -3,
    "baseline_unavailable": -2,
    "insufficient_data": -1,
    "no_drift": 0,
    "moderate_drift": 1,
    "significant_drift": 2,
}


class ObservabilityMetrics:
    """Encapsulates isolated Prometheus collectors with strictly low-cardinality labels."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry(auto_describe=True)

        self.http_requests_total = Counter(
            "mlforge_http_requests_total",
            "Total HTTP requests processed by the MLForge API.",
            labelnames=("method", "route", "status_code"),
            registry=self.registry,
        )
        self.http_request_latency_seconds = Histogram(
            "mlforge_http_request_latency_seconds",
            "HTTP request latency in seconds.",
            labelnames=("method", "route"),
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
            registry=self.registry,
        )
        self.http_requests_in_progress = Gauge(
            "mlforge_http_requests_in_progress",
            "Number of HTTP requests currently in progress.",
            labelnames=("method", "route"),
            registry=self.registry,
        )

        self.predictions_total = Counter(
            "mlforge_predictions_total",
            "Total individual customer churn predictions scored.",
            labelnames=("model_name", "model_version", "endpoint", "outcome"),
            registry=self.registry,
        )
        self.prediction_latency_seconds = Histogram(
            "mlforge_prediction_latency_seconds",
            "Model inference latency in seconds.",
            labelnames=("model_name", "model_version", "endpoint"),
            buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
            registry=self.registry,
        )
        self.batch_predictions_total = Counter(
            "mlforge_batch_predictions_total",
            "Total batch prediction requests processed.",
            labelnames=("model_name", "model_version", "status"),
            registry=self.registry,
        )

        self.drift_status_code = Gauge(
            "mlforge_drift_status_code",
            "Current drift status (-2=no_baseline, -1=insufficient_data, 0=no_drift, 1=moderate, 2=significant).",
            registry=self.registry,
        )
        self.drifted_features_count = Gauge(
            "mlforge_drifted_features_count",
            "Number of features currently exceeding drift threshold.",
            registry=self.registry,
        )
        self.prediction_drift_psi = Gauge(
            "mlforge_prediction_drift_psi",
            "Population Stability Index (PSI) for predicted churn probability distribution.",
            registry=self.registry,
        )
        self.monitoring_positive_rate = Gauge(
            "mlforge_monitoring_positive_rate",
            "Rolling positive churn prediction rate in the monitoring window.",
            registry=self.registry,
        )
        self.prediction_errors_total = Counter(
            "mlforge_prediction_errors_total",
            "Total failed inference attempts.",
            labelnames=("model_name", "model_version", "endpoint", "error_type"),
            registry=self.registry,
        )
        self.monitoring_write_errors_total = Counter(
            "mlforge_monitoring_write_errors_total",
            "Total failures persisting non-critical monitoring telemetry.",
            registry=self.registry,
        )
        self.monitoring_store_degraded = Gauge(
            "mlforge_monitoring_store_degraded",
            "Whether the monitoring store is degraded (1=degraded, 0=healthy).",
            registry=self.registry,
        )

    def record_http_request(
        self,
        method: str,
        route: str,
        status_code: int,
        latency_seconds: float,
    ) -> None:
        self.http_requests_total.labels(
            method=method,
            route=route,
            status_code=str(status_code),
        ).inc()
        self.http_request_latency_seconds.labels(
            method=method,
            route=route,
        ).observe(latency_seconds)

    def record_prediction(
        self,
        model_name: str,
        model_version: str,
        endpoint: str,
        outcome: str,
        latency_seconds: float,
        count: int = 1,
    ) -> None:
        self.predictions_total.labels(
            model_name=model_name,
            model_version=model_version,
            endpoint=endpoint,
            outcome=outcome,
        ).inc(count)
        self.prediction_latency_seconds.labels(
            model_name=model_name,
            model_version=model_version,
            endpoint=endpoint,
        ).observe(latency_seconds)

    def record_batch_request(
        self,
        model_name: str,
        model_version: str,
        status: str,
    ) -> None:
        self.batch_predictions_total.labels(
            model_name=model_name,
            model_version=model_version,
            status=status,
        ).inc()

    def update_summary_gauges(self, positive_rate: float) -> None:
        self.monitoring_positive_rate.set(positive_rate)

    def update_drift_gauges(
        self,
        status: str,
        drifted_features_count: int,
        prediction_psi: float | None,
    ) -> None:
        self.drift_status_code.set(DRIFT_STATUS_CODES.get(status, -1))
        self.drifted_features_count.set(drifted_features_count)
        if prediction_psi is not None:
            self.prediction_drift_psi.set(prediction_psi)

    def record_prediction_error(
        self,
        model_name: str,
        model_version: str,
        endpoint: str,
        error_type: str,
    ) -> None:
        self.prediction_errors_total.labels(
            model_name=model_name,
            model_version=model_version,
            endpoint=endpoint,
            error_type=error_type,
        ).inc()

    def record_monitoring_write_error(self) -> None:
        self.monitoring_write_errors_total.inc()

    def set_monitoring_degraded(self, degraded: bool) -> None:
        self.monitoring_store_degraded.set(1.0 if degraded else 0.0)

    def render(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
