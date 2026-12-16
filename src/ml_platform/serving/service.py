"""Prediction and monitoring service layer decoupling FastAPI routes from ModelManager."""

from __future__ import annotations

import logging
import time
from typing import Any, Literal

import numpy as np
import pandas as pd

from ml_platform.config.settings import MonitoringConfig
from ml_platform.monitoring.baseline import ReferenceBaseline, load_reference_baseline
from ml_platform.monitoring.drift import DriftReport, evaluate_drift
from ml_platform.monitoring.store import BoundedMonitoringStore
from ml_platform.observability.metrics import ObservabilityMetrics
from ml_platform.serving.model_manager import ModelManager
from ml_platform.serving.schemas import (
    FEATURE_COLUMNS,
    BatchPredictRequest,
    BatchPredictResponse,
    ChurnFeaturesRequest,
    ModelInfoResponse,
    ModelReference,
    MonitoringSummaryResponse,
    PredictResponse,
    SinglePredictionResult,
)

logger = logging.getLogger("ml_platform.serving.service")


class BatchSizeExceededError(ValueError):
    """Raised when a batch request exceeds the configured max_batch_size."""


class ChurnPredictionService:
    """Stateless scoring service orchestrating DataFrame conversion, telemetry, and inference."""

    def __init__(
        self,
        model_manager: ModelManager,
        max_batch_size: int = 100,
        decision_threshold: float = 0.50,
        metrics: ObservabilityMetrics | None = None,
        monitoring_store: BoundedMonitoringStore | None = None,
        monitoring_config: MonitoringConfig | None = None,
    ) -> None:
        self._model_manager = model_manager
        self._max_batch_size = max_batch_size
        self._decision_threshold = decision_threshold
        self._metrics = metrics
        self._monitoring_store = monitoring_store
        self._monitoring_config = monitoring_config or MonitoringConfig()

    def _model_reference(self) -> ModelReference:
        meta = self._model_manager.metadata
        return ModelReference(
            name=meta.model_name,
            alias=meta.alias,
            version=meta.version,
        )

    def _safe_model_identity(self) -> tuple[str, str]:
        if self._model_manager.is_ready:
            meta = self._model_manager.metadata
            return meta.model_name, meta.version
        return "unloaded", "unknown"

    def _to_prediction_result(self, probability: float) -> SinglePredictionResult:
        clipped_prob = min(max(float(probability), 0.0), 1.0)
        prediction: Literal[0, 1] = 1 if clipped_prob >= self._decision_threshold else 0
        label: Literal["No", "Yes"] = "Yes" if prediction == 1 else "No"
        return SinglePredictionResult(
            prediction=prediction,
            prediction_label=label,
            probability=round(clipped_prob, 6),
        )

    def _record_monitoring_safely(
        self,
        *,
        model_ref: ModelReference,
        endpoint: str,
        batch_size: int,
        latency_ms: float,
        feature_rows: list[dict[str, Any]],
        probabilities: list[float],
        predictions: list[int],
    ) -> None:
        if self._monitoring_store is None:
            return
        try:
            self._monitoring_store.record_predictions(
                model_name=model_ref.name,
                model_version=model_ref.version,
                endpoint=endpoint,
                batch_size=batch_size,
                latency_ms=latency_ms,
                feature_rows=feature_rows,
                probabilities=probabilities,
                predictions=predictions,
            )
            if self._metrics is not None:
                self._metrics.set_monitoring_degraded(self._monitoring_store.is_degraded)
        except Exception as exc:
            logger.warning(
                "monitoring_persistence_failed",
                extra={
                    "model_name": model_ref.name,
                    "model_version": model_ref.version,
                    "endpoint": endpoint,
                    "error_code": type(exc).__name__,
                },
            )
            if self._metrics is not None:
                self._metrics.record_monitoring_write_error()
                self._metrics.set_monitoring_degraded(True)

    def predict_single(self, request: ChurnFeaturesRequest) -> PredictResponse:
        """Score a single validated customer record and record non-PII telemetry."""
        start = time.perf_counter()
        row = request.model_dump()
        df = pd.DataFrame([row]).loc[:, list(FEATURE_COLUMNS)]
        try:
            probs = self._model_manager.predict_proba_batch(df)
        except Exception as exc:
            if self._metrics is not None:
                model_name, model_version = self._safe_model_identity()
                self._metrics.record_prediction_error(
                    model_name=model_name,
                    model_version=model_version,
                    endpoint="/api/v1/predict",
                    error_type=type(exc).__name__,
                )
            raise

        prob_value = float(probs[0])
        result = self._to_prediction_result(prob_value)
        latency_sec = time.perf_counter() - start
        latency_ms = round(latency_sec * 1000.0, 3)
        model_ref = self._model_reference()

        if self._metrics is not None:
            self._metrics.record_prediction(
                model_name=model_ref.name,
                model_version=model_ref.version,
                endpoint="/api/v1/predict",
                outcome=result.prediction_label,
                latency_seconds=latency_sec,
                count=1,
            )

        self._record_monitoring_safely(
            model_ref=model_ref,
            endpoint="/api/v1/predict",
            batch_size=1,
            latency_ms=latency_ms,
            feature_rows=[row],
            probabilities=[prob_value],
            predictions=[result.prediction],
        )

        logger.info(
            "prediction_completed",
            extra={
                "model_name": model_ref.name,
                "model_alias": model_ref.alias,
                "model_version": model_ref.version,
                "endpoint": "/api/v1/predict",
                "batch_size": 1,
                "outcome": result.prediction_label,
                "latency_ms": latency_ms,
            },
        )

        return PredictResponse(
            prediction=result.prediction,
            prediction_label=result.prediction_label,
            probability=result.probability,
            model=model_ref,
            latency_ms=latency_ms,
        )

    def predict_batch(self, request: BatchPredictRequest) -> BatchPredictResponse:
        """Score a bounded batch of customer records with one vectorized pipeline call."""
        count = len(request.instances)
        if count > self._max_batch_size:
            raise BatchSizeExceededError(
                f"Batch size {count} exceeds configured maximum of {self._max_batch_size}."
            )

        start = time.perf_counter()
        rows = [item.model_dump() for item in request.instances]
        df = pd.DataFrame(rows).loc[:, list(FEATURE_COLUMNS)]

        try:
            probs = self._model_manager.predict_proba_batch(df)
        except Exception as exc:
            if self._metrics is not None:
                model_name, model_version = self._safe_model_identity()
                if self._model_manager.is_ready:
                    self._metrics.record_batch_request(
                        model_name=model_name,
                        model_version=model_version,
                        status="error",
                    )
                self._metrics.record_prediction_error(
                    model_name=model_name,
                    model_version=model_version,
                    endpoint="/api/v1/predict/batch",
                    error_type=type(exc).__name__,
                )
            raise

        prob_values = [float(p) for p in probs]
        predictions = [self._to_prediction_result(p) for p in prob_values]
        latency_sec = time.perf_counter() - start
        latency_ms = round(latency_sec * 1000.0, 3)
        model_ref = self._model_reference()

        if self._metrics is not None:
            yes_count = sum(1 for item in predictions if item.prediction == 1)
            no_count = count - yes_count
            if yes_count > 0:
                self._metrics.record_prediction(
                    model_name=model_ref.name,
                    model_version=model_ref.version,
                    endpoint="/api/v1/predict/batch",
                    outcome="Yes",
                    latency_seconds=latency_sec,
                    count=yes_count,
                )
            if no_count > 0:
                self._metrics.record_prediction(
                    model_name=model_ref.name,
                    model_version=model_ref.version,
                    endpoint="/api/v1/predict/batch",
                    outcome="No",
                    latency_seconds=latency_sec,
                    count=no_count,
                )
            self._metrics.record_batch_request(
                model_name=model_ref.name,
                model_version=model_ref.version,
                status="success",
            )

        self._record_monitoring_safely(
            model_ref=model_ref,
            endpoint="/api/v1/predict/batch",
            batch_size=count,
            latency_ms=latency_ms,
            feature_rows=rows,
            probabilities=prob_values,
            predictions=[item.prediction for item in predictions],
        )

        logger.info(
            "batch_prediction_completed",
            extra={
                "model_name": model_ref.name,
                "model_alias": model_ref.alias,
                "model_version": model_ref.version,
                "endpoint": "/api/v1/predict/batch",
                "batch_size": count,
                "latency_ms": latency_ms,
            },
        )

        return BatchPredictResponse(
            predictions=predictions,
            count=count,
            model=model_ref,
            latency_ms=latency_ms,
        )

    def get_model_info(self) -> ModelInfoResponse:
        """Expose non-sensitive metadata for the loaded MLflow model."""
        meta = self._model_manager.metadata
        return ModelInfoResponse(
            model_name=meta.model_name,
            alias=meta.alias,
            version=meta.version,
            run_id=meta.run_id,
            model_uri=meta.model_uri,
            model_type=meta.model_type,
            dataset_sha256=meta.dataset_sha256,
            signature_inputs=list(meta.signature_inputs),
            loaded_at_utc=meta.loaded_at_utc,
            status="loaded",
        )

    def get_monitoring_summary(self, window_size: int | None = None) -> MonitoringSummaryResponse:
        """Return bounded aggregate prediction telemetry with safe degradation fallback."""
        default_name, default_version = self._safe_model_identity()
        cfg = self._monitoring_config
        effective_window = (
            min(window_size, cfg.window_size) if window_size is not None else cfg.window_size
        )

        if self._monitoring_store is None:
            return MonitoringSummaryResponse(
                status="ok",
                total_predictions=0,
                positive_predictions=0,
                negative_predictions=0,
                positive_rate=0.0,
                average_latency_ms=0.0,
                average_batch_size=0.0,
                window_size=effective_window,
                current_window_count=0,
                model_name=default_name,
                model_version=default_version,
            )

        try:
            summary = self._monitoring_store.get_summary(
                window_size=effective_window,
                default_model_name=default_name,
                default_model_version=default_version,
            )
            if self._metrics is not None:
                self._metrics.update_summary_gauges(summary.positive_rate)
                self._metrics.set_monitoring_degraded(False)
            return MonitoringSummaryResponse(
                status="ok",
                total_predictions=summary.total_predictions,
                positive_predictions=summary.positive_predictions,
                negative_predictions=summary.negative_predictions,
                positive_rate=summary.positive_rate,
                average_latency_ms=summary.average_latency_ms,
                average_batch_size=summary.average_batch_size,
                window_size=summary.window_size,
                current_window_count=summary.current_window_count,
                model_name=summary.model_name,
                model_version=summary.model_version,
            )
        except Exception as exc:
            logger.warning(
                "monitoring_summary_degraded",
                extra={"endpoint": "/api/v1/monitoring/summary", "error_code": type(exc).__name__},
            )
            if self._metrics is not None:
                self._metrics.set_monitoring_degraded(True)
            return MonitoringSummaryResponse(
                status="degraded",
                total_predictions=0,
                positive_predictions=0,
                negative_predictions=0,
                positive_rate=0.0,
                average_latency_ms=0.0,
                average_batch_size=0.0,
                window_size=effective_window,
                current_window_count=0,
                model_name=default_name,
                model_version=default_version,
            )

    def get_monitoring_drift(self, window_size: int | None = None) -> DriftReport:
        """Evaluate PSI drift on the current bounded window with safe degradation fallback."""
        cfg = self._monitoring_config
        effective_window = (
            min(window_size, cfg.window_size) if window_size is not None else cfg.window_size
        )
        thresholds = {
            "moderate_drift_threshold": cfg.moderate_drift_threshold,
            "numerical_drift_threshold": cfg.numerical_drift_threshold,
            "categorical_drift_threshold": cfg.categorical_drift_threshold,
            "prediction_drift_threshold": cfg.prediction_drift_threshold,
        }

        try:
            baseline: ReferenceBaseline | None = None
            if cfg.baseline_path.exists():
                baseline = load_reference_baseline(cfg.baseline_path)

            if self._monitoring_store is not None:
                features_df, probs = self._monitoring_store.get_recent_window(effective_window)
                if self._metrics is not None:
                    self._metrics.set_monitoring_degraded(False)
            else:
                features_df = pd.DataFrame(columns=list(FEATURE_COLUMNS))
                probs = np.asarray([], dtype=float)
        except Exception as exc:
            logger.warning(
                "monitoring_drift_degraded",
                extra={"endpoint": "/api/v1/monitoring/drift", "error_code": type(exc).__name__},
            )
            if self._metrics is not None:
                self._metrics.set_monitoring_degraded(True)
                self._metrics.update_drift_gauges(
                    status="degraded",
                    drifted_features_count=0,
                    prediction_psi=None,
                )
            return DriftReport(
                status="degraded",
                sample_count=0,
                min_samples_required=cfg.min_samples_for_drift,
                drifted_features_count=0,
                moderate_drift_features_count=0,
                feature_drifts=[],
                prediction_drift=None,
                thresholds=thresholds,
                baseline_info=None,
            )

        report = evaluate_drift(
            baseline=baseline,
            current_features_df=features_df,
            current_probabilities=probs,
            config=cfg,
            decision_threshold=self._decision_threshold,
        )

        if self._metrics is not None:
            pred_psi = report.prediction_drift.psi if report.prediction_drift is not None else None
            self._metrics.update_drift_gauges(
                status=report.status,
                drifted_features_count=report.drifted_features_count,
                prediction_psi=pred_psi,
            )

        return report
