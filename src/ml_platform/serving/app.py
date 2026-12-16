"""FastAPI application factory, security/observability middleware, and versioned endpoints."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from typing import cast

from fastapi import APIRouter, FastAPI, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response

from ml_platform import __version__
from ml_platform.monitoring.drift import DriftReport
from ml_platform.monitoring.store import BoundedMonitoringStore
from ml_platform.observability.logging import configure_structured_logging, get_request_id
from ml_platform.observability.metrics import ObservabilityMetrics
from ml_platform.observability.middleware import RequestCorrelationMiddleware
from ml_platform.serving.config import ServingRuntimeConfig, load_serving_runtime_config
from ml_platform.serving.dashboard import create_dashboard_router
from ml_platform.serving.model_manager import (
    ModelLoadError,
    ModelManager,
    ModelNotLoadedError,
    PredictionError,
)
from ml_platform.serving.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    ChurnFeaturesRequest,
    ErrorResponse,
    HealthResponse,
    ModelInfoResponse,
    MonitoringSummaryResponse,
    PredictResponse,
    ReadyResponse,
    ServiceRootResponse,
)
from ml_platform.serving.security import (
    InMemorySlidingWindowRateLimiter,
    SecurityHardeningMiddleware,
)
from ml_platform.serving.service import BatchSizeExceededError, ChurnPredictionService

logger = logging.getLogger("ml_platform.serving.app")


def _get_service(request: Request) -> ChurnPredictionService:
    return cast(ChurnPredictionService, request.app.state.prediction_service)


def _get_model_manager(request: Request) -> ModelManager:
    return cast(ModelManager, request.app.state.model_manager)


def _get_metrics(request: Request) -> ObservabilityMetrics:
    return cast(ObservabilityMetrics, request.app.state.metrics)


def _current_request_id() -> str | None:
    req_id = get_request_id()
    return req_id if req_id and req_id != "-" else None


def _flush_logs() -> None:
    root_logger = logging.getLogger("ml_platform")
    for handler in root_logger.handlers:
        with suppress(Exception):
            handler.flush()


def create_app(
    config: ServingRuntimeConfig | None = None,
    model_manager: ModelManager | None = None,
    metrics: ObservabilityMetrics | None = None,
    monitoring_store: BoundedMonitoringStore | None = None,
) -> FastAPI:
    """Create and configure the hardened FastAPI serving application."""
    configure_structured_logging()
    runtime_config = config or load_serving_runtime_config()
    manager = model_manager or ModelManager(
        tracking_uri=runtime_config.tracking_uri,
        model_name=runtime_config.model_name,
        model_alias=runtime_config.model_alias,
        load_timeout_seconds=runtime_config.model_load_timeout_seconds,
    )
    obs_metrics = metrics or ObservabilityMetrics()

    store = monitoring_store
    if store is None and runtime_config.monitoring.enabled:
        store = BoundedMonitoringStore(
            db_path=runtime_config.monitoring.db_path,
            max_records=runtime_config.monitoring.max_records,
            timeout_seconds=runtime_config.monitoring_timeout_seconds,
        )
        obs_metrics.set_monitoring_degraded(store.is_degraded)

    rate_limiter = (
        InMemorySlidingWindowRateLimiter(
            max_requests=runtime_config.rate_limit_requests,
            window_seconds=runtime_config.rate_limit_window_seconds,
        )
        if runtime_config.rate_limit_enabled
        else None
    )

    service = ChurnPredictionService(
        model_manager=manager,
        max_batch_size=runtime_config.max_batch_size,
        decision_threshold=runtime_config.decision_threshold,
        metrics=obs_metrics,
        monitoring_store=store,
        monitoring_config=runtime_config.monitoring,
    )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        fastapi_app.state.config = runtime_config
        fastapi_app.state.model_manager = manager
        fastapi_app.state.prediction_service = service
        fastapi_app.state.metrics = obs_metrics
        fastapi_app.state.monitoring_store = store
        fastapi_app.state.rate_limiter = rate_limiter
        try:
            manager.load()
        except ModelLoadError:
            # Keep process alive so /health passes and /ready cleanly reports 503.
            logger.error(
                "startup_model_load_failed",
                extra={"error_code": "MODEL_LOAD_FAILED"},
            )
        try:
            yield
        finally:
            logger.info("graceful_shutdown_started")
            if store is not None:
                store.close()
            manager.close()
            _flush_logs()

    fastapi_app = FastAPI(
        title="MLForge Churn Prediction API",
        description=(
            "Hardened REST API serving the MLflow-registered Customer Churn "
            "prediction pipeline (preprocessing + classifier)."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    fastapi_app.state.config = runtime_config
    fastapi_app.state.model_manager = manager
    fastapi_app.state.prediction_service = service
    fastapi_app.state.metrics = obs_metrics
    fastapi_app.state.monitoring_store = store
    fastapi_app.state.rate_limiter = rate_limiter

    # Middleware stack executes outer -> inner:
    # RequestCorrelationMiddleware (outer) assigns X-Request-ID, records HTTP metrics & JSON logs;
    # SecurityHardeningMiddleware (inner) enforces auth, rate limits, body caps, timeouts & security headers.
    fastapi_app.add_middleware(
        SecurityHardeningMiddleware,
        max_request_bytes=runtime_config.max_request_bytes,
        request_timeout_seconds=runtime_config.request_timeout_seconds,
        rate_limiter=rate_limiter,
        api_auth_enabled=runtime_config.api_auth_enabled,
        api_key=runtime_config.api_key,
    )
    fastapi_app.add_middleware(RequestCorrelationMiddleware, metrics=obs_metrics)

    @fastapi_app.exception_handler(ModelNotLoadedError)
    async def _handle_model_not_loaded(request: Request, exc: ModelNotLoadedError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=ErrorResponse(
                error_code="MODEL_NOT_READY",
                message="Model is currently unavailable for inference.",
                request_id=_current_request_id(),
            ).model_dump(),
        )

    @fastapi_app.exception_handler(BatchSizeExceededError)
    async def _handle_batch_exceeded(request: Request, exc: BatchSizeExceededError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=ErrorResponse(
                error_code="BATCH_SIZE_EXCEEDED",
                message=str(exc),
                request_id=_current_request_id(),
            ).model_dump(),
        )

    @fastapi_app.exception_handler(PredictionError)
    async def _handle_prediction_error(request: Request, exc: PredictionError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error_code="PREDICTION_FAILED",
                message="Inference failed while scoring the request.",
                request_id=_current_request_id(),
            ).model_dump(),
        )

    @fastapi_app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        details = [
            f"{'.'.join(str(part) for part in err.get('loc', ()))}: {err.get('msg', 'invalid')}"
            for err in exc.errors()[:5]
        ]
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=ErrorResponse(
                error_code="VALIDATION_ERROR",
                message="; ".join(details) if details else "Request validation failed.",
                request_id=_current_request_id(),
            ).model_dump(),
        )

    @fastapi_app.exception_handler(Exception)
    async def _handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "unhandled_server_error",
            extra={
                "path": request.url.path,
                "status_code": status.HTTP_500_INTERNAL_SERVER_ERROR,
                "error_code": type(exc).__name__,
            },
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error_code="INTERNAL_SERVER_ERROR",
                message="An unexpected error occurred while processing the request.",
                request_id=_current_request_id(),
            ).model_dump(),
        )

    @fastapi_app.get(
        "/",
        response_model=ServiceRootResponse,
        tags=["System"],
        summary="Service root metadata",
    )
    def root() -> ServiceRootResponse:
        return ServiceRootResponse(
            service="MLForge Churn Prediction API",
            version=__version__,
            status="running",
        )

    @fastapi_app.get(
        "/health",
        response_model=HealthResponse,
        tags=["Probes"],
        summary="Liveness probe",
    )
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @fastapi_app.get(
        "/ready",
        response_model=ReadyResponse,
        responses={503: {"model": ErrorResponse}},
        tags=["Probes"],
        summary="Readiness probe verifying loaded MLflow model",
    )
    def ready(request: Request) -> ReadyResponse | JSONResponse:
        mgr = _get_model_manager(request)
        if not mgr.is_ready:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=ErrorResponse(
                    error_code="MODEL_NOT_READY",
                    message="Model is not loaded and ready for inference.",
                    request_id=_current_request_id(),
                ).model_dump(),
            )
        meta = mgr.metadata
        return ReadyResponse(
            status="ready",
            model_loaded=True,
            model_name=meta.model_name,
            alias=meta.alias,
            version=meta.version,
        )

    @fastapi_app.get(
        "/metrics",
        tags=["Observability"],
        summary="Prometheus metrics exposition endpoint",
    )
    def metrics_endpoint(request: Request) -> Response:
        payload, content_type = _get_metrics(request).render()
        return Response(content=payload, media_type=content_type)

    v1_router = APIRouter(prefix="/api/v1", tags=["Predictions v1"])

    @v1_router.get(
        "/model/info",
        response_model=ModelInfoResponse,
        responses={503: {"model": ErrorResponse}},
        summary="Get loaded model metadata",
    )
    def model_info(request: Request) -> ModelInfoResponse:
        return _get_service(request).get_model_info()

    @v1_router.post(
        "/predict",
        response_model=PredictResponse,
        responses={
            401: {"model": ErrorResponse},
            413: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            429: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
            504: {"model": ErrorResponse},
        },
        summary="Score a single customer churn prediction",
    )
    def predict(payload: ChurnFeaturesRequest, request: Request) -> PredictResponse:
        return _get_service(request).predict_single(payload)

    @v1_router.post(
        "/predict/batch",
        response_model=BatchPredictResponse,
        responses={
            401: {"model": ErrorResponse},
            413: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            429: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
            504: {"model": ErrorResponse},
        },
        summary="Score a bounded batch of customer churn predictions",
    )
    def predict_batch(payload: BatchPredictRequest, request: Request) -> BatchPredictResponse:
        return _get_service(request).predict_batch(payload)

    @v1_router.get(
        "/monitoring/summary",
        response_model=MonitoringSummaryResponse,
        tags=["Monitoring v1"],
        summary="Get bounded rolling prediction monitoring summary",
    )
    def monitoring_summary(
        request: Request,
        window_size: int | None = Query(default=None, ge=1, le=50000),
    ) -> MonitoringSummaryResponse:
        return _get_service(request).get_monitoring_summary(window_size=window_size)

    @v1_router.get(
        "/monitoring/drift",
        response_model=DriftReport,
        tags=["Monitoring v1"],
        summary="Evaluate feature and prediction PSI drift against reference baseline",
    )
    def monitoring_drift(
        request: Request,
        window_size: int | None = Query(default=None, ge=1, le=50000),
    ) -> DriftReport:
        return _get_service(request).get_monitoring_drift(window_size=window_size)

    fastapi_app.include_router(v1_router)
    fastapi_app.include_router(create_dashboard_router())
    return fastapi_app


app = create_app()
