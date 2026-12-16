"""FastAPI request correlation, latency tracking, and structured access logging middleware."""

from __future__ import annotations

import logging
import time
from typing import Any

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from ml_platform.observability.logging import (
    REQUEST_ID_CTX,
    sanitize_request_id,
    set_request_id,
)
from ml_platform.observability.metrics import ObservabilityMetrics

access_logger = logging.getLogger("ml_platform.serving.access")

KNOWN_ROUTES: frozenset[str] = frozenset(
    {
        "/",
        "/health",
        "/ready",
        "/metrics",
        "/dashboard",
        "/dashboard/api/context",
        "/api/v1/model/info",
        "/api/v1/predict",
        "/api/v1/predict/batch",
        "/api/v1/monitoring/summary",
        "/api/v1/monitoring/drift",
    }
)


def _resolve_in_progress_route(request: Request) -> str:
    path = request.url.path
    return path if path in KNOWN_ROUTES else "other"


def _resolve_route_label(request: Request) -> str:
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    if isinstance(path, str):
        return path
    return "unmatched"


def _resolve_model_version(request: Request) -> str | None:
    manager: Any = getattr(request.app.state, "model_manager", None)
    if manager is not None and getattr(manager, "is_ready", False):
        return str(manager.metadata.version)
    return None


class RequestCorrelationMiddleware(BaseHTTPMiddleware):
    """Attaches X-Request-ID, records HTTP Prometheus metrics, and logs structured metadata."""

    def __init__(self, app: Any, metrics: ObservabilityMetrics) -> None:
        super().__init__(app)
        self._metrics = metrics

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        request_id = sanitize_request_id(request.headers.get("X-Request-ID"))
        token = set_request_id(request_id)
        request.state.request_id = request_id

        method = request.method
        # Use bounded route allowlist prior to router matching to avoid high-cardinality labels
        start = time.perf_counter()
        in_progress_route = _resolve_in_progress_route(request)
        self._metrics.http_requests_in_progress.labels(method=method, route=in_progress_route).inc()

        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            self._metrics.http_requests_in_progress.labels(
                method=method, route=in_progress_route
            ).dec()
            elapsed_seconds = time.perf_counter() - start
            latency_ms = round(elapsed_seconds * 1000.0, 2)
            route_label = _resolve_route_label(request)

            self._metrics.record_http_request(
                method=method,
                route=route_label,
                status_code=status_code,
                latency_seconds=elapsed_seconds,
            )
            access_logger.info(
                "request_completed",
                extra={
                    "method": method,
                    "path": route_label,
                    "status_code": status_code,
                    "latency_ms": latency_ms,
                    "model_version": _resolve_model_version(request),
                },
            )
            REQUEST_ID_CTX.reset(token)
