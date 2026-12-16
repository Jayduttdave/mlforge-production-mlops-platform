"""API security middleware: request size guards, sliding-window rate limiting, auth, timeouts, headers."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import math
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ml_platform.observability.logging import get_request_id
from ml_platform.serving.schemas import ErrorResponse

logger = logging.getLogger("ml_platform.serving.security")

SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"cache-control", b"no-store"),
)

RATE_LIMIT_EXEMPT_PATHS: frozenset[str] = frozenset({"/health", "/ready"})
AUTH_EXEMPT_PATHS: frozenset[str] = frozenset({"/", "/health", "/ready", "/dashboard"})
AUTH_EXEMPT_PREFIXES: tuple[str, ...] = ("/dashboard/assets/",)


class _BodySizeExceededError(Exception):
    """Internal signal raised when streamed request body exceeds max_request_bytes."""


@dataclass(frozen=True)
class RateLimitDecision:
    """Result of an in-process sliding-window rate-limit check."""

    allowed: bool
    limit: int
    remaining: int
    retry_after_seconds: int


class InMemorySlidingWindowRateLimiter:
    """Thread-safe bounded per-client sliding-window rate limiter for single-instance serving.

    Note: Multi-instance/distributed deployments must replace this in-process limiter with a
    shared backend (such as an API gateway or shared store) so quotas apply globally.
    """

    def __init__(
        self,
        max_requests: int = 120,
        window_seconds: int = 60,
        max_clients: int = 10_000,
    ) -> None:
        self._max_requests = max_requests
        self._window_seconds = float(window_seconds)
        self._max_clients = max_clients
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()

    def _evict_if_needed(self, now: float) -> None:
        if len(self._buckets) < self._max_clients:
            return
        cutoff = now - self._window_seconds
        expired = [k for k, dq in self._buckets.items() if not dq or dq[-1] <= cutoff]
        for key in expired:
            self._buckets.pop(key, None)
        while len(self._buckets) >= self._max_clients:
            self._buckets.popitem(last=False)

    def check(self, client_id: str) -> RateLimitDecision:
        """Evaluate and consume one request token for the given peer IP."""
        now = time.monotonic()
        cutoff = now - self._window_seconds

        with self._lock:
            bucket = self._buckets.get(client_id)
            if bucket is None:
                self._evict_if_needed(now)
                bucket = deque()
                self._buckets[client_id] = bucket
            else:
                self._buckets.move_to_end(client_id)

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self._max_requests:
                oldest = bucket[0]
                retry_after = max(1, math.ceil((oldest + self._window_seconds) - now))
                return RateLimitDecision(
                    allowed=False,
                    limit=self._max_requests,
                    remaining=0,
                    retry_after_seconds=retry_after,
                )

            bucket.append(now)
            remaining = max(0, self._max_requests - len(bucket))
            return RateLimitDecision(
                allowed=True,
                limit=self._max_requests,
                remaining=remaining,
                retry_after_seconds=0,
            )


def extract_api_key(headers: Headers) -> str | None:
    """Extract optional API key from X-API-Key or Authorization: Bearer <token>."""
    x_api_key = headers.get("x-api-key")
    if x_api_key:
        stripped = x_api_key.strip()
        if stripped:
            return stripped

    auth_header = headers.get("authorization")
    if auth_header:
        parts = auth_header.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            token = parts[1].strip()
            if token:
                return token
    return None


def verify_api_key(provided_key: str | None, expected_key: str) -> bool:
    """Constant-time verification of caller API key without logging secret material."""
    if provided_key is None:
        # Run constant-time comparison against an empty byte string rather than early-exiting
        hmac.compare_digest(b"", expected_key.encode("utf-8"))
        return False
    return hmac.compare_digest(provided_key.encode("utf-8"), expected_key.encode("utf-8"))


def _resolve_peer_client_id(scope: Scope) -> str:
    """Use actual TCP peer IP only; ignore spoofable forwarding headers."""
    client = scope.get("client")
    if isinstance(client, (tuple, list)) and client and isinstance(client[0], str) and client[0]:
        return client[0]
    return "unknown-peer"


class SecurityHardeningMiddleware:
    """ASGI middleware applying headers, body size caps, auth, rate limiting, and timeouts."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_request_bytes: int = 1_048_576,
        request_timeout_seconds: float = 30.0,
        rate_limiter: InMemorySlidingWindowRateLimiter | None = None,
        api_auth_enabled: bool = False,
        api_key: str | None = None,
    ) -> None:
        self.app = app
        self._max_request_bytes = max_request_bytes
        self._request_timeout_seconds = request_timeout_seconds
        self._rate_limiter = rate_limiter
        self._api_auth_enabled = api_auth_enabled
        self._api_key = api_key

        if self._api_auth_enabled and (not self._api_key or not self._api_key.strip()):
            raise ValueError(
                "SecurityHardeningMiddleware requires a non-empty api_key when auth is enabled."
            )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", "/"))
        headers = Headers(scope=scope)
        extra_headers: list[tuple[bytes, bytes]] = []

        # 1. Optional constant-time API key authentication (never exempt /api/v1/*, /metrics, or /dashboard/api/*)
        is_auth_exempt = path in AUTH_EXEMPT_PATHS or path.startswith(AUTH_EXEMPT_PREFIXES)
        if self._api_auth_enabled and not is_auth_exempt:
            expected_key = self._api_key or ""
            provided_key = extract_api_key(headers)
            if not verify_api_key(provided_key, expected_key):
                logger.warning(
                    "authentication_failed",
                    extra={"path": path, "status_code": 401, "error_code": "UNAUTHORIZED"},
                )
                await self._send_error(
                    send,
                    status_code=401,
                    error_code="UNAUTHORIZED",
                    message="Valid API credentials are required for this endpoint.",
                    extra_headers=[(b"www-authenticate", b"Bearer")],
                )
                return

        # 2. Sliding-window rate limiting (health/readiness exempt so probes never flap)
        if self._rate_limiter is not None and path not in RATE_LIMIT_EXEMPT_PATHS:
            client_id = _resolve_peer_client_id(scope)
            decision = self._rate_limiter.check(client_id)
            extra_headers.extend(
                [
                    (b"x-ratelimit-limit", str(decision.limit).encode("ascii")),
                    (b"x-ratelimit-remaining", str(decision.remaining).encode("ascii")),
                ]
            )
            if not decision.allowed:
                logger.warning(
                    "rate_limit_exceeded",
                    extra={"path": path, "status_code": 429, "error_code": "RATE_LIMIT_EXCEEDED"},
                )
                await self._send_error(
                    send,
                    status_code=429,
                    error_code="RATE_LIMIT_EXCEEDED",
                    message="Rate limit exceeded. Retry after the backoff window.",
                    extra_headers=[
                        *extra_headers,
                        (b"retry-after", str(decision.retry_after_seconds).encode("ascii")),
                    ],
                )
                return

        # 3. Early Content-Length header validation before touching request body stream
        raw_content_length = headers.get("content-length")
        if raw_content_length is not None:
            try:
                content_length = int(raw_content_length)
            except ValueError:
                await self._send_error(
                    send,
                    status_code=400,
                    error_code="INVALID_CONTENT_LENGTH",
                    message="Content-Length header must be a valid integer.",
                    extra_headers=extra_headers,
                )
                return
            if content_length < 0:
                await self._send_error(
                    send,
                    status_code=400,
                    error_code="INVALID_CONTENT_LENGTH",
                    message="Content-Length header cannot be negative.",
                    extra_headers=extra_headers,
                )
                return
            if content_length > self._max_request_bytes:
                logger.warning(
                    "request_body_too_large",
                    extra={"path": path, "status_code": 413, "error_code": "PAYLOAD_TOO_LARGE"},
                )
                await self._send_error(
                    send,
                    status_code=413,
                    error_code="PAYLOAD_TOO_LARGE",
                    message=f"Request body exceeds maximum allowed size of {self._max_request_bytes} bytes.",
                    extra_headers=extra_headers,
                )
                return

        # 4. Streaming byte-count wrapper + security header injection + bounded request timeout
        received_bytes = 0
        response_started = False

        async def limited_receive() -> Message:
            nonlocal received_bytes
            message = await receive()
            if message["type"] == "http.request":
                chunk = message.get("body", b"")
                received_bytes += len(chunk)
                if received_bytes > self._max_request_bytes:
                    raise _BodySizeExceededError
            return message

        async def send_with_headers(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
                hdrs: list[tuple[bytes, bytes]] = list(message.get("headers", []))
                existing = {name.lower() for name, _ in hdrs}
                for key, val in SECURITY_HEADERS:
                    if key not in existing:
                        hdrs.append((key, val))
                for key, val in extra_headers:
                    if key not in existing:
                        hdrs.append((key, val))
                req_id = get_request_id()
                if b"x-request-id" not in existing and req_id and req_id != "-":
                    hdrs.append((b"x-request-id", req_id.encode("ascii", errors="ignore")))
                message = {**message, "headers": hdrs}
            await send(message)

        try:
            await asyncio.wait_for(
                self.app(scope, limited_receive, send_with_headers),
                timeout=self._request_timeout_seconds,
            )
        except _BodySizeExceededError:
            logger.warning(
                "request_stream_too_large",
                extra={"path": path, "status_code": 413, "error_code": "PAYLOAD_TOO_LARGE"},
            )
            if not response_started:
                await self._send_error(
                    send,
                    status_code=413,
                    error_code="PAYLOAD_TOO_LARGE",
                    message=f"Request body exceeds maximum allowed size of {self._max_request_bytes} bytes.",
                    extra_headers=extra_headers,
                )
        except TimeoutError:
            logger.error(
                "request_timeout",
                extra={"path": path, "status_code": 504, "error_code": "REQUEST_TIMEOUT"},
            )
            if not response_started:
                await self._send_error(
                    send,
                    status_code=504,
                    error_code="REQUEST_TIMEOUT",
                    message="Request exceeded the configured processing timeout.",
                    extra_headers=extra_headers,
                )

    @staticmethod
    async def _send_error(
        send: Send,
        *,
        status_code: int,
        error_code: str,
        message: str,
        extra_headers: list[tuple[bytes, bytes]] | None = None,
    ) -> None:
        req_id = get_request_id()
        envelope = ErrorResponse(
            error_code=error_code,
            message=message,
            request_id=req_id if req_id != "-" else None,
        ).model_dump()
        body = json.dumps(envelope).encode("utf-8")

        headers: list[tuple[bytes, bytes]] = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
            *SECURITY_HEADERS,
        ]
        if req_id and req_id != "-":
            headers.append((b"x-request-id", req_id.encode("ascii", errors="ignore")))
        if extra_headers:
            headers.extend(extra_headers)

        await send({"type": "http.response.start", "status": status_code, "headers": headers})
        await send({"type": "http.response.body", "body": body, "more_body": False})
