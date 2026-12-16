"""Structured JSON logging and request correlation context for MLForge."""

from __future__ import annotations

import json
import logging
import re
import sys
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
REQUEST_ID_CTX: ContextVar[str] = ContextVar("mlforge_request_id", default="-")

SAFE_EXTRA_FIELDS: tuple[str, ...] = (
    "method",
    "path",
    "status_code",
    "latency_ms",
    "model_name",
    "model_alias",
    "model_version",
    "endpoint",
    "batch_size",
    "outcome",
    "error_code",
)

FORBIDDEN_LOG_KEYS: frozenset[str] = frozenset(
    {
        "customerid",
        "customer_id",
        "password",
        "secret",
        "token",
        "authorization",
        "api_key",
        "apikey",
        "x-api-key",
        "x_api_key",
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "payload",
        "instances",
        "traceback",
    }
)

_SENSITIVE_MSG_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[REDACTED_AWS_KEY]"),
)


def _redact_sensitive_text(message: str) -> str:
    cleaned = message
    for pattern, repl in _SENSITIVE_MSG_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned


def sanitize_request_id(raw_request_id: str | None) -> str:
    """Return a validated X-Request-ID or generate a fresh UUIDv4 if missing/malformed."""
    if raw_request_id is not None:
        candidate = raw_request_id.strip()
        if REQUEST_ID_PATTERN.fullmatch(candidate):
            return candidate
    return str(uuid.uuid4())


def get_request_id() -> str:
    """Return the current correlation request_id from context."""
    return REQUEST_ID_CTX.get()


def set_request_id(request_id: str) -> Any:
    """Bind a sanitized correlation request_id into context and return reset token."""
    return REQUEST_ID_CTX.set(request_id)


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON compatible with Docker and CloudWatch Logs."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": get_request_id(),
            "message": _redact_sensitive_text(record.getMessage()),
        }

        for field_name in SAFE_EXTRA_FIELDS:
            if hasattr(record, field_name):
                value = getattr(record, field_name)
                if value is not None and field_name.lower() not in FORBIDDEN_LOG_KEYS:
                    payload[field_name] = value

        return json.dumps(payload, default=str)


def configure_structured_logging(level: str = "INFO") -> None:
    """Configure stdout JSON logging for serving without introducing a sidecar daemon."""
    root_logger = logging.getLogger("ml_platform")
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root_logger.handlers = [handler]
    root_logger.propagate = False
