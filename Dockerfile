# syntax=docker/dockerfile:1

FROM python:3.15-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Install locked runtime dependencies only (no dev/test dependencies)
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Install ml_platform package non-editably into /app/.venv
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
RUN uv sync --frozen --no-dev --no-editable


FROM python:3.15-slim AS runtime

# libgomp1 is required at runtime by XGBoost / OpenMP
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --system --gid 1001 appgroup \
    && useradd --system --uid 1001 --gid appgroup --create-home appuser

WORKDIR /app

RUN mkdir -p /app/artifacts/monitoring \
    && chown -R appuser:appgroup /app/artifacts

COPY --from=builder --chown=appuser:appgroup /app/.venv /app/.venv
COPY --from=builder --chown=appuser:appgroup /app/configs /app/configs
COPY --from=builder --chown=appuser:appgroup /app/scripts /app/scripts

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLFORGE_SERVING_HOST="0.0.0.0" \
    MLFORGE_SERVING_PORT="8000"

USER appuser

EXPOSE 8000

STOPSIGNAL SIGTERM

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["uvicorn", "ml_platform.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
