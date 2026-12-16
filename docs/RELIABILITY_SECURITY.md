# Phase 8 — Reliability, Security & Production Hardening

Phase 8 hardens **MLForge** across API ingress protection, constant-time authentication, bounded rate limiting, MLflow/model failure isolation, SQLite monitoring resilience, Prometheus alerting, container security, and CI security scanning while preserving Phases 0–7 contracts.

---

## 0. Threat Model

| Risk / Attack Surface | Mitigation Implemented | Residual Limitation |
| :--- | :--- | :--- |
| **Volumetric payload / memory DoS** | `MLFORGE_MAX_REQUEST_BYTES` (`1 MiB` -> `413`) + `max_batch_size` (`100` -> `422`) + bounded `?window_size` | Direct HTTP without external CDN/WAF in single-EC2 footprint |
| **API request flooding / spoofing** | Per-peer TCP IP sliding-window rate limiter (`429` + `Retry-After`, ignores `X-Forwarded-For`, bounded `10,000` LRU buckets) | In-process only; horizontal replicas require shared quota store |
| **Unauthorized inference or metrics scraping** | Optional constant-time `MLFORGE_API_KEY` check (`401`) guarding `/api/v1/*` and `/metrics` (`/health`/`/ready` exempt) | Disabled by default for local dev; HTTP without TLS unless front proxy added |
| **PII, secret, or traceback leakage** | `customerID`/`Churn` rejected `422`; `JsonFormatter` redacts Bearer/`AKIA...` & blocks sensitive keys; sanitized `ErrorResponse` envelopes | — |
| **Container privilege escalation / port exposure** | Non-root `appuser` (`uid 1001`), `no-new-privileges:true`, `cap_drop: ALL`, `read_only: true`, internal `postgres`, loopback UI ports | `postgres` retains entrypoint privileges prior to dropping to non-root |
| **CI/Cloud credential theft** | Keyless GitHub OIDC (`id-token: write`, branch-restricted), `ci_check_secrets.py`, `pip-audit`, Trivy image & config gates | Live Trivy/OIDC pending GitHub push & AWS provisioning |

---

## 1. Request Protection & Input Validation

Configured in `ServingConfig` (`src/ml_platform/config/settings.py`, `configs/training/default.yaml`, + `MLFORGE_*` overrides) and enforced in `SecurityHardeningMiddleware` (`src/ml_platform/serving/security.py`):

| Control | Environment Variable | Default | Failure Response |
| :--- | :--- | :--- | :--- |
| Max request body size | `MLFORGE_MAX_REQUEST_BYTES` | `1048576` (`1 MiB`) | `413 PAYLOAD_TOO_LARGE` (checked on both `Content-Length` and streamed body chunks) |
| Max batch instances | `MLFORGE_SERVING_MAX_BATCH_SIZE` / `MLFORGE_MAX_BATCH_SIZE` | `100` | `422 BATCH_SIZE_EXCEEDED` |
| Request timeout | `MLFORGE_REQUEST_TIMEOUT_SECONDS` | `30.0`s | `504 REQUEST_TIMEOUT` |
| Model load timeout | `MLFORGE_MODEL_LOAD_TIMEOUT_SECONDS` | `30.0`s | `ModelLoadError` -> `/ready` returns `503 MODEL_NOT_READY` |
| Monitoring SQLite timeout | `MLFORGE_MONITORING_TIMEOUT_SECONDS` | `5.0`s | Degrades monitoring only (`status="degraded"`); `/predict` keeps serving |
| Monitoring query window | Query `?window_size=...` | `500` (`1..50000`, capped at `cfg.window_size`) | `422 VALIDATION_ERROR` |

- `ChurnFeaturesRequest` forbids extra attributes (`extra="forbid"`, rejecting `customerID`/`Churn`), bounds numeric ranges (`tenure`, `MonthlyCharges`, finite `TotalCharges` `<= 1,000,000`), and bounds `TotalCharges` strings (`<= 64` chars).
- `MonitoringConfig` rejects `".."` path traversal segments and null bytes in configured paths; zero filesystem paths are accepted from HTTP clients.

---

## 2. Rate Limiting

`InMemorySlidingWindowRateLimiter` (`src/ml_platform/serving/security.py`) uses a thread-safe `OrderedDict` sliding-window queue capped at `max_clients = 10,000` (evicting expired and LRU entries to prevent memory exhaustion):

- **Configuration:** `MLFORGE_RATE_LIMIT_ENABLED` (`true`), `MLFORGE_RATE_LIMIT_REQUESTS` (`120`), `MLFORGE_RATE_LIMIT_WINDOW_SECONDS` (`60`).
- **Anti-Spoofing Peer Identity:** Identifies clients strictly by TCP peer IP (`scope["client"][0]`) and never trusts spoofable `X-Forwarded-For` / `X-Real-IP` headers.
- **Health Exemption:** `/health` and `/ready` are exempt from throttling so Docker/EC2 health probes never flap under load.
- **Response:** Exceeded quotas return HTTP `429 RATE_LIMIT_EXCEEDED` with `Retry-After`, `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and `request_id`.
- **Single-Instance Scope:** Appropriate for MLForge's single-EC2 architecture; multi-instance horizontal scaling would require shared external rate-limit state.

---

## 3. Optional API Authentication & Security Headers

- **Authentication (`MLFORGE_API_AUTH_ENABLED`, `MLFORGE_API_KEY`):**
  - Disabled by default (`false`) for zero-friction local Compose/smoke workflows.
  - When enabled, missing/empty `MLFORGE_API_KEY` fails immediately at startup (`ServingRuntimeConfig.__post_init__` raises `ValueError`).
  - Validates `X-API-Key` or `Authorization: Bearer <token>` with `hmac.compare_digest` (constant-time).
  - `/`, `/health`, and `/ready` remain unauthenticated; `/api/v1/*` and `/metrics` require valid credentials when auth is enabled (`401 UNAUTHORIZED`).
- **Security Headers (`SECURITY_HEADERS`):** Added to all HTTP responses (`200` and errors alike):
  - `X-Content-Type-Options: nosniff`
  - `X-Frame-Options: DENY`
  - `Referrer-Policy: no-referrer`
  - `Cache-Control: no-store`

---

## 4. Model, MLflow, Monitoring Degradation & Graceful Shutdown

- **Model & MLflow Isolation:** `ModelManager` enforces `model_load_timeout_seconds` using a bounded `ThreadPoolExecutor` (`shutdown(wait=False)` on timeout). Missing/corrupt MLflow artifacts or invalid signatures keep `/health` at `200`, report `503 MODEL_NOT_READY` on `/ready` and `/api/v1/predict`, and never download unapproved fallback models.
- **Note on Python Thread Timeouts:** Python cannot forcibly interrupt blocking C-level socket syscalls mid-flight; `shutdown(wait=False)` unblocks startup cleanly while `MLFLOW_HTTP_REQUEST_TIMEOUT` bounds underlying MLflow HTTP calls.
- **Prediction vs. Monitoring Isolation:** `BoundedMonitoringStore` uses `closing(...)` SQLite connections, `PRAGMA busy_timeout`, and graceful initialization error trapping. If SQLite fails at init or runtime (`MonitoringStoreError`), inference endpoints still return HTTP `200` predictions, increment `mlforge_monitoring_write_errors_total`, set `mlforge_monitoring_store_degraded = 1`, and report `status = "degraded"` on `/api/v1/monitoring/summary` and `/api/v1/monitoring/drift`.
- **Prometheus Independence:** `/metrics` renders in-process `prometheus_client` state with zero synchronous dependency on Prometheus or Grafana availability.
- **Graceful Shutdown & Sanitized Errors:** FastAPI `lifespan` cleanup runs `store.close()` (`PRAGMA wal_checkpoint(TRUNCATE)`), `manager.close()`, and flushes log handlers on shutdown (`STOPSIGNAL SIGTERM`, Compose `stop_grace_period: 20s`). Global and domain exception handlers return sanitized `ErrorResponse(error_code, message, request_id)` JSON with zero tracebacks or internal filesystem paths.

---

## 5. Prometheus Alert Rules & Centralized Thresholds

Centralized in `configs/training/default.yaml` (`monitoring.alerts`) and evaluated by [monitoring/prometheus/alerts.yml](file:///d:/MLForge%20—%20Production%20ML%20&%20MLOps%20Platform/monitoring/prometheus/alerts.yml) (`rule_files: ["alerts.yml"]` in [prometheus.yml](file:///d:/MLForge%20—%20Production%20ML%20&%20MLOps%20Platform/monitoring/prometheus/prometheus.yml)):

| Alert Name | Condition | Sustained For | Severity | Rationale |
| :--- | :--- | :--- | :--- | :--- |
| `MLForgeHighErrorRate` | HTTP 5xx ratio `> 5%` | `2m` | `warning` | Flags server-side faults without triggering on transient single 500s |
| `MLForgeHighLatencyP95` | HTTP p95 latency `> 1.0s` | `5m` | `warning` | Detects inference/MLflow tail slowdown cleanly within tabular REST SLA |
| `MLForgeSignificantDrift` | `mlforge_drift_status_code >= 2` | `5m` | `warning` | Corresponds to PSI `> 0.20` on features or predicted churn probabilities |
| `MLForgeApiUnavailable` | `up{job="mlforge-api"} == 0` | `1m` | `critical` | Fast alert when `/metrics` scrape target goes down |
| `MLForgeHighPredictionFailureRate` | Prediction error ratio `> 5%` | `2m` | `critical` | Separates model inference failures from HTTP transport errors |
| `MLForgeMonitoringStoreDegraded` | `mlforge_monitoring_store_degraded == 1` | `5m` | `warning` | Signals SQLite telemetry degradation while API continues scoring |

---

## 6. Container, Secret & CI Security Hardening

- **Container & Compose ([Dockerfile](file:///d:/MLForge%20—%20Production%20ML%20&%20MLOps%20Platform/Dockerfile), [docker-compose.yml](file:///d:/MLForge%20—%20Production%20ML%20&%20MLOps%20Platform/docker-compose.yml)):**
  - Non-root `appuser` (`uid 1001`) preserved; explicit `STOPSIGNAL SIGTERM`.
  - Compose adds `security_opt: ["no-new-privileges:true"]`, `cap_drop: ["ALL"]` (on `api`, `mlflow`, `mlflow-init`, `prometheus`, `grafana`), `read_only: true` with `tmpfs` (`noexec,nosuid`) and persistent named volumes (`api`, `mlflow-init`, `prometheus`, `grafana`), CPU/memory limits, internal-only `postgres` (no host port), and `127.0.0.1` loopback port binding for `mlflow`, `prometheus`, and `grafana`.
  - *PostgreSQL Limitation:* Official `postgres:16-alpine` entrypoint initializes permissions before dropping privileges via `su-exec`, so it uses `no-new-privileges:true` + `mem_limit`/`cpus` without `cap_drop: ALL` or `read_only: true`.
- **Secrets Architecture:** Zero hardcoded secrets in Git, `.env.example`, Compose, or logs (`JsonFormatter` redacts Bearer tokens and `AKIA...` keys). For Phase 6 AWS EC2 production deployments, production API keys (`MLFORGE_API_KEY`) should be injected from **AWS Secrets Manager** or **SSM Parameter Store (`SecureString`)** during EC2 SSM deployment rather than committed `.env` files.
- **CI Security Gates ([.github/workflows/ci.yml](file:///d:/MLForge%20—%20Production%20ML%20&%20MLOps%20Platform/.github/workflows/ci.yml), [scripts/ci_check_secrets.py](file:///d:/MLForge%20—%20Production%20ML%20&%20MLOps%20Platform/scripts/ci_check_secrets.py)):**
  - Local checks: `ruff`, `mypy`, `pytest`, `scripts/ci_check_secrets.py` (now scanning `monitoring/` too), and `docker compose --profile monitoring config -q`.
  - GitHub Actions checks: `pip-audit` runtime dependency CVE scan, **Trivy** Docker image vulnerability scan (`CRITICAL`/`HIGH` fixable gate), and **Trivy** `config` scan across `Dockerfile`, `docker-compose.yml`, and `infra/terraform/`.
