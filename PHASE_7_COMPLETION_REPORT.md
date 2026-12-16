# Phase 7 Completion Report — Monitoring & Model Observability

**Project:** MLForge — Production ML + MLOps + Cloud Platform  
**Use Case:** Customer Churn / Retention Prediction  
**Phase:** Phase 7 — Monitoring & Model Observability  

---

## 1. Status

**Phase 7 — IMPLEMENTATION COMPLETE / VERIFIED VIA PYTHON TESTS & COMPOSE VALIDATION (LIVE DOCKER CONTAINER RUNTIME & CLOUDWATCH PENDING)**

- **Verified locally (`77/77` pytest passed, `92%` coverage; `ruff check .` & `ruff format --check .` passed; `mypy src` `0` issues across `34` files; `scripts/ci_check_secrets.py` passed):**
  - Request correlation middleware (`X-Request-ID` validation/UUID generation/echoing)
  - Structured JSON logging to `stdout` without PII or `customerID`
  - Prometheus metrics (`GET /metrics`, low-cardinality HTTP + ML + drift metrics)
  - Bounded SQLite monitoring store (`BoundedMonitoringStore`, `5,000`-row retention cap)
  - Reference baseline generation from real Phase 1 IBM Telco dataset (`7,043` rows, `SHA-256: 16320c9c...`) and Phase 2 `MLForge-Churn-Model` v2 (`@approved`) -> [artifacts/monitoring/reference_baseline.json](artifacts/monitoring/reference_baseline.json)
  - PSI drift engine (`no_drift`, `moderate_drift`, `significant_drift`, `insufficient_data`, `baseline_unavailable`)
  - Monitoring API routes (`/metrics`, `/api/v1/monitoring/summary`, `/api/v1/monitoring/drift`) while keeping `/health` and `/ready` intact
  - `docker compose --profile monitoring config -q` validated Prometheus/Grafana/API service definitions and YAML/JSON provisioning files.
- **Not verified live (environmental boundary):**
  - Live `docker compose --profile monitoring up -d` scrape cycle (`Prometheus :9090` -> `api:8000/metrics`) and Grafana UI rendering (`Grafana :3000`) could not be executed because the Docker Desktop daemon is not running on this workstation (`open //./pipe/docker_engine` unavailable).
  - Live AWS CloudWatch `awslogs` ingestion remains pending live AWS provisioning (Phase 6).

---

## 2. Observability Architecture

```text
Client Request
   │ (+ optional X-Request-ID)
   ▼
RequestCorrelationMiddleware
   ├── Validated/generated X-Request-ID echoed on HTTP responses
   ├── Single-line JSON stdout access & inference logs (CloudWatch-compatible)
   └── Low-cardinality Prometheus HTTP metrics
   │
   ▼
FastAPI Routes (/health, /ready, /metrics, /api/v1/predict, /predict/batch, /monitoring/*)
   │
   ▼
ChurnPredictionService
   ├── ModelManager -> MLForge-Churn-Model@approved (MLflow Pipeline)
   ├── Prometheus prediction/batch/drift metrics (GET /metrics)
   └── BoundedMonitoringStore (SQLite, max 5,000 anonymized rows)
          │
          ▼
   PSI Drift Evaluator vs. Reference Baseline (artifacts/monitoring/reference_baseline.json)
```

---

## 3. Request Correlation & Structured Logging

- Implemented in [src/ml_platform/observability/logging.py](src/ml_platform/observability/logging.py) and [src/ml_platform/observability/middleware.py](src/ml_platform/observability/middleware.py).
- Incoming `X-Request-ID` headers are accepted only if matching `^[A-Za-z0-9_.-]{1,64}$`; missing or malformed values are replaced with a fresh `UUIDv4` and echoed in `X-Request-ID`.
- `JsonFormatter` writes single-line JSON to `sys.stdout` (directly ingested by Docker logs and Phase 6 AWS CloudWatch `awslogs` with zero sidecar daemon).
- `SAFE_EXTRA_FIELDS` allowlist + `FORBIDDEN_LOG_KEYS` guard (`customerID`, `customer_id`, `password`, `secret`, `token`, `authorization`, `payload`, `instances`) prevent raw customer data or credentials from appearing in logs.

---

## 4. Prometheus Metrics & Cardinality Guardrails

- Implemented in [src/ml_platform/observability/metrics.py](src/ml_platform/observability/metrics.py) using `prometheus-client==0.26.0` (pinned in [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock)), exposed on `GET /metrics`.
- **HTTP Metrics:**
  - `mlforge_http_requests_total` (`method`, `route`, `status_code`)
  - `mlforge_http_request_latency_seconds` (`method`, `route`)
  - `mlforge_http_requests_in_progress` (`method`, `route` bounded to `KNOWN_ROUTES` / `"other"`)
- **ML & Drift Metrics:**
  - `mlforge_predictions_total` (`model_name`, `model_version`, `endpoint`, `outcome`)
  - `mlforge_prediction_latency_seconds` (`model_name`, `model_version`, `endpoint`)
  - `mlforge_batch_predictions_total` (`model_name`, `model_version`, `status`)
  - `mlforge_monitoring_positive_rate`
  - `mlforge_drift_status_code` (`-2` baseline unavailable, `-1` insufficient data, `0` no drift, `1` moderate drift, `2` significant drift)
  - `mlforge_drifted_features_count`
  - `mlforge_prediction_drift_psi`
- Strictly zero `request_id` or `customerID` labels in Prometheus telemetry.

---

## 5. Reference Baseline

Generated deterministically against the local dataset and MLflow registry via `.venv\Scripts\python.exe -m ml_platform.monitoring.baseline`:

- **Artifact:** `artifacts/monitoring/reference_baseline.json` (`7,542` bytes)
- **Dataset Lineage:** `7,043` rows, `19` predictive features (excluding `customerID` and `Churn`), `SHA-256 = 16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`
- **Model Identity:** `MLForge-Churn-Model` version `2`
- **Captured Statistics:**
  - Numerical (`tenure`, `MonthlyCharges`, `TotalCharges`): `mean`, `std`, `min`, `max`, quantiles (`q10`, `q25`, `q50`, `q75`, `q90`), decile `cut_points`, `bin_proportions`
  - Categorical (`16` features): category frequencies and proportions
  - Prediction baseline: `positive_rate = 0.403805`, `mean_probability = 0.412221`, probability `cut_points` and `bin_proportions`

---

## 6. Drift Detection, Thresholds & Bounded Storage

- **Configuration ([MonitoringConfig](src/ml_platform/config/settings.py) & [configs/training/default.yaml](configs/training/default.yaml)):**
  - `window_size = 500`, `min_samples_for_drift = 30`, `max_records = 5000`, `psi_bins = 10`
  - `moderate_drift_threshold = 0.10` (`0.10 <= PSI <= 0.20` -> `moderate_drift`)
  - `numerical_drift_threshold = 0.20`, `categorical_drift_threshold = 0.20`, `prediction_drift_threshold = 0.20` (`PSI > 0.20` -> `significant_drift`)
- **Minimum Sample Guard:** Returns `status = "insufficient_data"` when `< min_samples_for_drift` observations are available, and `status = "baseline_unavailable"` if no reference baseline file is loaded.
- **Storage ([BoundedMonitoringStore](src/ml_platform/monitoring/store.py)):** Thread-safe SQLite ring buffer storing strictly allowlisted `FEATURE_COLUMNS` plus prediction metadata and pruning excess rows beyond `max_records` on every write.
- **Monitoring API ([src/ml_platform/serving/app.py](src/ml_platform/serving/app.py)):**
  - `GET /api/v1/monitoring/summary`
  - `GET /api/v1/monitoring/drift`
  - Existing `/health` and `/ready` contracts preserved.

---

## 7. Prometheus, Grafana & Docker Compose Integration

- [monitoring/prometheus/prometheus.yml](monitoring/prometheus/prometheus.yml): Scrapes `http://api:8000/metrics` every `15s`.
- [monitoring/grafana/provisioning/datasources/prometheus.yml](monitoring/grafana/provisioning/datasources/prometheus.yml) & [monitoring/grafana/provisioning/dashboards/dashboards.yml](monitoring/grafana/provisioning/dashboards/dashboards.yml): Provision Prometheus datasource (`http://prometheus:9090`) and load dashboards automatically.
- [monitoring/grafana/dashboards/mlforge_observability.json](monitoring/grafana/dashboards/mlforge_observability.json): 11-panel dashboard across API (request rate, error rate, p95 latency, in-flight requests), ML (total predictions, positive rate, outcome distribution, predictions by model version), and Drift (overall status, drifted feature count, prediction PSI).
- [docker-compose.yml](docker-compose.yml): Added optional `prometheus` (`:9090`) and `grafana` (`:3000`) services under `profiles: ["monitoring"]`, plus `monitoring-data` named volume mounted at `/app/artifacts/monitoring` (with non-root permissions ensured in [Dockerfile](Dockerfile)).

---

## 8. Verification Summary

| Check | Outcome | Notes |
| :--- | :--- | :--- |
| `.venv\Scripts\ruff.exe check .` | **PASSED** | `0` lint issues |
| `.venv\Scripts\ruff.exe format --check .` | **PASSED** | `85` files formatted |
| `.venv\Scripts\mypy.exe src` | **PASSED** | `0` strict type errors across `34` files |
| `.venv\Scripts\python.exe scripts\ci_check_secrets.py` | **PASSED** | Clean secret & Docker-context hygiene |
| `.venv\Scripts\python.exe -m ml_platform.monitoring.baseline` | **PASSED** | Generated `artifacts/monitoring/reference_baseline.json` (`7,043` rows, model v2) |
| `.venv\Scripts\pytest.exe` *(unsandboxed on Windows due to AnyIO `TestClient` loopback socketpair)* | **PASSED (`77/77`, `92%` cov)** | Includes all Phase 1–6 tests plus `9` new unit/API monitoring & observability tests |
| `docker compose --profile monitoring config -q` | **PASSED** | Validated full Compose + monitoring profile YAML |
| Live `docker compose --profile monitoring up -d` | **NOT EXECUTED** | Docker Desktop daemon not running locally |
| Live AWS CloudWatch logs | **NOT EXECUTED** | AWS account provisioning pending (Phase 6) |

---

## 9. Phase Boundary & Known Limitations

- **Phase 8–9 Excluded:** No TLS/HTTPS termination, API rate limiting/auth, secret manager rotation, automated retraining triggers, or alerting webhooks were implemented.
- **SQLite Monitoring Store Scope:** `BoundedMonitoringStore` targets single-instance deployments (matching Phase 6 single-EC2 architecture); horizontal multi-replica deployments would require moving aggregate monitoring storage to PostgreSQL.

---

## 10. Phase 8 Handoff

Phase 8 (**Reliability, Security & Production Hardening**) will build directly on Phase 7:
1. Harden API ingress security (TLS/reverse-proxy architecture, rate limiting, request payload limits, optional API auth).
2. Add operational alerting rules (Prometheus alert rules / CloudWatch metric alarms on 5xx spikes, latency regression, or `significant_drift`).
3. Validate security scanning, secret management, and resilience under fault/timeout conditions.
