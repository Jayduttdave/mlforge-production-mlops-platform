# Phase 7 — Monitoring & Model Observability

Phase 7 instruments **MLForge** with production-oriented API observability, structured JSON logging, Prometheus metrics, Grafana dashboards, bounded prediction telemetry, and Population Stability Index (PSI) data and prediction drift detection without disrupting Phases 0–6.

---

## 1. Observability Architecture

```text
Client Request (+ optional X-Request-ID)
   │
   ▼
RequestCorrelationMiddleware
   ├── Validates or generates UUID X-Request-ID (echoed in response header)
   ├── Binds request_id via ContextVar (never placed in Prometheus labels)
   ├── Records low-cardinality HTTP Prometheus metrics
   └── Logs sanitized single-line JSON to stdout (Docker / CloudWatch awslogs)
   │
   ▼
FastAPI Route (/api/v1/predict, /api/v1/predict/batch)
   │
   ▼
ChurnPredictionService
   ├── ModelManager -> MLForge-Churn-Model@approved (MLflow Pipeline)
   ├── Updates Prometheus prediction & batch counters + latency histograms
   └── Persists anonymized features + probabilities to BoundedMonitoringStore (SQLite ring buffer)

Training Dataset + Loaded Approved Model
   │
   ▼
Reference Baseline Artifact (artifacts/monitoring/reference_baseline.json)
   │
   ▼
PSI Drift Detector (/api/v1/monitoring/drift)
   ├── Numerical features (quantile-bucketed PSI)
   ├── Categorical features (proportion PSI)
   └── Prediction probabilities (quantile-bucketed PSI + positive rate delta)
```

---

## 2. Request Correlation & CloudWatch-Compatible Structured Logs

`RequestCorrelationMiddleware` (`src/ml_platform/observability/middleware.py`) and `JsonFormatter` (`src/ml_platform/observability/logging.py`) emit single-line JSON records to `stdout` so both local Docker logs and Phase 6 Amazon CloudWatch `awslogs` ingest them directly without an extra logging daemon.

- **Incoming Header (`X-Request-ID`):** Accepted when matching `^[A-Za-z0-9_.-]{1,64}$`; omitted or malformed headers are safely replaced with a freshly generated UUIDv4.
- **Response Header:** Always echoes `X-Request-ID`.
- **PII & Secret Guardrails:** `JsonFormatter` enforces a strict `SAFE_EXTRA_FIELDS` allowlist (`method`, `path`, `status_code`, `latency_ms`, `model_name`, `model_alias`, `model_version`, `endpoint`, `batch_size`, `outcome`, `error_code`) and explicitly blocks `customerID`, `customer_id`, `password`, `secret`, `token`, `authorization`, `payload`, and `instances`.

Example log line:

```json
{"timestamp": "2026-12-13T12:19:12.000000+00:00", "level": "INFO", "logger": "ml_platform.serving.service", "request_id": "8e2a...", "message": "prediction_completed", "latency_ms": 2.41, "model_name": "MLForge-Churn-Model", "model_alias": "approved", "model_version": "2", "endpoint": "/api/v1/predict", "batch_size": 1, "outcome": "Yes"}
```

---

## 3. Prometheus Metrics & Cardinality Policy

The API exposes Prometheus text-format metrics at `GET /metrics` via `ObservabilityMetrics` (`src/ml_platform/observability/metrics.py`).

### HTTP Metrics
- `mlforge_http_requests_total{method, route, status_code}`
- `mlforge_http_request_latency_seconds{method, route}`
- `mlforge_http_requests_in_progress{method, route}` *(uses an explicit `KNOWN_ROUTES` allowlist / `"other"` fallback prior to router resolution)*

### Prediction & Drift Metrics
- `mlforge_predictions_total{model_name, model_version, endpoint, outcome}`
- `mlforge_prediction_latency_seconds{model_name, model_version, endpoint}`
- `mlforge_batch_predictions_total{model_name, model_version, status}`
- `mlforge_monitoring_positive_rate`
- `mlforge_drift_status_code` (`-2 = baseline_unavailable`, `-1 = insufficient_data`, `0 = no_drift`, `1 = moderate_drift`, `2 = significant_drift`)
- `mlforge_drifted_features_count`
- `mlforge_prediction_drift_psi`

> **Cardinality Rule:** High-cardinality values (`request_id`, `customerID`, raw payload attributes, arbitrary URL paths) are **never** attached to Prometheus labels.

---

## 4. Reference Baseline & PSI Drift Detection

### Generating the Reference Baseline
Generate or refresh `artifacts/monitoring/reference_baseline.json` deterministically from the verified Phase 1 dataset (`SHA-256: 16320c9c...`) and Phase 2 `@approved` model:

```bash
.venv/Scripts/python.exe -m ml_platform.monitoring.baseline --config configs/training/default.yaml
```

Captured baseline contents:
- **Metadata:** dataset SHA-256, model name and version, UTC generation timestamp, reference row count (`7,043`), and the 19 predictive feature names (no `customerID` or `Churn`).
- **Numerical Features (`tenure`, `MonthlyCharges`, `TotalCharges`):** mean, std, min, max, quantiles (`q10`, `q25`, `q50`, `q75`, `q90`), quantile cut-points, and expected bin proportions.
- **Categorical Features (16 columns):** category frequencies and proportions.
- **Prediction Baseline:** baseline positive churn prediction rate, mean predicted probability, and score quantile bin proportions.

### PSI Thresholds & Minimum Sample Guard
Configured via `MonitoringConfig` (`configs/training/default.yaml` + `MLFORGE_MONITORING_*` environment variables):

| PSI Range | Interpretation | Default Config Field | Default Threshold |
| :--- | :--- | :--- |---:|
| `PSI < 0.10` | No significant drift | — | — |
| `0.10 <= PSI <= 0.20` | Moderate drift | `moderate_drift_threshold` | `0.10` |
| `PSI > 0.20` | Significant drift | `numerical_drift_threshold`, `categorical_drift_threshold`, `prediction_drift_threshold` | `0.20` |

- **Minimum Sample Guard (`min_samples_for_drift`, default `30`):** When fewer than 30 recent predictions exist in the monitoring window, `/api/v1/monitoring/drift` returns `status = "insufficient_data"` instead of falsely reporting `"no_drift"`.
- **Missing Baseline Guard:** If `baseline_path` does not exist, `/api/v1/monitoring/drift` safely returns `status = "baseline_unavailable"`.

---

## 5. Bounded Monitoring Storage & API Endpoints

`BoundedMonitoringStore` (`src/ml_platform/monitoring/store.py`) persists anonymized feature snapshots (`FEATURE_COLUMNS` strict allowlist), model identity, latency, batch size, predicted probability, and binary label to SQLite (`artifacts/monitoring/monitoring.db` locally, `/app/artifacts/monitoring/monitoring.db` in Compose), pruning rows beyond `max_records` (default `5,000`) on every write.

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/metrics` | Prometheus scrape endpoint (`text/plain`) |
| `GET` | `/api/v1/monitoring/summary` | Rolling prediction totals, positive churn rate, average latency, and average batch size |
| `GET` | `/api/v1/monitoring/drift` | Feature-level and prediction PSI drift report against the reference baseline |

*(Existing `/health` liveness and `/ready` model-readiness semantics remain unchanged.)*

---

## 6. Local Prometheus & Grafana Stack (Docker Compose)

`docker-compose.yml` defines optional `prometheus` (`:9090`) and `grafana` (`:3000`) services under the `monitoring` Compose profile so default Phase 4/5 CI integration runs stay lightweight while full local observability launches with one command:

```bash
# Start PostgreSQL, MLflow, mlflow-init, FastAPI API (:8000), Prometheus (:9090), and Grafana (:3000)
docker compose --profile monitoring up -d --build
```

Provisioned configuration files:
- `monitoring/prometheus/prometheus.yml` — Scrapes `http://api:8000/metrics` every `15s`.
- `monitoring/grafana/provisioning/datasources/prometheus.yml` — Configures default Prometheus datasource (`http://prometheus:9090`).
- `monitoring/grafana/provisioning/dashboards/dashboards.yml` & `monitoring/grafana/dashboards/mlforge_observability.json` — Automatically loads the **MLForge API & ML Observability** dashboard covering API request rate/error rate/p95 latency/in-flight requests, total predictions/positive churn rate/outcome distribution/model version, and overall drift status/drifted features count/prediction PSI.
