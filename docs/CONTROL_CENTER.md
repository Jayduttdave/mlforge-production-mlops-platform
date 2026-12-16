# MLForge Control Center (`/dashboard`)

**MLForge Control Center** provides an internal SaaS/ML-platform web interface directly inside the FastAPI serving process at **`/dashboard`** while keeping OpenAPI Swagger (`/docs`), ReDoc (`/redoc`), and `/openapi.json` completely unchanged.

---

## 1. Routes & Architecture

```text
Browser -> GET /dashboard                     (index.html UI shell)
        -> GET /dashboard/assets/*            (styles.css, api_client.js, components.js, app.js)
        -> GET /dashboard/api/context         (read-only environment, registry aliases, limits, evaluation JSON)
        -> GET /health, /ready, /metrics      (live probes & Prometheus exposition)
        -> GET /api/v1/model/info             (loaded @approved pipeline metadata)
        -> POST /api/v1/predict, /batch       (real MLflow sklearn inference)
        -> GET /api/v1/monitoring/summary, /drift (rolling SQLite & PSI drift telemetry)
```

- **Zero Extra Frontend Build Dependencies:** Assets live directly under `src/ml_platform/serving/dashboard/static/` inside the Python package wheel so the existing multi-stage `Dockerfile` (`read_only: true`, non-root `appuser`) serves the Control Center automatically without Node/npm build tooling.
- **No Fabricated State:** Health, model readiness, latency, prediction counts, registry aliases, and PSI drift values come strictly from live backend APIs and verified repository artifacts (`artifacts/metrics/`, `artifacts/monitoring/reference_baseline.json`). If AWS or Prometheus containers are not running locally, the Infrastructure and Monitoring views explicitly report `Configured / Not Live` or `Insufficient telemetry for historical visualization`.
- **Auth & Security Compatibility:** `/dashboard` and `/dashboard/assets/*` serve static shell files without exposing secrets, while `/dashboard/api/context`, `/metrics`, and `/api/v1/*` remain protected by `SecurityHardeningMiddleware` when `MLFORGE_API_AUTH_ENABLED=true` (operators can enter a session `X-API-Key` via the top-bar **Auth** button).

---

## 2. Dashboard Modules & Reusable Components (`components.js`)

- **Views:** Overview, Model Registry, Prediction Lab (Single + Batch up to `max_batch_size=100`), Monitoring, Drift Detection, Infrastructure, CI/CD, Security, Architecture Diagram, and API Documentation Hub.
- **Reusable Components:** `StatusBadge`, `MetricCard`, `ModelCard`, `PredictionResult`, `PredictionForm`, `DriftTable`, `MonitoringChart`, `InfrastructureCard`, `SecurityControl`, `PipelineStep`, `ArchitectureDiagram`, `ErrorState`, `LoadingState`.

---

## 3. Startup Instructions

### Local Python / Uvicorn
```bash
.venv/Scripts/uvicorn.exe ml_platform.serving.app:app --host 127.0.0.1 --port 8000
```
Open:
- Control Center: `http://127.0.0.1:8000/dashboard`
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

### Docker Compose
```bash
docker compose up -d --build
# Or with Prometheus (:9090) and Grafana (:3000):
docker compose --profile monitoring up -d --build
```
Open `http://127.0.0.1:8000/dashboard` (automatically detects `ENV: DOCKER` via container runtime indicators).

---

## 4. Demo & Screenshot Checklist

1. **Overview (`#overview`):** Capture API `HEALTHY`, Model `READY`, `v2`, `LogisticRegression`, holdout `0.6703` PR-AUC / `0.7861` Recall / `0.8477` ROC-AUC cards, and sidebar system status.
2. **Model Registry (`#model`):** Show `@candidate`, `@approved`, `@production` aliases, `dataset_sha256`, and validated 19-feature signature chips.
3. **Prediction Lab (`#predictions`):** Select *High-Risk Fiber / Month-to-Month* preset -> submit -> capture Churn Risk score (`82.9%` / `HIGH RISK`), `request_id`, latency, and Batch Prediction summary table.
4. **Monitoring & Drift (`#monitoring`, `#drift`):** Show live `/metrics` histograms, `Feature | PSI | Status` table (or `INSUFFICIENT DATA` below `30` samples), and honest empty states.
5. **Infrastructure, CI/CD, Security & Architecture (`#infrastructure`, `#cicd`, `#security`, `#architecture`):** Capture `LOCAL` + `Configured / Not Live` AWS distinction, `89` tests / `92%` coverage baseline, Phase 8 controls checklist, and SVG platform diagram.
