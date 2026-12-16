# Phase 3 Completion Report — Production Model Serving (FastAPI)

**Project:** MLForge — Production ML + MLOps + Cloud Platform  
**Use Case:** Customer Churn / Retention Prediction  
**Phase Completed:** Phase 3 — Production Model Serving (FastAPI)  

---

## 1. Status

**Phase 3 — COMPLETE**

---

## 2. Implementation Summary

Phase 3 introduced a modular, typed **FastAPI** model serving layer (`Model Registry -> ModelManager -> ChurnPredictionService -> FastAPI Routes`) without duplicating preprocessing logic or modifying Phase 1–2 behavior:

| File Created / Modified | Purpose |
| :--- | :--- |
| [pyproject.toml](pyproject.toml) | Added direct `fastapi>=0.115.0,<1.0.0`, `uvicorn>=0.32.0,<1.0.0`, and dev `httpx>=0.27.0` |
| [uv.lock](uv.lock) | Updated lockfile (`99` resolved packages including `httpx==0.29.0`, `httpcore==1.0.9`) |
| [.env.example](.env.example) | Documented `MLFORGE_SERVING_*` environment overrides |
| [configs/training/default.yaml](configs/training/default.yaml) | Added `serving:` section (`host`, `port`, `model_name`, `model_alias: approved`, `max_batch_size: 100`) |
| [src/ml_platform/config/settings.py](src/ml_platform/config/settings.py) | Added `ServingConfig` and `MLFORGE_SERVING_*` env overrides |
| [src/ml_platform/config/__init__.py](src/ml_platform/config/__init__.py) | Exported `ServingConfig` |
| [src/ml_platform/serving/__init__.py](src/ml_platform/serving/__init__.py) | Exported serving app, config, `ModelManager`, and service classes |
| [src/ml_platform/serving/config.py](src/ml_platform/serving/config.py) | `ServingRuntimeConfig` loader with `MLFORGE_SERVING_*` and `MLFLOW_TRACKING_URI` support |
| [src/ml_platform/serving/schemas.py](src/ml_platform/serving/schemas.py) | Strict Pydantic v2 schemas for the 19 predictive features, responses, probes, and safe errors |
| [src/ml_platform/serving/model_manager.py](src/ml_platform/serving/model_manager.py) | Startup-only MLflow `@approved` / `@production` loader, metadata extractor, startup sanity validator, and inference wrapper |
| [src/ml_platform/serving/service.py](src/ml_platform/serving/service.py) | `ChurnPredictionService` decoupling routes from DataFrame scoring and `max_batch_size` enforcement |
| [src/ml_platform/serving/app.py](src/ml_platform/serving/app.py) | FastAPI `lifespan` app factory, exception handlers, probes, and `/api/v1/*` routes |
| [tests/unit/test_serving_config_and_schemas.py](tests/unit/test_serving_config_and_schemas.py) | Unit tests for serving config overrides and strict 19-feature schema validation |
| [tests/api/test_serving_api.py](tests/api/test_serving_api.py) | API tests covering probes, predictions, batch limits, `503` unloaded state, and `500` safe errors |
| [tests/integration/test_serving_e2e.py](tests/integration/test_serving_e2e.py) | E2E FastAPI + MLflow registry integration test confirming `1e-6` parity and latency sanity |
| [docs/SERVING.md](docs/SERVING.md) | Comprehensive Phase 3 serving architecture, schemas, and operations guide |
| [README.md](README.md) | Updated with Phase 3 FastAPI serving workflow and local Uvicorn command |
| [PHASE_3_COMPLETION_REPORT.md](PHASE_3_COMPLETION_REPORT.md) | This completion report |

---

## 3. Model Serving

Verified live against the local Phase 2 MLflow registry (`sqlite:///mlflow.db`):

- **Model URI:** `models:/MLForge-Churn-Model@approved`
- **Registry Alias:** `approved` (configurable to `production` via `MLFORGE_SERVING_MODEL_ALIAS=production`)
- **Resolved Model Version:** `2`
- **Run ID:** `c1a5c51806894144a619286b0e3b6215`
- **Model Type:** `LogisticRegression` (embedded inside the Phase 1/2 `sklearn.pipeline.Pipeline` with `ChurnDataCleaner`, `SimpleImputer`, `StandardScaler`, and `OneHotEncoder`)
- **Dataset SHA-256:** `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`
- **Startup Behavior:** FastAPI `lifespan` calls `ModelManager.load()` once on startup, validates signature inputs (`19` features) and sample inference, and keeps `/health` alive (`200`) while returning `503` on `/ready` and `/api/v1/*` if loading fails.

---

## 4. API Endpoints

| Endpoint | Method | Verified Response / Behavior |
| :--- | :--- | :--- |
| `/` | `GET` | `{"service": "MLForge Churn Prediction API", "version": "0.1.0", "status": "running"}` |
| `/health` | `GET` | `{"status": "ok"}` (`200` even when model is unloaded) |
| `/ready` | `GET` | `{"status": "ready", "model_loaded": true, "model_name": "MLForge-Churn-Model", "alias": "approved", "version": "2"}` (`503` when unloaded) |
| `/api/v1/model/info` | `GET` | Non-sensitive metadata (`model_name`, `alias`, `version`, `run_id`, `model_uri`, `model_type`, `dataset_sha256`, `signature_inputs`, `loaded_at_utc`, `status`) |
| `/api/v1/predict` | `POST` | Single churn prediction (`prediction`, `prediction_label`, `probability`, `model`, `latency_ms`) |
| `/api/v1/predict/batch` | `POST` | Bounded batch prediction (`predictions`, `count`, `model`, `latency_ms`), rejecting `> max_batch_size` with `422` (`BATCH_SIZE_EXCEEDED`) |
| `/docs`, `/redoc`, `/openapi.json` | `GET` | Interactive OpenAPI schema and Swagger UI |

---

## 5. Model Contract

`ChurnFeaturesRequest` strictly enforces the **19 predictive features** from the Phase 2 MLflow signature:

1. `tenure` (`int >= 0`)
2. `MonthlyCharges` (`float > 0`)
3. `TotalCharges` (`float | int | str | None`, supporting non-negative values and blank/null for `tenure=0`)
4. `gender` (`"Female" | "Male"`)
5. `SeniorCitizen` (`0 | 1`, booleans rejected)
6. `Partner` (`"Yes" | "No"`)
7. `Dependents` (`"Yes" | "No"`)
8. `PhoneService` (`"Yes" | "No"`)
9. `MultipleLines` (`"Yes" | "No" | "No phone service"`)
10. `InternetService` (`"DSL" | "Fiber optic" | "No"`)
11. `OnlineSecurity` (`"Yes" | "No" | "No internet service"`)
12. `OnlineBackup` (`"Yes" | "No" | "No internet service"`)
13. `DeviceProtection` (`"Yes" | "No" | "No internet service"`)
14. `TechSupport` (`"Yes" | "No" | "No internet service"`)
15. `StreamingTV` (`"Yes" | "No" | "No internet service"`)
16. `StreamingMovies` (`"Yes" | "No" | "No internet service"`)
17. `Contract` (`"Month-to-month" | "One year" | "Two year"`)
18. `PaperlessBilling` (`"Yes" | "No"`)
19. `PaymentMethod` (`"Bank transfer (automatic)" | "Credit card (automatic)" | "Electronic check" | "Mailed check"`)

Confirmed: `customerID` and `Churn` are **excluded** from `signature_inputs` and rejected by `extra="forbid"` (`HTTP 422 VALIDATION_ERROR`).

---

## 6. Prediction Validation

Tested `EXAMPLE_CHURN_FEATURES` through both FastAPI `POST /api/v1/predict` and direct `mlflow.sklearn.load_model("models:/MLForge-Churn-Model@approved")`:
- **FastAPI Response:** `prediction = 1`, `prediction_label = "Yes"`, `probability = 0.828981`
- **Direct MLflow Model:** `0.828981`
- **Absolute Parity Difference:** `0.0` (and batch E2E test verified `np.allclose(..., atol=1e-6)` across varied inputs including blank `TotalCharges = " "`).

---

## 7. Testing & Quality Checks

| Check | Command | Result |
| :--- | :--- | :--- |
| **Pytest + Coverage** | `.venv\Scripts\pytest.exe` *(run with loopback sockets permitted)* | **57 passed in 138.85s**, **92% line coverage** (`1,284` statements, `101` missed; `serving/app.py`, `serving/config.py`, `serving/service.py` at **100%**) |
| **Ruff Lint** | `.venv\Scripts\ruff.exe check .` | **All checks passed** (`0` errors) |
| **Ruff Format** | `.venv\Scripts\ruff.exe format --check .` | **57 files already formatted** |
| **Mypy Strict Typing** | `.venv\Scripts\mypy.exe src` | **Success: no issues found in 26 source files** |

*(Note: On Windows, Python `asyncio`/`anyio` used by FastAPI `TestClient` creates a loopback `socketpair` for event-loop wakeups, which hangs in a network-blocked sandbox and runs normally outside the network-blocked sandbox.)*

---

## 8. Performance Sanity Check

Measured via `TestClient(create_app())` against the live local `sqlite:///mlflow.db` (`models:/MLForge-Churn-Model@approved`, version `2`):

- **Model Load + App Startup Time:** `3,436.0 ms` (`~3.44 s`, within Phase 0 `< 5 s` target)
- **Single Prediction HTTP Latency (`POST /api/v1/predict`):** `34.24 ms` end-to-end HTTP (`29.021 ms` internal service scoring)
- **Batch 25-Record HTTP Latency (`POST /api/v1/predict/batch`):** `38.93 ms`

---

## 9. Security Baseline

- Strict Pydantic v2 validation (`extra="forbid"`, literal enums, numeric finiteness/bounds, boolean rejection on integer fields).
- `max_batch_size` (`100`) enforced to prevent oversized batch scoring payloads.
- Client input can never set or override the MLflow model URI (`models:/<model_name>@<alias>` comes strictly from runtime config).
- Structured `ErrorResponse` envelopes hide Python tracebacks, filesystem paths, and SQLite/tracking URIs.
- Zero secrets committed; all overrides via `.env` / environment variables.

---

## 10. Phase Boundary Verification

Confirmed **Phase 4–9 functionality was NOT implemented**:
- No `Dockerfile` or `docker-compose.yml`
- No GitHub Actions CI/CD workflows
- No AWS (`S3`, `ECR`, `EC2`, `IAM`, `CloudWatch`) code or manifests
- No Prometheus metrics endpoint, Grafana dashboards, drift detection, or Kubernetes manifests
- No auto-promotion to `@production` (`promote_to_production` remains `false`)

---

## 11. Known Limitations

- **Single-Process Local Serving:** Runs against local `sqlite:///mlflow.db` and `./mlartifacts`; container packaging and remote tracking/artifact stores are deferred to Phases 4 and 6.
- **No Structured Request Correlation Logs / Prometheus Metrics Yet:** `X-Request-ID` middleware, JSON stdout logging, rate limiting, and `/metrics` are scoped for Phases 7–8.
- **Starlette `TestClient` Deprecation Warning:** Starlette `1.10.0` emits a warning when `httpx` is used instead of `httpx2` in tests; runtime FastAPI/Uvicorn serving is unaffected.

---

## 12. Phase 4 Handoff

Phase 4 (**Docker & Local Production Environment**) will consume Phase 3 directly:
1. Containerize `ml_platform.serving.app:app` in a multi-stage non-root `Dockerfile` (`python:3.12-slim`) running `uvicorn ml_platform.serving.app:app --host 0.0.0.0 --port 8000`.
2. Wire `docker-compose.yml` for local multi-container execution (`api`, `mlflow`, `postgres`) using `MLFLOW_TRACKING_URI` / `MLFORGE_SERVING_MODEL_ALIAS` environment variables.
3. Use `GET /health` and `GET /ready` for container healthchecks.
