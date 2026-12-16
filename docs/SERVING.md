# Production Model Serving (`docs/SERVING.md`)

This document specifies the Phase 3 **FastAPI** production serving layer for **MLForge**, bridging the Phase 2 MLflow Model Registry (`@approved` / `@production`) and REST clients without duplicating preprocessing or retraining inside the API.

---

## 1. Serving Architecture

```text
Client
   │
   ▼
FastAPI (app.py) — Thin Versioned Routes & Exception Handlers
   │
   ▼
Pydantic v2 Validation (schemas.py) — Exact 19 Predictive Features
   │
   ▼
ChurnPredictionService (service.py) — DataFrame Conversion & Thresholding
   │
   ▼
ModelManager (model_manager.py) — Startup Loading & Metadata Resolution
   │
   ▼
MLflow Model Registry (models:/MLForge-Churn-Model@approved)
   │
   ▼
Embedded Sklearn Pipeline (ChurnDataCleaner -> ColumnTransformer -> Classifier)
```

---

## 2. MLflow Model Loading

- **Startup-Only Loading:** FastAPI's `lifespan` context manager calls `ModelManager.load()` once at application startup—never per prediction request.
- **Dynamic Alias URI:** Built internally as `models:/<model_name>@<model_alias>` (default: `models:/MLForge-Churn-Model@approved`). Client requests can **never** specify or override the model URI.
- **Startup Validation:** Upon loading, `ModelManager` verifies:
  1. The registered alias resolves to a concrete version and run ID in MLflow.
  2. The model exposes a valid MLflow signature matching the 19 predictive Telco features.
  3. The loaded `sklearn.pipeline.Pipeline` executes `predict_proba()` cleanly on a representative input sample with valid `[0.0, 1.0]` probabilities.
- **Safe Failure:** If MLflow or the model alias is unavailable at startup, the app remains alive for `/health` liveness while `/ready` and prediction endpoints return `503 Service Unavailable`.

---

## 3. Model Alias Strategy

- Default serving alias: **`approved`** (`models:/MLForge-Churn-Model@approved`).
- Production override: set `MLFORGE_SERVING_MODEL_ALIAS=production` to serve `models:/MLForge-Churn-Model@production` once promoted.
- Numeric versions (e.g., `/2`) are **never** hardcoded in serving code or configs; version resolution happens dynamically at startup and is surfaced in `/ready`, `/api/v1/model/info`, and prediction responses.

---

## 4. Model Lifecycle Integration

```text
Phase 1/2 Training -> @candidate -> [4 Validation Gates] -> @approved -> (Serving Default)
                                                                 │
                                                                 ▼ (Explicit Promotion)
                                                            @production
```

The serving API is strictly **read-only** with respect to training and registry mutations.

---

## 5. API Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Basic service metadata (`service`, `version`, `status`) |
| `GET` | `/health` | Process liveness probe (`{"status": "ok"}`, independent of model load state) |
| `GET` | `/ready` | Readiness probe confirming MLflow model is loaded and validated (`200` or `503`) |
| `GET` | `/api/v1/model/info` | Non-sensitive loaded model metadata (`model_name`, `alias`, `version`, `run_id`, `model_type`, `dataset_sha256`, `signature_inputs`, `loaded_at_utc`, `status`) |
| `POST` | `/api/v1/predict` | Single customer churn prediction |
| `POST` | `/api/v1/predict/batch` | Bounded batch customer churn scoring |
| `GET` | `/docs`, `/redoc`, `/openapi.json` | Interactive OpenAPI/Swagger documentation |

All prediction endpoints are strictly versioned under `/api/v1/`.

---

## 6. Request Schemas

`ChurnFeaturesRequest` (`src/ml_platform/serving/schemas.py`) strictly mirrors the 19 predictive features in the Phase 2 MLflow signature:
- Numeric: `tenure` (`int >= 0`), `MonthlyCharges` (`float > 0`), `TotalCharges` (`float | int | str | None`, supporting non-negative numbers and blank/null values for `tenure=0` customers).
- Binary/Categorical: `SeniorCitizen` (`0 | 1`, booleans rejected), `gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod` using exact dataset `Literal[...]` enums.
- **Leakage / Schema Protection:** `model_config = ConfigDict(extra="forbid")` rejects `customerID`, `Churn`, or any unexpected extra fields with HTTP `422`.

---

## 7. Response Schemas

### Single Prediction (`POST /api/v1/predict`)
```json
{
  "prediction": 1,
  "prediction_label": "Yes",
  "probability": 0.742105,
  "model": {
    "name": "MLForge-Churn-Model",
    "alias": "approved",
    "version": "2"
  },
  "latency_ms": 2.415
}
```
- Binary decision (`0 -> "No"`, `1 -> "Yes"`) is computed from the unrounded `predict_proba` score against `decision_threshold` (`0.50`); `probability` is rounded to 6 decimal places only for presentation.

---

## 8. Health & Readiness

- **`GET /health`:** Always returns `200 {"status": "ok"}` while the FastAPI process is running—used for liveness checks without touching MLflow or running inference.
- **`GET /ready`:** Returns `200` with `model_loaded: true` and resolved `version` only when `ModelManager.is_ready` is `True`; otherwise returns `503` with `ErrorResponse(error_code="MODEL_NOT_READY", ...)`.

---

## 9. Batch Prediction

`POST /api/v1/predict/batch` accepts `{"instances": [ ... ]}` (`min_length=1`) and scores all instances in one vectorized DataFrame call through `ModelManager`:
- Enforces `len(instances) <= max_batch_size` (default `100`), returning HTTP `422` (`BATCH_SIZE_EXCEEDED`) if exceeded.
- Returns `predictions`, `count`, `model`, and `latency_ms`.

---

## 10. Local Execution

Ensure Phase 2 MLflow registry is populated (via `python -m ml_platform.training.train`), then start Uvicorn:

```bash
.venv/Scripts/uvicorn.exe ml_platform.serving.app:app --host 0.0.0.0 --port 8000
```
Open Swagger UI at `http://127.0.0.1:8000/docs`.

---

## 11. Configuration

Configured in `configs/training/default.yaml` (`serving:` + `mlflow:` sections) with environment overrides:

| Environment Variable | Default | Purpose |
| :--- | :--- | :--- |
| `MLFORGE_MLFLOW_TRACKING_URI` / `MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` | MLflow tracking & registry backend URI |
| `MLFORGE_SERVING_HOST` | `0.0.0.0` | Uvicorn bind host |
| `MLFORGE_SERVING_PORT` | `8000` | Uvicorn bind port |
| `MLFORGE_SERVING_MODEL_NAME` | `MLForge-Churn-Model` | Registered MLflow model name |
| `MLFORGE_SERVING_MODEL_ALIAS` | `approved` | Registry alias (`approved` or `production`) |
| `MLFORGE_SERVING_MAX_BATCH_SIZE` | `100` | Maximum records per `/api/v1/predict/batch` call |

---

## 12. Error Handling

All handled errors return a sanitized `ErrorResponse`:
```json
{
  "error_code": "MODEL_NOT_READY",
  "message": "Model is currently unavailable for inference."
}
```
- `422 VALIDATION_ERROR`: Missing fields, invalid types/enums, or forbidden fields (`customerID`, `Churn`).
- `422 BATCH_SIZE_EXCEEDED`: Batch exceeds `max_batch_size`.
- `503 MODEL_NOT_READY`: Model failed to load or MLflow was unavailable.
- `500 PREDICTION_FAILED`: Unexpected inference error (never leaks stack traces, local paths, or DB URIs).

---

## 13. Testing

Phase 3 test coverage spans:
- **Unit (`tests/unit/test_serving_config_and_schemas.py`):** Config defaults/overrides, valid & blank `TotalCharges`, rejection of `customerID`/`Churn`/booleans/invalid values.
- **API (`tests/api/test_serving_api.py`):** `/`, `/health`, `/ready`, `/api/v1/model/info`, `/api/v1/predict`, `/api/v1/predict/batch`, batch size limits, `503` unloaded handling, `500` safe failure.
- **E2E Integration & Latency (`tests/integration/test_serving_e2e.py`):** Verifies HTTP API predictions match `mlflow.sklearn.load_model(...)` outputs to `1e-6` and checks startup/inference latency bounds.

---

## 14. Training-Serving Skew Prevention

FastAPI performs **zero** manual imputation, scaling, encoding, or feature engineering. Validated request dicts are passed directly as a Pandas DataFrame into the serialized Phase 1/2 `sklearn.pipeline.Pipeline` loaded from MLflow—guaranteeing `ChurnDataCleaner` and `ColumnTransformer` execute identical logic in training and serving.
