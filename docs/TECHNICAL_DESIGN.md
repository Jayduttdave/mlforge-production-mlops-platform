# Technical Design Specification

This document specifies the internal software architecture, data contracts, preprocessing parity guarantees, API schemas, observability standards, reproducibility controls, and testing pyramid for **MLForge** (`src/ml_platform`).

---

## 1. Python Package Design (`src/ml_platform`)

All application logic lives in an installable Python 3.12 package managed via `pyproject.toml`.

| Subpackage | Responsibility |
| :--- | :--- |
| `ml_platform.config` | Pydantic `BaseSettings` for runtime env vars + typed YAML loaders for training/feature configs |
| `ml_platform.data` | Dataset loading (local/S3), strict schema validation, data quality assertions, deterministic splitting |
| `ml_platform.features` | Reusable Scikit-learn `BaseEstimator`/`TransformerMixin` steps & `ColumnTransformer` builders |
| `ml_platform.models` | Model factory (`logistic_regression`, `random_forest`, `gradient_boosting`, `xgboost`) & MLflow pyfunc/sklearn wrappers |
| `ml_platform.training` | Deterministic CLI (`python -m ml_platform.training.train`), seed orchestration, training & MLflow logging |
| `ml_platform.evaluation` | Churn metric computation, threshold optimization, confusion matrix, promotion gate validation |
| `ml_platform.api` | FastAPI app factory, `lifespan` model loader, Pydantic request/response schemas, `/api/v1` routers |
| `ml_platform.monitoring` | Prometheus metric collectors, reference baseline extraction, data/prediction drift evaluators |
| `ml_platform.observability` | Structured JSON logger, `X-Request-ID` correlation middleware, PII/secret redaction filters |
| `ml_platform.utils` | SHA-256 dataset/config hashing, global seed setter, safe I/O helpers |

---

## 2. Data Pipeline & Anti-Leakage Design

### 2.1 Pipeline Stages
```text
Data Ingestion -> Schema Validation -> Data Quality Checks -> Train/Val/Test Split -> Feature Engineering -> Training -> Evaluation
```

### 2.2 Schema Validation & Data Quality Controls
Before any split or model code executes, raw inputs pass through a declarative schema validator:
1. **Schema Mismatch & Missing Columns:** Verify exact presence of required feature columns and target column (`churn`), rejecting missing required columns or unexpected schema drift.
2. **Data Type Enforcement:** Validate numeric (`int64`/`float64`), boolean, and categorical (`string`/`category`) column dtypes, failing fast on unparseable strings in numeric columns.
3. **Domain & Range Checks:** Enforce business constraints (e.g., `tenure_months >= 0`, `monthly_charges > 0`, `total_charges >= 0`, `contract_type` in allowed enum set).
4. **Null & Duplicate Policy:** Enforce configurable missingness ceilings per column and reject duplicate `customer_id` primary keys within a single snapshot.
5. **Target Integrity:** Verify binary target (`0`/`1`) with zero nulls and expected class balance bounds.

### 2.3 Target Leakage Prevention
- **Split-First Rule:** Stratified `Train / Validation / Test` splitting (`70% / 15% / 15%`) happens **strictly before** any stateful preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, target/frequency encoding, or SMOTE/class weighting).
- **Identifier & Post-Outcome Exclusion:** `customer_id` and any post-churn columns (e.g., cancellation reason, churn timestamp, retention offer outcome) are explicitly stripped from the feature matrix via allowlisted feature schemas.
- **Temporal Guard (when timestamped):** If snapshot dates are present, split chronologically (`train < val < test`) rather than randomly so future customer behavior never leaks into training folds.

### 2.4 Training / Inference Preprocessing Parity
Training-serving skew is eliminated by binding preprocessing and estimation into a **single serialized `sklearn.pipeline.Pipeline`**:
- Numeric features: deterministic imputation (median) + scaling where appropriate (`StandardScaler` for linear models; optional pass-through for tree models).
- Categorical features: explicit `OneHotEncoder(handle_unknown="ignore")` or ordinal mapping with pinned category vocabularies.
- Engineered ratios (e.g., `avg_monthly_spend`, `tenure_bucket`, `support_tickets_per_month`) are implemented inside a stateless custom transformer (`ChurnFeatureEngineer`) inside the same pipeline.
- **Result:** The FastAPI service passes raw validated feature dictionaries/DataFrames into the exact fitted `Pipeline` artifact loaded from MLflow/S3—guaranteeing identical transformations in training and production.

---

## 3. Training CLI & Model Evaluation Design

### 3.1 Deterministic Training Interface
Training is invoked from the CLI without notebooks:
```bash
python -m ml_platform.training.train --config configs/training/xgboost.yaml
```
The entrypoint:
1. Loads and validates the YAML configuration + environment settings.
2. Fixes random seeds (`PYTHONHASHSEED`, `random`, `numpy`, `scikit-learn` `random_state`, `xgboost` `seed`).
3. Loads and hashes the dataset (`sha256`), validates schema & quality, and performs the deterministic split.
4. Fits the preprocessing + model pipeline on `train`, tunes/evaluates on `validation`, and runs final locked evaluation on `test`.
5. Logs parameters, metrics, confusion matrix, feature schema, dataset hash, Git SHA, and model artifact to MLflow.

### 3.2 Evaluation Metrics for Imbalanced Churn
Customer churn datasets are typically imbalanced (e.g., 15%–27% positive churn rate). Optimizing raw **Accuracy** is misleading: a trivial majority-class classifier can achieve 80%+ accuracy while failing to detect a single churner.

Therefore, evaluation tracks a comprehensive metric suite with explicit prioritization:

| Metric | Role in Churn Evaluation |
| :--- | :--- |
| **PR-AUC (Average Precision)** | **Primary selection metric.** Summarizes precision-recall trade-off across all thresholds without being inflated by abundant true negatives. |
| **Recall (Sensitivity)** | **Primary operational constraint.** Measures the fraction of actual churners caught; missing a churner (False Negative) loses lifetime customer revenue. |
| **ROC-AUC** | Secondary ranking metric measuring overall probability discrimination across classes. |
| **Precision** | Controls retention campaign waste (False Positives receive unnecessary discounts/outreach). |
| **F1-Score / F-beta** | Balances Precision and Recall at the chosen decision threshold. |
| **Accuracy & Confusion Matrix** | Logged for completeness and error-type inspection (`TP`, `FP`, `TN`, `FN`), never used alone for model promotion. |

Decision thresholds (default `0.50` vs. tuned threshold maximizing F-beta or business cost) are calibrated strictly on the **validation** split and persisted as model metadata.

---

## 4. Production API Technical Specification

### 4.1 Endpoints & Versioning
Health probes sit at root; inference endpoints are versioned under `/api/v1` (with clean route aliasing documented in OpenAPI):

| Endpoint | Request Body | Success Response (`200 OK`) | Error Codes |
| :--- | :--- | :--- | :--- |
| `GET /health` | None | `{"status": "ok"}` | `500` |
| `GET /ready` | None | `{"status": "ready", "model_version": "3"}` | `503` if model not loaded |
| `GET /api/v1/model/info` | None | `{"model_name": "...", "model_version": "...", "stage": "Production", "run_id": "...", "schema_version": "v1"}` | `503` |
| `POST /api/v1/predict` | Single `ChurnPredictionRequest` | `ChurnPredictionResponse` | `400`, `413`, `422`, `429`, `503` |
| `POST /api/v1/predict/batch` | `BatchChurnPredictionRequest` (`items: list`, max `500`) | `BatchChurnPredictionResponse` | `400`, `413`, `422`, `429`, `503` |

### 4.2 Request & Response Schemas (Pydantic v2)
- **Request validation:** `model_config = ConfigDict(extra="forbid")` rejects unknown fields; field validators enforce realistic numerical bounds and categorical literals.
- **Response schema (`ChurnPredictionResponse`):**
  - `request_id: str` (UUID correlation ID)
  - `churn_probability: float` (bounded `[0.0, 1.0]`)
  - `churn_prediction: bool` (binary decision against calibrated threshold)
  - `risk_tier: Literal["low", "medium", "high"]`
  - `model_version: str` (exact MLflow Registry version loaded)
  - `latency_ms: float` (end-to-end server inference time)

### 4.3 Startup, Loading & Error Handling
- **Startup Model Loading:** FastAPI `lifespan` handler reads `MODEL_NAME` and `MODEL_ALIAS` (e.g., `production`) or `MODEL_URI`, downloads/loads the pipeline once into `app.state.model_bundle`, and runs an internal warm-up sanity check.
- **Graceful Degradation:** If model loading fails, `/health` remains `200` (process alive for diagnostics) while `/ready` and `/api/v1/predict*` return `503 Service Unavailable`.
- **Safe Error Envelope:** Validation errors (`422`) and runtime failures (`500`/`503`) return structured JSON (`{"request_id": "...", "error": {"code": "...", "message": "..."}}`) without exposing internal paths or stack traces.

---

## 5. Observability & Structured Logging

### 5.1 Correlation Middleware
Every incoming HTTP request passes through correlation middleware that reads `X-Request-ID` (or generates a UUIDv4 if absent), binds it to the logging context, and echoes `X-Request-ID` in response headers.

### 5.2 Structured JSON Log Schema
All application logs emit single-line JSON to `stdout` (ingested by Docker/CloudWatch):
```json
{
  "timestamp": "2026-12-11T15:00:00.123Z",
  "level": "INFO",
  "request_id": "7f3c9e1a-4b2d-4c11-9d2a-8a1b2c3d4e5f",
  "endpoint": "/api/v1/predict",
  "method": "POST",
  "status_code": 200,
  "latency_ms": 12.4,
  "model_version": "3",
  "prediction": {
    "churn_probability": 0.7421,
    "churn_prediction": true
  },
  "error": null
}
```
**Strict Privacy & Secret Rules:**
- **Never log:** AWS credentials, DB URLs with passwords, API keys, `Authorization` headers, or raw customer PII (names, emails, phone numbers, raw `customer_id` when avoidable—use anonymized hashes or omit from prediction logs).

### 5.3 Monitoring Architecture Diagram

```mermaid
flowchart LR
    API["FastAPI Inference Container"] -->|"JSON Logs (stdout)"| CWLogs["CloudWatch Logs"]
    API -->|"Request, Latency, Error & Score Metrics (/metrics)"| Prom["Prometheus"]
    API -->|"Anonymized Feature & Prediction Snapshots"| S3Logs[("S3 Inference Logs")]
    S3Logs --> DriftJob["Scheduled Drift Evaluator (Evidently / Statistical Checks)"]
    S3Ref[("S3 Training Reference Baseline")] --> DriftJob
    DriftJob -->|"Drift Metrics & Reports"| Prom
    DriftJob -->|"Drift Alert Event"| CWAlarm["CloudWatch Alarms / Alerting"]
    Prom --> Grafana["Grafana Dashboards (API + ML Health)"]
    CWLogs --> CWAlarm
```

---

## 6. Reproducibility Guarantees

Target invariant: **Same code + same dataset + same configuration = reproducible model metrics within floating-point tolerances (`<= 1e-4`).**

| Reproducibility Dimension | Mechanism |
| :--- | :--- |
| **Dependencies** | Pinned versions in `pyproject.toml` + lockfile (`uv.lock` or `requirements.lock`) |
| **Randomness** | Explicit `seed` passed to Python `random`, `numpy.random`, Scikit-learn `random_state`, and XGBoost `random_state` |
| **Dataset Identity** | Immutable S3 object versioning / ETag + SHA-256 checksum logged as MLflow param/tag |
| **Configuration** | Versioned YAML config committed to Git and logged verbatim as an MLflow artifact |
| **Code Version** | Current `git rev-parse HEAD` SHA + dirty-working-tree flag logged as MLflow tag |
| **Runtime Environment** | Python version, OS, and key library versions (`sklearn`, `xgboost`, `pandas`) logged per run |
| **Model Identity** | MLflow `run_id` + Registry `model_version` embedded in every prediction response |

---

## 7. Testing Strategy & Quality Gates

### 7.1 Testing Pyramid
```text
             /\
            /  \    Production Smoke Tests (post-deploy /health, /ready, /predict, version)
           /----\
          /      \  Integration Tests (MLflow registry load, Postgres metadata, API + Model)
         /--------\
        /  API &   \ API Tests (FastAPI TestClient: schemas, 422/413/503, batch, /model/info)
       /  ML Tests  \ ML Tests (pipeline determinism, shape, [0,1] bounds, metric gates)
      /--------------\
     /   Unit Tests   \ Unit Tests (validators, feature transformers, metrics, config loaders)
    /------------------\
```

### 7.2 Quality Gate Thresholds
1. **Code Gates:** `ruff check` (0 errors), `ruff format --check`, `mypy src/` (strict typing, 0 errors), `pytest` (`>= 80%` coverage on `src/ml_platform`).
2. **ML Gates:** Schema validation passes, probability outputs strictly in `[0.0, 1.0]`, deterministic repeat-run variance `<= 1e-4`, validation metrics exceed baseline thresholds (`PR-AUC`, `Recall`).
3. **Security Gates:** Trivy container scan passes with zero unresolved `CRITICAL`/`HIGH` OS or library CVEs; secret scanning detects zero leaked credentials; `pip-audit` passes.
4. **Deployment Gates:** Container builds cleanly, `/health` and `/ready` return `200`, and post-deploy smoke test verifies `model_version` matches the expected production target.
