# MLForge — Complete Project Walkthrough

**Project:** **MLForge — Production ML + MLOps + Cloud Platform**  
**Use Case:** Customer Churn / Retention Prediction  

---

## 1. Project Overview

**MLForge** is an end-to-end, production-oriented machine learning and MLOps platform built around **Customer Churn & Retention Prediction**. Rather than stopping at exploratory training in a notebook, MLForge bridges the full lifecycle from deterministic data validation and feature pipelines through MLflow experiment tracking, Model Registry governance, hardened FastAPI serving, multi-container Docker Compose packaging, automated GitHub Actions CI/CD, Terraform AWS deployment, Prometheus/Grafana observability, and PSI drift detection.

Why this is an MLOps engineering project rather than a notebook exercise:
- All logic lives in a typed, tested Python `3.12` package (`src/ml_platform/`) configured cleanly via `configs/training/default.yaml`, `pyproject.toml`, `uv.lock`, and `MLFORGE_*` environment variables.
- Training and serving share the **exact** serialized `sklearn.pipeline.Pipeline` via **MLflow** (`MLForge-Churn-Model`), eliminating training-serving skew.
- Deployment gates verify recall floors, metric validity, MLflow signatures, reproducibility, secret hygiene, and container security before code or models advance.

---

## 2. Business Problem

Subscription businesses face ongoing revenue loss when customers cancel (`Churn = "Yes"`). On the IBM Telco Customer Churn dataset (`7,043` customers, `26.54%` churn rate), predicting churn probability allows retention teams to prioritize proactive outreach before cancellation occurs.

Because churn datasets are imbalanced (`73.46%` `No` vs. `26.54%` `Yes`), raw classification accuracy can look misleadingly acceptable even when a model misses most churners. Missing an at-risk customer (False Negative) sacrifices retention opportunity, while contacting a non-churning customer (False Positive) consumes outreach budget. MLForge therefore optimizes and monitors **PR-AUC** (ranking quality under positive-class imbalance) and **Recall** (churn capture floor `>= 0.50`), reporting `ROC-AUC`, `Precision`, `F1`, `Accuracy`, and the full confusion matrix (`TN`, `FP`, `FN`, `TP`). *(Note: No arbitrary business dollar ROI KPIs are invented because financial retention-cost inputs are external to the public dataset.)*

---

## 3. End-to-End Lifecycle

```text
IBM Telco Dataset (SHA-256 verified)
   -> Data Ingestion & Schema/Quality Validation
   -> Target/ID Stripping & Stratified Split (80% Dev / 20% Holdout Test)
   -> Reusable Scikit-learn Preprocessing Pipeline (ChurnDataCleaner + ColumnTransformer)
   -> 5-Fold Stratified Cross-Validation (4 Candidate Models)
   -> Selection Policy (Recall >= 0.50, Max CV PR-AUC, 0.005 Tie Tolerance)
   -> Untouched Final Test Evaluation (Single Pass)
   -> MLflow Tracking (MLForge-Churn) & Model Registry (MLForge-Churn-Model)
   -> Validation Gates -> @candidate -> @approved (manual @production promotion)
   -> FastAPI Serving (ModelManager -> ChurnPredictionService -> /api/v1/*)
   -> Hardened Security Middleware (Body Limits, Rate Limiter, Optional Auth, Timeouts, Headers)
   -> Docker Multi-Stage Container & Compose Stack (PostgreSQL, MLflow, API, Prometheus, Grafana)
   -> GitHub Actions CI/CD (Quality, Tests, Docker Build, Security Scan, Compose Smoke Test)
   -> AWS Infrastructure via Terraform (ECR, S3, EC2, IAM OIDC, SSM, CloudWatch)
   -> Observability & PSI Drift Monitoring (/metrics, BoundedMonitoringStore, Alerts)
```

---

## 4. Training Pipeline

Implemented under `src/ml_platform/data/`, `features/`, `models/`, `evaluation/`, `training/`, and `utils/`:

1. **Acquisition & Fingerprinting:** `scripts/download_data.py` acquires the IBM Telco Customer Churn CSV (`data/raw/telco_customer_churn.csv`, `7,043` rows, `21` columns), verified deterministically at `SHA-256 = 16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`.
2. **Validation (`validate_dataset`):** Checks row count (`>= 100`), schema presence, binary target validity (`No`/`Yes`), numeric coercibility (detecting `11` blank `TotalCharges` strings where `tenure == 0`), missingness (`<= 30%`), constant columns, and duplicate-feature warnings (`40` non-ID duplicates flagged non-fatally).
3. **Target Leakage Prevention & Splitting:** `customerID` and `Churn` are stripped before `train_test_split` creates an `80%` development split (`5,634` rows) and untouched `20%` holdout test split (`1,409` rows) using `seed = 42` and stratification.
4. **Preprocessing Pipeline (`build_preprocessor`):** `ChurnDataCleaner` + `ColumnTransformer` handles blank `TotalCharges` coercion, median numeric imputation, optional `StandardScaler` (linear model), most-frequent categorical imputation, and `OneHotEncoder(handle_unknown="ignore")`, fitted strictly inside each CV fold and never on holdout test rows.
5. **Class Imbalance:** Handled without SMOTE via `class_weight="balanced"` (Logistic Regression, Random Forest) and `scale_pos_weight = 2.768562` computed from development data only (XGBoost).
6. **Candidate Comparison (`5`-fold `StratifiedKFold`, `seed = 42`):**

| Model | CV PR-AUC | CV Recall | CV ROC-AUC | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | **0.6703 ± 0.0209** | **0.7953 ± 0.0380** | **0.8492 ± 0.0120** | **Selected (`complexity_rank=1`)** |
| Random Forest | 0.6632 ± 0.0199 | 0.7692 ± 0.0262 | 0.8472 ± 0.0094 | Not selected |
| Gradient Boosting | 0.6697 ± 0.0225 | 0.5338 ± 0.0247 | 0.8500 ± 0.0111 | Not selected |
| XGBoost | 0.6665 ± 0.0181 | 0.7793 ± 0.0253 | 0.8475 ± 0.0106 | Not selected |

7. **Selection & Untouched Final Evaluation:** Logistic Regression wins highest CV `PR-AUC` and `Recall`, passes `min_recall_floor = 0.50`, and is evaluated once on the untouched `1,409`-row holdout test set:
   - `PR-AUC = 0.6703`, `Recall = 0.7861`, `ROC-AUC = 0.8477`, `Precision = 0.5113`, `F1 = 0.6196`, `Accuracy = 0.7438` (`TN=754`, `FP=281`, `FN=80`, `TP=294`).
8. **Reproducibility:** Deterministic outputs across repeated runs (`np.allclose` exact predictions, identical `model_comparison.json` and `final_metrics.json`) using global `seed = 42`, `uv.lock`, and environment capture.

---

## 5. MLflow

Implemented in `src/ml_platform/mlops/tracking.py` and `gates.py`:
- **Experiment Tracking (`MLForge-Churn`):** Each training execution creates 1 parent run (`churn-train-seed-42`) + 4 nested child runs (one per candidate), logging hyperparameters, CV/test metrics, dataset `SHA-256`, environment library versions, `config/training_config.yaml`, `reports/model_comparison.md`, and the complete `sklearn.pipeline.Pipeline` artifact.
- **Model Signature:** Inferred strictly over the **19 predictive features** (`customerID` and `Churn` excluded) with a 5-row `input_example`.
- **Model Registry (`MLForge-Churn-Model`):**
  1. Logs and registers the selected pipeline, assigning alias **`@candidate`**.
  2. Executes 4 automated validation gates (`test_recall >= 0.50`, metric sanity, MLflow model load & prediction check, and reproducibility metadata completeness).
  3. Only if all gates pass is **`@approved`** assigned.
  4. **`@production`** is intentionally reserved for manual/explicit deployment governance (`promote_to_production: false` by default).

---

## 6. Model Serving

Implemented under `src/ml_platform/serving/` (`Model Registry -> ModelManager -> ChurnPredictionService -> FastAPI`):
- **Startup Model Loading:** FastAPI `lifespan` calls `ModelManager.load()` once at startup against `models:/MLForge-Churn-Model@approved` (never per request and never accepting client-supplied URIs), verifying all `19` signature inputs and sample probability bounds (`[0, 1]`). Verified locally on `MLForge-Churn-Model` v2: startup load `3,436.0 ms` (`~3.44 s`), single prediction `34.24 ms` end-to-end HTTP, 25-record batch `38.93 ms`, and `0.0` probability delta vs. direct `mlflow.sklearn.load_model`.
- **Endpoints:**
  - Probes & System: `GET /`, `GET /health` (liveness, always `200`), `GET /ready` (readiness, `200` when model ready / `503 MODEL_NOT_READY` otherwise).
  - Predictions & Metadata (`/api/v1/*`): `GET /api/v1/model/info`, `POST /api/v1/predict`, `POST /api/v1/predict/batch` (bounded by `max_batch_size=100`).
  - Observability & Monitoring: `GET /metrics`, `GET /api/v1/monitoring/summary`, `GET /api/v1/monitoring/drift`.
- **Error Handling:** All domain and unexpected exceptions return sanitized `ErrorResponse(error_code, message, request_id)` payloads without Python tracebacks or internal filesystem paths.

---

## 7. Docker

Implemented in `Dockerfile`, `docker/mlflow.Dockerfile`, `.dockerignore`, and `docker-compose.yml`:
- **Multi-Stage API Image (`Dockerfile`):** `python:3.12-slim` builder compiles/syncs locked non-dev dependencies with `uv --frozen --no-dev --no-editable`; runtime stage installs only `libgomp1` (for XGBoost), runs as non-root `appuser` (`uid 1001`), sets `STOPSIGNAL SIGTERM`, exposes port `8000`, and defines `/health` `HEALTHCHECK`.
- **Docker Compose Stack:** `postgres` (`postgres:16-alpine` backend store, internal `mlforge-net` only), `mlflow` (`--serve-artifacts` persisted to `mlflow-artifacts`), one-shot `mlflow-init` (`scripts/init_mlflow_registry.py` idempotent registry bootstrap), `api` (`monitoring-data` SQLite volume), and optional `monitoring` profile (`prometheus :9090`, `grafana :3000`).
- **Verification Scope:** `docker compose config -q` and `docker compose --profile monitoring config -q` are **Verified Locally**; live `docker compose up` remains **Configured / Not Live-Verified** because the Docker Desktop daemon is unavailable on this workstation.

---

## 8. CI/CD

Implemented in `.github/workflows/ci.yml`, `.github/workflows/deploy.yml`, `.github/dependabot.yml`, and `scripts/ci_*.py`:
- **CI Workflow (`ci.yml` on `pull_request` and `push` to `main`):**
  1. `quality`: Secret & `.dockerignore` hygiene (`scripts/ci_check_secrets.py`), `ruff check .`, `ruff format --check .`, `mypy src`, `docker compose config -q`, and `docker compose --profile monitoring config -q`.
  2. `tests`: Full `pytest` suite with coverage + dataset `SHA-256` verification + `scripts/ci_ml_quality_gate.py`.
  3. `docker`: Multi-stage Docker build tagged with immutable commit SHA (`mlforge-api:${{ github.sha }}`), non-root `whoami == appuser` check, and `/health` smoke test.
  4. `security`: `pip-audit` on frozen runtime dependencies, **Trivy** container vulnerability gate (fails on fixable `CRITICAL`/`HIGH`, reports `MEDIUM`/`LOW`), and **Trivy** `config` scan across `Dockerfile`, `docker-compose.yml`, and `infra/terraform/`.
  5. `integration`: `docker compose build && docker compose up -d`, `scripts/ci_smoke_test.py`, failure log collection, and `docker compose down -v`.
- **CD Workflow (`deploy.yml`):** Runs only after `CI` succeeds on `main` (or manually via `workflow_dispatch` with `rollback_sha`), using keyless **GitHub Actions OIDC** to push `mlforge-api:<SHA>` to ECR and trigger `scripts/deploy_ec2.sh` over AWS SSM. *(Python quality/gate/secret scripts are **Verified Locally**; GitHub-hosted runs are **Configured / Not Live-Verified** pending push.)*

---

## 9. AWS

Defined in modular Terraform (`infra/terraform/`) and `scripts/deploy_ec2.sh`, `scripts/aws_init_cloud.py`:
- **Services:** Amazon ECR (immutable tags, `scan_on_push`, 10-image lifecycle cap), Amazon S3 (private, encrypted, versioned datasets & MLflow artifacts), Amazon EC2 (single configurable `t3.small` Amazon Linux 2023 instance running Docker, IMDSv2 enforced, inbound only `8000/tcp`), IAM (least-privilege EC2 profile + branch-restricted GitHub OIDC role), AWS SSM (keyless deployment without public SSH `22/tcp`), and Amazon CloudWatch (`/aws/ec2/<project>-<env>-api`, `-mlflow`, `cloud-init-output.log`).
- **Verification Boundary:** All IaC files and deployment workflows are verified locally via Python unit assertions (`tests/unit/test_aws_infra_and_deploy.py`) and YAML checks; live `terraform apply`, OIDC federation, ECR push, SSM deploy, and CloudWatch ingestion are **Configured / Not Live-Verified** (neither `terraform`, `aws` CLI, nor an AWS account is present locally).

---

## 10. Monitoring

Implemented in `src/ml_platform/observability/`, `src/ml_platform/monitoring/`, and `monitoring/`:
- **Prometheus & Grafana:** `GET /metrics` exposes low-cardinality HTTP (`mlforge_http_requests_total`, latency histogram, in-progress gauge), ML prediction (`mlforge_predictions_total`, inference latency histogram, `mlforge_batch_predictions_total`, `mlforge_prediction_errors_total`), and drift/health gauges (`mlforge_drift_status_code`, `mlforge_drifted_features_count`, `mlforge_prediction_drift_psi`, `mlforge_monitoring_positive_rate`, `mlforge_monitoring_store_degraded`). Grafana provisioning loads an 11-panel observability dashboard automatically.
- **Drift Detection (PSI):** Numerical (`quantile`-bucketed PSI) and categorical/prediction PSI compared against deterministic [reference_baseline.json](file:///d:/MLForge%20—%20Production%20ML%20&%20MLOps%20Platform/artifacts/monitoring/reference_baseline.json), configurable in `MonitoringConfig` (`< 0.10` none, `0.10–0.20` moderate, `> 0.20` significant), guarded against small samples (`< 30` returns `insufficient_data`).
- **Bounded Storage & Alerting:** `BoundedMonitoringStore` retains anonymized features and scores up to `max_records = 5000` in SQLite WAL. Six Prometheus alert rules live in `monitoring/prometheus/alerts.yml`.

---

## 11. Security

- **API & Request Guards (`SecurityHardeningMiddleware`):** Request byte ceiling (`MLFORGE_MAX_REQUEST_BYTES=1048576` -> `413`), sliding-window per-peer rate limiting (`120/60s` -> `429` + `Retry-After`, spoofable forwarding headers ignored), optional constant-time API key auth (`MLFORGE_API_AUTH_ENABLED`, `MLFORGE_API_KEY` fail-fast if missing -> `401`), response headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`), `extra="forbid"` feature validation, `TotalCharges` length cap (`<= 64`), bounded `?window_size`, and `..`/null-byte path validation.
- **Secrets, Logs, Containers & Cloud:** Zero hardcoded keys; `JsonFormatter` redacts Bearer tokens/`AKIA...` keys and omits forbidden fields; `appuser` non-root execution, `no-new-privileges:true`, `cap_drop: ALL`, `read_only: true`, resource limits, Trivy scanning, and branch-restricted AWS OIDC.

---

## 12. Reliability

- **Model & MLflow Isolation:** Bounded `ThreadPoolExecutor` load timeout (`30.0s`); startup or MLflow failures keep `/health` at `200`, report `503 MODEL_NOT_READY` on `/ready` and `/predict`, and never substitute unapproved models.
- **Monitoring Degradation:** SQLite errors log warnings without PII, increment `mlforge_monitoring_write_errors_total`, set `mlforge_monitoring_store_degraded = 1`, report `status = "degraded"` on monitoring routes, and **never block prediction responses**.
- **Timeouts, Recovery & Shutdown:** Bounded request timeout (`504 REQUEST_TIMEOUT`), Prometheus-independent `/metrics`, transient prediction error isolation, and `lifespan` WAL checkpointing + handler flushing on `SIGTERM`.

---

## 13. Limitations

1. **In-Process Rate Limiter:** `InMemorySlidingWindowRateLimiter` protects a single Uvicorn instance; multi-replica scaling requires external shared quota state.
2. **SQLite Monitoring Store:** `BoundedMonitoringStore` targets single-EC2 telemetry; multi-replica serving would require migrating monitoring persistence to PostgreSQL.
3. **EC2-Local MLflow SQLite + Single Instance:** EC2 deployment stores S3 artifacts durably while running MLflow metadata SQLite locally on EBS without an ALB/TLS terminator (`http://<EC2_IP>:8000`).
4. **Python Thread Timeout Semantics:** `ThreadPoolExecutor` load timeouts stop blocking callers cleanly, though Python cannot kill blocking C-level network sockets mid-syscall (`MLFLOW_HTTP_REQUEST_TIMEOUT` helps bound HTTP calls).
5. **Local Environment Verification Gaps:** Docker runtime, Prometheus/Grafana container scraping, `trivy`, `terraform`, GitHub Actions runners, and live AWS EC2/CloudWatch execution remain **Configured / Not Live-Verified** locally because Docker Desktop, `trivy`, `terraform`, and `aws` credentials are not active on this workstation.

---

## 14. What I Would Improve Next

1. Execute end-to-end Docker Compose + live GitHub Actions + sandbox `terraform apply` verification and archive live Grafana/CloudWatch telemetry captures.
2. Add TLS termination behind a reverse proxy or Load Balancer in front of EC2 when promoting beyond single-node HTTP evaluation.
3. Inject `MLFORGE_API_KEY` automatically from AWS SSM Parameter Store (`SecureString`) or Secrets Manager inside `scripts/deploy_ec2.sh`.
4. Migrate MLflow backend tracking and monitoring storage to managed PostgreSQL (e.g., RDS) and distributed rate limiting only if traffic justifies multi-instance horizontal scaling.
