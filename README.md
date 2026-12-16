# MLForge — Production ML & MLOps Platform

**End-to-end Customer Churn Prediction platform engineered with deterministic training, MLflow Model Registry governance, hardened FastAPI serving, multi-stage Docker Compose, Prometheus/Grafana PSI drift monitoring, GitHub Actions CI/CD, and Terraform AWS infrastructure.**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-2.22.5-0194E2?logo=mlflow&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-89%20Passed%20%7C%2092%25%20Cov-2EA44F)
![Typing](https://img.shields.io/badge/Mypy-Strict%200%20Errors-blue)

> *"I don't just train ML models. I can build, deploy, monitor, and operate ML systems in production."*

---

## 1. Project Overview

**MLForge** takes a customer churn prediction problem on the **IBM Telco Customer Churn** dataset (`7,043` rows) beyond notebooks into a reproducible, observable, and resilient MLOps platform:

- **Offline Path:** Data ingestion, SHA-256 fingerprinting, schema/quality validation, leak-free `sklearn.pipeline.Pipeline` training (`5`-fold Stratified CV across `4` model families), untouched holdout evaluation, MLflow tracking (`MLForge-Churn`), and 4 validation gates promoting **`@candidate` -> `@approved`**.
- **Online Path:** Decoupled **FastAPI** serving loading `models:/MLForge-Churn-Model@approved` once at startup via `ModelManager`, protected by ASGI security middleware, structured CloudWatch-ready JSON logging, Prometheus `/metrics`, Grafana dashboards, alerting rules, and bounded SQLite PSI drift detection.
- **Infrastructure & Automation:** Multi-stage non-root Docker Compose stack, 5-job GitHub Actions CI (`pip-audit` + Trivy), and modular Terraform AWS deployment via keyless GitHub OIDC (`ECR`, `S3`, `EC2`, `IAM`, `SSM`, `CloudWatch`).

---

## 2. Architecture Diagram

```mermaid
flowchart LR
    Data["Telco CSV (SHA-256 Verified)"] --> Train["Offline Training & 5-Fold CV"]
    Train --> MLflow["MLflow Tracking & Registry (@candidate -> @approved)"]
    Code["GitHub Repository"] --> CI["GitHub Actions CI (Lint, Mypy, Pytest, Trivy, Compose)"]
    CI -->|"main green + OIDC"| ECR["Amazon ECR (Immutable SHA)"]
    ECR -->|"SSM Deploy + Rollback"| EC2["EC2 / Docker Compose (:8000)"]
    MLflow -->|"Startup Load @approved"| EC2
    EC2 --> S3["Amazon S3 (Artifacts/Data)"]
    EC2 --> Logs["CloudWatch / stdout JSON"]
    EC2 --> Mon["Prometheus (:9090 + Alerts) & Grafana (:3000)"]
    EC2 --> Drift["Bounded SQLite Store -> PSI Drift"]
```

---

## 3. Key Capabilities

- **Zero Training-Serving Skew:** Cleaning (`ChurnDataCleaner`), imputation, scaling, and encoding live inside one serialized `sklearn.pipeline.Pipeline`.
- **Registry-Driven Deployment:** FastAPI consumes mutable registry aliases (`@approved` / `@production`), never hardcoded version numbers or client URIs.
- **Defense-in-Depth API Hardening:** `1 MiB` request byte limit (`413`), sliding-window per-peer rate limiting (`429`), optional constant-time API key auth (`401`), security headers, `30s` timeouts (`504`), sanitized errors (`request_id`), and zero secret/PII logging.
- **Graceful Degradation:** Failed SQLite monitoring writes degrade telemetry (`status="degraded"`, `mlforge_monitoring_store_degraded=1`) while prediction endpoints keep returning `200`.

---

## 4. Verified ML Results

All results generated deterministically with `seed = 42` on `data/raw/telco_customer_churn.csv` (`SHA-256: 16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`; `5,634` development rows / `1,409` untouched holdout test rows; `26.54%` positive churn class):

| Model | CV PR-AUC (mean ± std) | CV Recall (mean ± std) | CV ROC-AUC (mean ± std) | Selection Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | **0.6703 ± 0.0209** | **0.7953 ± 0.0380** | **0.8492 ± 0.0120** | **Selected (`complexity_rank=1`)** |
| Random Forest | 0.6632 ± 0.0199 | 0.7692 ± 0.0262 | 0.8472 ± 0.0094 | Not selected |
| Gradient Boosting | 0.6697 ± 0.0225 | 0.5338 ± 0.0247 | 0.8500 ± 0.0111 | Not selected |
| XGBoost | 0.6665 ± 0.0181 | 0.7793 ± 0.0253 | 0.8475 ± 0.0106 | Not selected |

**Selected Model Holdout Test Metrics (`LogisticRegression`, threshold `0.50`, `1,409` rows):**
- **PR-AUC:** `0.6703` | **Recall:** `0.7861` | **ROC-AUC:** `0.8477` | **Precision:** `0.5113` | **F1:** `0.6196` | **Accuracy:** `0.7438`
- **Confusion Matrix:** `TN = 754`, `FP = 281`, `FN = 80`, `TP = 294`
- **Local Serving Sanity Check (`MLForge-Churn-Model@approved` v2):** Startup model load `3,436.0 ms`; single HTTP `POST /api/v1/predict` latency `34.24 ms`; 25-record batch `38.93 ms`; `0.0` probability delta vs. direct `mlflow.sklearn.load_model`.

---

## 5. Technology Stack

- **ML & Data:** Python `3.12`, Pandas, NumPy, Scikit-learn, XGBoost, Pydantic v2, `uv` (`uv.lock`)
- **MLOps & Serving:** MLflow (`2.22.5`), FastAPI, Uvicorn, PostgreSQL (`16-alpine`), SQLite WAL
- **Observability:** `prometheus-client` (`0.26.0`), Prometheus (`v2.55.1`), Grafana (`11.3.0`), structured JSON logging
- **Automation & Cloud:** Docker / Docker Compose, GitHub Actions, `pip-audit`, Trivy, Terraform, AWS (`ECR`, `S3`, `EC2`, `IAM` OIDC, `SSM`, `CloudWatch`)

---

## 6. Architecture Summary (Offline vs. Online)

- **Offline:** `python -m ml_platform.training.train` -> `validate_dataset` -> `80/20` stratified split -> `5`-fold CV -> single holdout evaluation -> MLflow experiment `MLForge-Churn` -> validation gates (`gate_1_recall`, `gate_2_metric_sanity`, `gate_3_artifact_validity`, `gate_4_reproducibility_metadata`) -> register `MLForge-Churn-Model` -> assign `@candidate` & `@approved`.
- **Online:** FastAPI `lifespan` loads `models:/MLForge-Churn-Model@approved` -> `RequestCorrelationMiddleware` -> `SecurityHardeningMiddleware` -> `ChurnPredictionService` -> `ModelManager` + non-blocking `BoundedMonitoringStore` -> sanitized JSON response & Prometheus telemetry.

---

## 7. Repository Structure

```text
MLForge/
├── .github/
│   ├── dependabot.yml                  # Weekly dependency, Docker & GitHub Actions updates
│   └── workflows/
│       ├── ci.yml                      # 5-job CI (Quality, Tests, Docker, Security, Integration)
│       └── deploy.yml                  # Keyless OIDC ECR push, SSM EC2 deploy & rollback
├── configs/training/default.yaml       # Versioned ML, MLflow, serving, monitoring & alert config
├── docker/mlflow.Dockerfile            # MLflow tracking/registry server with PostgreSQL driver
├── docs/                               # Walkthrough, deep dive, runbook, security, troubleshooting & interview docs
├── infra/terraform/                    # Modular AWS IaC (ECR, S3, IAM/OIDC, EC2, CloudWatch, SG)
├── monitoring/
│   ├── prometheus/                     # scrape config (prometheus.yml) + 6 alert rules (alerts.yml)
│   └── grafana/                        # Provisioned Prometheus datasource & 11-panel observability dashboard
├── scripts/                            # Data acquisition, registry init, EC2 deploy/rollback & CI gate scripts
├── src/ml_platform/
│   ├── config/                         # Typed Pydantic settings & env overrides
│   ├── data/                           # Ingestion, declarative 19-feature schema & validation
│   ├── features/                       # ChurnDataCleaner & ColumnTransformer preprocessing
│   ├── models/                         # LogisticRegression, RF, GB & XGBoost pipelines
│   ├── evaluation/                     # Binary churn metrics & confusion matrix
│   ├── mlops/                          # MLflow tracking, alias promotion & validation gates
│   ├── monitoring/                     # Reference baseline builder, PSI drift & bounded SQLite store
│   ├── observability/                  # Structured JSON logging, X-Request-ID & Prometheus collectors
│   ├── serving/                        # FastAPI app, schemas, ModelManager, service & security middleware
│   ├── training/                       # Deterministic CLI training pipeline
│   └── utils/                          # Seeds, SHA-256 fingerprints, Git & environment capture
├── tests/                              # Unit, ML, API & integration suites (89 tests, 92% coverage)
├── Dockerfile                          # Multi-stage non-root runtime image (appuser, SIGTERM)
├── docker-compose.yml                  # Hardened local stack + optional monitoring profile
├── pyproject.toml & uv.lock            # Pinned Python 3.12 dependency specification
├── .env.example & .dockerignore        # Environment template & image hygiene
└── PHASE_0..9_COMPLETION_REPORT.md     # Auditable phase-by-phase engineering reports
```

---

## 8. Local Setup & API Example

```bash
# 1. Install environment from lockfile
uv venv --python 3.12 .venv
uv sync --frozen --extra dev

# 2. Download & verify IBM Telco Churn dataset
.venv/Scripts/python.exe scripts/download_data.py \
  --expected-sha256 16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91

# 3. Train, track in MLflow, run 4 validation gates, and assign @approved
.venv/Scripts/python.exe -m ml_platform.training.train --config configs/training/default.yaml

# 4. Generate PSI drift baseline and start FastAPI locally
.venv/Scripts/python.exe -m ml_platform.monitoring.baseline --config configs/training/default.yaml
.venv/Scripts/uvicorn.exe ml_platform.serving.app:app --host 127.0.0.1 --port 8000
```

**Single Prediction Request (`POST /api/v1/predict`, strictly 19 predictive features):**
```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -H "X-Request-ID: req-demo-001" \
  -d '{"tenure":12,"MonthlyCharges":70.35,"TotalCharges":844.20,"gender":"Female","SeniorCitizen":0,"Partner":"No","Dependents":"No","PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check"}'
```

---

## 9. MLflow, MLOps & AWS Overview

- **MLflow & Governance (`MLForge-Churn` / `MLForge-Churn-Model`):** Parent + 4 nested candidate runs, dataset SHA-256 lineage, 19-feature signature, validation gates (`recall >= 0.50`, finite metrics, load/predict check, metadata completeness), and `@candidate` -> `@approved` -> `@production` aliases.
- **CI/CD (`.github/workflows/ci.yml` + `deploy.yml`):** Automated `Quality` (secrets, Ruff, Mypy, Compose config) -> `Tests` (`pytest`, SHA-256, ML quality gate), `Docker` (immutable SHA image, non-root `appuser`, `/health`), `Security` (`pip-audit`, Trivy image & config scans) -> `Integration` (Compose smoke test) -> `AWS Deploy` on `main`.
- **AWS Cloud (`infra/terraform/`):** Keyless GitHub OIDC role, private immutable ECR (`scan_on_push`), private AES256-encrypted versioned S3 (`datasets/` & `mlflow-artifacts/`), single Amazon Linux 2023 EC2 (`t3.small`, IMDSv2, inbound port `8000` only), AWS SSM keyless deployment + automatic rollback, and CloudWatch `awslogs`.

---

## 10. Monitoring, Security & Reliability

- **Monitoring:** `/metrics` Prometheus scrape endpoint, provisioned 11-panel Grafana dashboard (`docker compose --profile monitoring up -d`), `alerts.yml` (6 rules covering 5xx error rate, p95 latency, significant PSI drift, target down, prediction failures, and degraded SQLite), and rolling PSI feature/prediction drift (`/api/v1/monitoring/drift`).
- **Security:** Request body cap (`413`), per-peer sliding-window rate limiting (`429`, spoofable forwarding headers ignored), optional constant-time API key auth (`401`, fails closed at startup if key missing), response security headers, secret redaction in JSON stdout logs, and hardened Compose containers (`no-new-privileges:true`, `cap_drop: ALL`, `read_only: true`).
- **Reliability:** Bounded `ModelManager` load timeouts (`30s`) and request timeouts (`504`), `/health` vs. `503` `/ready` separation without unapproved fallback models, Prometheus-independent `/metrics`, SQLite degradation isolation (`200` predictions continue serving), and clean `SIGTERM` shutdown.

---

## 11. Verification Summary & Honest Limitations

### Verified Locally
- **Pytest + Coverage:** `89 passed in 165.07s`, `92%` line coverage across `2,280` statements *(run with loopback sockets permitted for AnyIO `TestClient` on Windows)*.
- **Lint & Format:** `ruff check .` (`0` errors) and `ruff format --check .` (`91` files formatted).
- **Type Checking:** `mypy src` (`0` errors across `35` source files in strict mode).
- **Hygiene & Compose Config:** `scripts/ci_check_secrets.py` (`0` violations), `docker compose config -q`, and `docker compose --profile monitoring config -q` (`exit 0`).
- **End-to-End Local ML & Serving:** Real Telco dataset training, MLflow v2 `@approved` registration, FastAPI prediction parity (`0.0` delta), and deterministic baseline generation (`artifacts/monitoring/reference_baseline.json`).

### Configured / Implemented but Not Live-Verified
- Live `docker compose up` / `--profile monitoring up` runtime, Grafana UI rendering, and Prometheus alert firing (Docker Desktop daemon not running locally).
- Live `trivy` scans and `pip-audit` CI job execution (`trivy`, `terraform`, and `aws` CLI binaries not installed locally; GitHub Actions execution pending push).
- Live AWS provisioning (`terraform apply`), GitHub OIDC exchange, ECR push, EC2 SSM deployment/rollback, and CloudWatch log delivery.

### Known Scope Boundaries & Next Improvements
- Single-node architecture intentionally omits Kubernetes, Redis, OAuth/JWT, ALB/TLS termination, and RDS: scaling horizontally beyond one EC2 instance would require migrating rate-limit state, MLflow metadata, and monitoring storage to managed shared services.

---

## 12. Documentation Index

| Document | Audience & Scope |
| :--- | :--- |
| [Project Walkthrough](docs/PROJECT_WALKTHROUGH.md) | Complete end-to-end narrative covering ML, MLOps, serving, cloud, monitoring, security & reliability |
| [Architecture Deep Dive](docs/ARCHITECTURE_DEEP_DIVE.md) | Offline vs. online boundaries, 8 Mermaid diagrams, failure flows & trade-off analysis |
| [Deployment Runbook](docs/DEPLOYMENT_RUNBOOK.md) | Step-by-step local, Docker Compose, GitHub Actions, AWS Terraform & rollback instructions |
| [Troubleshooting Guide](docs/TROUBLESHOOTING.md) | Symptom-to-resolution matrix covering `401`, `413`, `422`, `429`, `500`, `503`, `504` & infrastructure faults |
| [Reliability & Security](docs/RELIABILITY_SECURITY.md) | Threat model, middleware controls, degradation design, alerts, container hardening & secret handling |
| [Interview Preparation Guide](docs/INTERVIEW_GUIDE.md) | 30s/1m/2m pitches + 50+ curated Architecture, ML, MLOps, Production, AWS & candid edge-case Q&As |
| [Portfolio Descriptions](docs/PORTFOLIO_DESCRIPTION.md) | Ready-to-use Resume bullets, LinkedIn summary, GitHub overview & recruiter blurb |
| [Demo & Screenshot Guide](docs/DEMO_GUIDE.md) | Ordered demo flow and local walkthrough script |
| [Control Center UI (`/dashboard`)](docs/CONTROL_CENTER.md) | Web UI architecture, routes, components & local/Docker startup |
| Module Guides | [MLflow](docs/MLFLOW.md) · [Serving](docs/SERVING.md) · [Docker](docs/DOCKER.md) · [CI/CD](docs/CI_CD.md) · [AWS Deployment](docs/AWS_DEPLOYMENT.md) · [Monitoring](docs/MONITORING.md) |
| Phase Reports | [Phase 0](PHASE_0_COMPLETION_REPORT.md) · [Phase 1](PHASE_1_COMPLETION_REPORT.md) · [Phase 2](PHASE_2_COMPLETION_REPORT.md) · [Phase 3](PHASE_3_COMPLETION_REPORT.md) · [Phase 4](PHASE_4_COMPLETION_REPORT.md) · [Phase 5](PHASE_5_COMPLETION_REPORT.md) · [Phase 6](PHASE_6_COMPLETION_REPORT.md) · [Phase 7](PHASE_7_COMPLETION_REPORT.md) · [Phase 8](PHASE_8_COMPLETION_REPORT.md) · [Phase 9](PHASE_9_COMPLETION_REPORT.md) |
