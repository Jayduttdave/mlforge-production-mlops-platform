# MLOps Strategy

This document defines how **MLForge** manages experiments, model versions, promotion gates, CI/CD automation, and production monitoring.

---

## 1. Experiment Tracking vs. Model Registry

MLflow is used across two distinct responsibilities that must never be conflated:

| Dimension | MLflow Experiment Tracking | MLflow Model Registry |
| :--- | :--- | :--- |
| **Purpose** | Iterative exploration, comparison, and auditability of every training run | Governance of deployable model versions and production lifecycle state |
| **Scope** | All runs (baselines, failed ideas, hyperparameter sweeps, production candidates) | Only **Validated** models that pass automated schema and metric gates |
| **Stored Metadata** | Hyperparameters, train/val/test metrics, confusion matrices, config YAML, dataset SHA-256, Git SHA | Model version (`v1`, `v2`, ...), source `run_id`, lifecycle stage/alias (`@candidate`, `@approved`, `@production`), model signature, approval tags |
| **Backend / Storage** | PostgreSQL (`backend-store-uri`) + S3 (`default-artifact-root`) | PostgreSQL (`registry`) + immutable S3 model artifact URIs |
| **Mutability** | Run history is immutable once closed | Aliases (`@production`) and lifecycle tags evolve under controlled promotion |

---

## 2. Model Versioning & Promotion Strategy

### 2.1 Model Lifecycle State Machine

```mermaid
stateDiagram-v2
    [*] --> Candidate: Deterministic Training Run
    Candidate --> Validated: Automated ML & Schema Gates Pass
    Candidate --> [*]: Rejected (Logged in Tracking Only)
    Validated --> Registered: Registered in MLflow Model Registry
    Registered --> Approved: Challenger Check & Explicit Promotion Approval
    Approved --> Production: Alias "@production" Assigned & Smoke-Tested
    Production --> Retired: Replaced by Newer Approved Version
    Production --> Production: Rollback Reverts "@production" to Previous Stable Version
```

### 2.2 Promotion Gates & Ownership

| Transition | Who / What Decides | Required Gates |
| :--- | :--- | :--- |
| `Candidate -> Validated` | Automated evaluation gate in training/evaluation pipeline | Schema contract pass, probability bounds `[0, 1]`, determinism check, validation `PR-AUC` & `Recall` >= minimum thresholds and >= Logistic Regression baseline |
| `Validated -> Registered` | Automated registration step (CLI / CI job) | Valid MLflow signature (`input_schema` + `output_schema`), complete provenance tags (`git_sha`, `dataset_sha256`, `config_hash`) |
| `Registered -> Approved` | ML Engineer / CI Promotion Workflow (human-in-the-loop or tag-gated) | Head-to-head comparison against current `@production` model on recent holdout data; inference latency within budget (`p95 < 50 ms`) |
| `Approved -> Production` | CD Deployment Pipeline | Container builds cleanly, loads `@production` artifact on startup, and passes post-deploy smoke tests (`/ready`, `/predict`, version match) |
| `Production -> Retired` | Automated upon next promotion | Previous version remains stored in S3/Registry (never deleted) to enable instant rollback |

### 2.3 How the API Identifies the Production Model
- **Zero Manual File Copying:** The FastAPI container never reads ad-hoc `.pkl` files dropped onto EC2 via SCP.
- **Registry Alias Resolution:** Configuration specifies `MLFLOW_MODEL_NAME=churn-predictor` and `MLFLOW_MODEL_ALIAS=production` (or an explicit pinned `MODEL_VERSION` injected by CD).
- At startup, the loader resolves the immutable S3 artifact URI for that version, downloads and caches it locally in the container, and exposes the resolved `model_version` on `/ready`, `/model/info`, and every `/predict` response.

### 2.4 Rollback Mechanism
If elevated error rates, latency regressions, or broken predictions occur after promotion:
1. **Model-Only Rollback (No Code Change):** Reassign the MLflow `@production` alias back to the previous known-good version (e.g., `v3 -> v2`) and restart the API container to reload `v2` from S3.
2. **Code + Model Rollback:** Re-deploy the previous immutable Docker image tag (`<prev_git_sha>`) from Amazon ECR, pinned to the prior stable `MODEL_VERSION`.
3. **Target Recovery Time:** `< 5 minutes`.

---

## 3. CI/CD Pipeline Architecture (GitHub Actions)

### 3.1 Pipeline Flow

```mermaid
flowchart LR
    Push["git push / PR"] --> Lint["Lint & Format (Ruff)"]
    Lint --> TypeCheck["Type Check (Mypy)"]
    TypeCheck --> UnitTests["Unit Tests (Pytest)"]
    UnitTests --> MLTests["ML Pipeline & Gate Tests"]
    MLTests --> APITests["FastAPI Contract Tests"]
    APITests --> Build["Docker Build (Multi-stage)"]
    Build --> Scan["Security Scan (Trivy + pip-audit)"]
    Scan --> Gate{"Branch == main & All Gates Pass?"}
    Gate -- No --> Report["Report Status on PR"]
    Gate -- Yes --> Auth["AWS OIDC Auth"]
    Auth --> PushECR["Push Tagged Image to ECR"]
    PushECR --> Deploy["Deploy Container to EC2"]
    Deploy --> Smoke["Production Smoke Tests"]
    Smoke -- Fail --> AutoRollback["Alert & Rollback to Prior ECR Tag"]
    Smoke -- Pass --> Done["Deployment Complete"]
```

### 3.2 CI vs. CD Separation
- **Continuous Integration (Every PR & Push):**
  - Runs Ruff (`check` + `format`), Mypy, Unit tests, ML tests (using lightweight deterministic synthetic/sample fixtures), API tests, and Docker build + Trivy scan (without pushing to ECR on PRs).
  - Enforces `>= 80%` test coverage and blocks merge on any failure.
- **Continuous Deployment (`main` branch or release tag):**
  - Authenticates to AWS via **GitHub OIDC** (short-lived credentials; zero static AWS keys).
  - Tags the Docker image with both the immutable `git_sha` and `latest` (for traceability, deployments always reference the exact `git_sha`).
  - Pushes to Amazon ECR, triggers container update on EC2 (via AWS SSM Run Command or hardened SSH deploy script), and executes **Production Smoke Tests**:
    1. `GET /health` returns `200`.
    2. `GET /ready` returns `200` with non-empty `model_version`.
    3. `POST /api/v1/predict` with a valid canonical payload returns `200` with `0.0 <= churn_probability <= 1.0` and expected `model_version`.

---

## 4. Monitoring & Quality Gates Summary

### 4.1 Dual-Layer Monitoring Strategy
1. **System & API Observability (Always-On):**
   - **Metrics:** Request count (`http_requests_total`), latency histograms (`p50`, `p95`, `p99`), error rate (`4xx`/`5xx`), container CPU/memory, `/health` and `/ready` uptime.
   - **Tools:** CloudWatch Logs/Metrics for AWS-native operational visibility; Prometheus `/metrics` endpoint + Grafana dashboards (Phase 7) for granular time-series inspection.
2. **ML & Data Monitoring (Phase 7):**
   - **Metrics:** Predicted `churn_probability` distribution, positive prediction rate, input feature drift (`PSI`, `KS`), unseen categorical ratios, `422` schema violation rate, and inference failures.
   - **Tools:** Scheduled drift evaluation script (Evidently / statistical checks) comparing logged inference snapshots in S3 against the training reference distribution.

### 4.2 Quality Gates Matrix

| Gate Category | Tooling | Pass Criterion |
| :--- | :--- | :--- |
| **Code Quality** | Ruff, Mypy | Zero lint/format errors; strict typing passes on `src/` |
| **Automated Tests** | Pytest | 100% pass across `unit`, `ml`, `api`, `integration`; `>= 80%` coverage |
| **ML Quality** | Custom Evaluator | Beats baseline, meets PR-AUC/Recall floor, deterministic within `1e-4` |
| **Security** | Trivy, pip-audit, Secret Scanner | Zero unresolved `CRITICAL`/`HIGH` CVEs; zero committed secrets |
| **Deployment** | Smoke Test Script | `/health`, `/ready`, and `/api/v1/predict` succeed post-deploy |
