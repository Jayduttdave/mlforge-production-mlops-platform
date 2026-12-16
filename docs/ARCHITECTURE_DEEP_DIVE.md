# MLForge — Architecture Deep Dive & System Diagrams

This document details internal component boundaries, offline-vs-online separation, failure isolation flows, architectural trade-offs, and Mermaid diagrams matching the actual MLForge implementation across Phases 0–8.

---

## 1. System Architecture & Component Responsibilities

- **Data Layer (`src/ml_platform/data/`):** Format-validated ingestion (`ingestion.py`), declarative 19-feature schema & strict target/ID separation (`schema.py`), and deterministic quality checks (`validation.py`).
- **Feature & Training Pipeline (`src/ml_platform/features/`, `models/`, `evaluation/`, `training/`):** Leak-free `ChurnDataCleaner` + `ColumnTransformer` wrapped inside each candidate `Pipeline`, 5-fold `StratifiedKFold` CV (`LogisticRegression`, `RandomForest`, `GradientBoosting`, `XGBoost`), PR-AUC/Recall selection policy (`select_best_candidate`), single holdout evaluation, and deterministic reporting (`train.py`).
- **Experiment Tracking & Registry (`src/ml_platform/mlops/`):** Parent/nested MLflow runs (`MLForge-Churn`), dataset `SHA-256` + environment lineage, signature inference (`19` features), 4 validation gates (`gates.py`), and alias management (`@candidate` -> `@approved`, reserving `@production` for controlled deployment).
- **Serving & Security Layer (`src/ml_platform/serving/`):** `ModelManager` loads `models:/MLForge-Churn-Model@approved` once at startup with bounded timeout; `ChurnPredictionService` decouples scoring and telemetry from FastAPI routes; `SecurityHardeningMiddleware` enforces request body byte caps, bounded sliding-window peer rate limiting, optional constant-time API key auth, response security headers, and bounded request timeouts.
- **Observability, Drift & Alerting (`src/ml_platform/observability/`, `monitoring/`):** `RequestCorrelationMiddleware` assigns/echoes `X-Request-ID`, records low-cardinality Prometheus metrics (`/metrics`), and logs redacted single-line JSON to `stdout`; `BoundedMonitoringStore` maintains an anonymized SQLite WAL ring buffer (`max_records=5000`); PSI drift checks compare live windows against [reference_baseline.json](file:///d:/MLForge%20—%20Production%20ML%20&%20MLOps%20Platform/artifacts/monitoring/reference_baseline.json); `alerts.yml` defines 6 Prometheus alert conditions.
- **Packaging, CI/CD & AWS (`Dockerfile`, `docker-compose.yml`, `.github/workflows/`, `infra/terraform/`):** Multi-stage non-root image, hardened Compose stack (`postgres`, `mlflow`, `mlflow-init`, `api`, `monitoring` profile), 5-job GitHub CI (`ci.yml`), keyless OIDC CD (`deploy.yml` -> ECR + SSM -> EC2), private encrypted S3 artifacts/datasets, and CloudWatch log shipping.

---

## 2. Offline vs. Online Architectural Boundaries

| Boundary | Offline Path (Training & Governance) | Online Path (Serving & Observability) |
| :--- | :--- | :--- |
| **Trigger** | CLI (`python -m ml_platform.training.train`) or `scripts/init_mlflow_registry.py` | HTTP requests via Uvicorn / FastAPI (`ml_platform.serving.app:app`) |
| **Data Contract** | Raw CSV (`21` cols including `customerID`, `Churn`) validated and split | Predictive request schema (`19` features strictly; `customerID`/`Churn` rejected `422`) |
| **Artifact Coupling** | Fits full preprocessing + estimator pipeline; validates & tags `@approved` | Loads frozen `@approved` (or `@production`) MLflow pipeline once at startup; never trains |
| **Latency Budget** | Minutes acceptable for 5-fold CV across 4 families | Target milliseconds (`34.24 ms` measured single HTTP, bounded by `30.0s` timeout) |
| **Fault Domain** | Fails fast cleanly if dataset/schema/gates fail; never publishes unapproved model | Prediction availability prioritized over optional SQLite telemetry persistence |

---

## 3. Mermaid Diagrams

### 3.1 Complete System Architecture

```mermaid
flowchart TB
    Dev["Developer Push / PR"] --> CI["GitHub Actions CI (Quality, Tests, Docker, Trivy, Compose)"]
    CI -->|main green + OIDC| CD["GitHub Actions Deploy"]
    CD -->|Push Immutable SHA Tag| ECR["Amazon ECR (mlforge-api:SHA)"]
    CD -->|Sync Verified CSV| S3["Amazon S3 (datasets & mlflow-artifacts)"]
    CD -->|AWS SSM Run Command| EC2["Amazon EC2 (Amazon Linux 2023 + Docker)"]

    subgraph EC2_Runtime["EC2 / Local Production Runtime"]
        MLflow["MLflow Tracking & Registry"] <-->|Artifacts / State| Storage["S3 or PostgreSQL + Named Volume"]
        API["FastAPI Container (non-root appuser :8000)"] -->|Startup Load @approved| MLflow
        API -->|"stdout JSON (request_id, version, latency)"| Logs["CloudWatch awslogs / Docker Logs"]
        API -->|Writes Anonymized Window| DB["BoundedMonitoringStore (SQLite WAL)"]
        Prom["Prometheus (:9090)"] -->|Scrape /metrics + Alerts| API
        Graf["Grafana (:3000)"] -->|PromQL Dashboard| Prom
    end
```

### 3.2 ML Training Lifecycle

```mermaid
flowchart LR
    CSV["IBM Telco CSV (7,043 rows, SHA-256)"] --> Ingest["Ingestion & Quality Validation"]
    Ingest --> Strip["Strip customerID & Churn"]
    Strip --> Split["Stratified Split (80% Dev: 5,634 / 20% Test: 1,409)"]
    Split --> CV["5-Fold StratifiedKFold CV (4 Candidate Pipelines)"]
    CV --> Select["Selection Policy (Recall >= 0.50, Max CV PR-AUC, 0.005 Tie Tol.)"]
    Select -->|Logistic Regression Selected| Final["Single Evaluation on Untouched Test Set"]
    Final --> Artifacts["artifacts/ (.joblib, metrics, report) + MLflow Registry"]
```

### 3.3 Online Prediction Request Lifecycle

```mermaid
sequenceDiagram
    participant C as Client
    participant Corr as RequestCorrelationMiddleware
    participant Sec as SecurityHardeningMiddleware
    participant API as FastAPI Route (/api/v1/predict)
    participant Svc as ChurnPredictionService
    participant Mgr as ModelManager (@approved)
    participant Mon as BoundedMonitoringStore (SQLite)

    C->>Corr: POST /api/v1/predict (+ optional X-Request-ID / X-API-Key)
    Corr->>Sec: Bind UUID request_id & start latency timer
    Sec->>Sec: Auth (optional 401), Rate Limit (429), Body Size (413), Timeout (504)
    Sec->>API: Forward sanitized request
    API->>API: Pydantic validation (19 features, extra=forbid -> 422)
    API->>Svc: predict_single(payload)
    Svc->>Mgr: predict_proba_batch(df)
    Mgr-->>Svc: Probability array [0, 1]
    Svc->>Mon: _record_monitoring_safely() (degrades gracefully on error)
    Svc-->>API: PredictResponse (prediction, label, probability, model, latency_ms)
    API-->>Sec: Response
    Sec-->>Corr: Add security headers (nosniff, DENY, no-referrer, no-store)
    Corr-->>C: JSON + X-Request-ID (log sanitized JSON + increment Prometheus metrics)
```

### 3.4 MLflow Model Lifecycle

```mermaid
flowchart LR
    Train["Run Training (MLForge-Churn)"] --> Child["4 Nested Candidate Runs + 1 Parent Run"]
    Child --> Log["Log Params, Metrics, SHA-256, Signature, Pipeline"]
    Log --> Reg["Register MLForge-Churn-Model Version"]
    Reg --> Cand["Assign @candidate Alias"]
    Cand --> Gates{"4 Validation Gates Pass?"}
    Gates -->|No| Block["Reject Approval + Log Reason"]
    Gates -->|Yes| Appr["Assign @approved Alias"]
    Appr -->|"Explicit Deployment Decision"| Prod["Assign @production Alias"]
```

### 3.5 CI/CD Pipeline (`ci.yml` + `deploy.yml`)

```mermaid
flowchart TD
    Push["Git Push / Pull Request"] --> Quality["Quality: Secret Check, Ruff, Format, Mypy, Compose Config"]
    Quality --> Tests["Tests: Pytest + Cov, Dataset SHA-256, ML Quality Gate"]
    Quality --> Docker["Docker: Build SHA Image, non-root whoami, /health"]
    Quality --> Security["Security: pip-audit, Trivy Image, Trivy Config Scan"]
    Tests & Docker & Security --> Int["Integration: Compose Up + ci_smoke_test.py + Down -v"]
    Int -->|"CI Passed on main"| OIDC["deploy.yml: GitHub OIDC -> Assume AWS IAM Role"]
    OIDC --> PushECR["Push mlforge-api:SHA to ECR + Sync CSV to S3"]
    PushECR --> SSM["AWS SSM -> scripts/deploy_ec2.sh (+ Auto Rollback on Probe Fail)"]
```

### 3.6 AWS Cloud Deployment

```mermaid
flowchart LR
    GHA["GitHub Actions"] -->|"OIDC (No Static Keys)"| IAM["IAM Deployment Role"]
    IAM -->|Push Image| ECR["Amazon ECR"]
    IAM -->|Upload CSV| S3["Amazon S3 (Private, AES256, Versioned)"]
    IAM -->|SendCommand| SSM["AWS Systems Manager"]
    SSM -->|Deploy Command| EC2["EC2 AL2023 (t3.small, Port 8000 Open Only)"]
    ECR -->|Pull SHA Image| EC2
    EC2 -->|Read/Write Artifacts| S3
    EC2 -->|awslogs + Cloud-Init| CW["Amazon CloudWatch Logs"]
```

### 3.7 Monitoring, Drift & Alerting

```mermaid
flowchart LR
    TrainData["Training Dataset + @approved Model"] --> Base["reference_baseline.json (19 features + score quantiles)"]
    Live["Live Scoring Requests"] --> Metrics["/metrics (HTTP, Prediction, Error, Degradation)"]
    Live --> Store["BoundedMonitoringStore (max 5,000 rows)"]
    Store & Base --> Drift["evaluate_drift() (Numeric/Cat/Pred PSI)"]
    Drift -->|"< 30 samples"| Insuff["insufficient_data"]
    Drift -->|"PSI < 0.10"| OK["no_drift"]
    Drift -->|"0.10 <= PSI <= 0.20"| Mod["moderate_drift"]
    Drift -->|"PSI > 0.20"| Sig["significant_drift -> mlforge_drift_status_code = 2"]
    Metrics & Drift --> Prom["Prometheus (:9090 + alerts.yml)"]
    Prom --> Graf["Grafana Dashboard (:3000)"]
```

### 3.8 Security & Reliability Failure Flows

```mermaid
flowchart TD
    Req["Incoming HTTP Request"] --> AuthCheck{"Auth Failed?"}
    AuthCheck -->|Yes| R401["401 UNAUTHORIZED"]
    AuthCheck -->|No| RateCheck{"Rate Exceeded?"}
    RateCheck -->|Yes| R429["429 RATE_LIMIT_EXCEEDED (+ Retry-After)"]
    RateCheck -->|No| SizeCheck{"Body > Max Bytes?"}
    SizeCheck -->|Yes| R413["413 PAYLOAD_TOO_LARGE"]
    SizeCheck -->|No| ReadyCheck{"Model Loaded?"}
    ReadyCheck -->|No| R503["503 MODEL_NOT_READY (/health stays 200)"]
    ReadyCheck -->|Yes| Infer{"Inference Outcome"}
    Infer -->|Timeout| R504["504 REQUEST_TIMEOUT"]
    Infer -->|Exception| R500["500 PREDICTION_FAILED (No Traceback) + Error Metric"]
    Infer -->|Success| StoreCheck{"SQLite Write OK?"}
    StoreCheck -->|No| Deg["Log Warning + Set Store Degraded = 1 -> STILL Return 200"]
    StoreCheck -->|Yes| R200["200 PredictResponse + Security Headers + X-Request-ID"]
```

---

## 4. Architecture Trade-Offs (Single-Node Cost-Conscious Design)

| Choice Made | Why Chosen for MLForge | Known Trade-Off / When to Revisit |
| :--- | :--- | :--- |
| **Logistic Regression over XGBoost** | Highest CV `PR-AUC` (`0.6703`) and highest CV `Recall` (`0.7953`) with `class_weight="balanced"`, lower latency, interpretable coefficients, and within policy simplicity rules (`complexity_rank=1`). | Non-linear feature interactions could favor tuned tree ensembles if richer behavioral/time-series features are added later. |
| **PR-AUC & Recall over Accuracy** | Churn positive rate is `26.54%`; PR-AUC highlights minority-class ranking quality and avoids hiding false negatives behind `73.5%` baseline accuracy. | Threshold calibration (`0.50` default) must align with retention campaign capacity in downstream CRM integration. |
| **EC2 + Docker instead of EKS/ECS** | Minimal idle cost (~`$16–$20/mo` EC2/EBS footprint), simple SSM deployment, zero cluster control-plane cost for a single FastAPI container + MLflow. | Manual/vertical scaling ceiling; migrate to ECS/Fargate or EKS behind an ALB if zero-downtime multi-AZ horizontal autoscaling becomes necessary. |
| **SQLite WAL Monitoring Store** | Zero extra DB server in serving path, simple `5,000`-row ring-buffer retention, graceful degradation on failure. | Bound to single-instance container storage; move telemetry writes to PostgreSQL if running multiple API replicas. |
| **In-Process Sliding-Window Limiter** | Zero Redis operational overhead or network hop for single-EC2 deployment, bounded `10,000`-client LRU cap. | Per-worker/per-instance memory only; horizontal scaling requires shared gateway or Redis-backed quotas. |
| **S3 + ECR + GitHub OIDC + Prometheus/Grafana** | S3 decouples durable ML artifacts from ephemeral compute; ECR provides immutable SHA digests; OIDC eliminates static AWS keys in CI; Prometheus/Grafana give zero-license-cost telemetry portability alongside CloudWatch logs. | Local Docker execution was blocked on this Windows workstation, and cloud deployment awaits live Terraform apply + AWS credentials. |
