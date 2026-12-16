# System Architecture

## 1. Architectural Vision & Constraints

MLForge is designed as a **lean, production-grade ML platform** for **Customer Churn / Retention Prediction**. It solves the classic gap between offline model experimentation and reliable production operation without introducing unnecessary enterprise sprawl.

### Core Design Tenets
- **Modular Monolith for Serving:** One cohesive FastAPI service handles validation, preprocessing, inference, and telemetry rather than splitting into premature microservices.
- **Decoupled Offline Training & Online Serving:** Model training runs as deterministic batch jobs (local or dedicated compute), logging artifacts to MLflow/S3. The FastAPI serving container is strictly read-only with respect to training—it loads an approved model artifact at startup and never retrains on live traffic.
- **Single-Developer Operability:** Every service, database, and AWS resource is selected for low operational overhead, clear failure modes, and predictable cost.

---

## 2. Overall System Architecture

```mermaid
flowchart TB
    subgraph Dev["Development & Experimentation"]
        CLI["Training CLI (python -m ml_platform.training.train)"]
        DataVal["Data Validation & Feature Pipeline"]
        TrainEval["Model Training & Evaluation"]
        CLI --> DataVal --> TrainEval
    end

    subgraph Registry["MLOps Control Plane"]
        MLflow["MLflow Tracking & Model Registry"]
        PG[("PostgreSQL (Metadata & Registry State)")]
        S3Artifacts[("Amazon S3 (Datasets & Model Artifacts)")]
        MLflow --> PG
        MLflow --> S3Artifacts
    end

    subgraph CICD["CI/CD Pipeline (GitHub Actions)"]
        Checks["Lint + Mypy + Unit/ML/API Tests"]
        BuildScan["Docker Build + Trivy Security Scan"]
        PushECR["Push Signed/Tagged Image"]
        Checks --> BuildScan --> PushECR
    end

    subgraph Cloud["AWS Production Environment"]
        ECR["Amazon ECR"]
        subgraph EC2Host["Amazon EC2 Instance"]
            Proxy["Reverse Proxy (TLS / Rate Limit)"]
            FastAPI["FastAPI Model Server (Uvicorn)"]
            Loader["Startup Model Loader"]
            Proxy --> FastAPI
            FastAPI --> Loader
        end
        CW["Amazon CloudWatch (Logs & Alarms)"]
        Prom["Prometheus / Grafana / Drift Analyzer"]
    end

    TrainEval -->|Log Params, Metrics, Model| MLflow
    PushECR --> ECR
    ECR -->|Pull Production Image| EC2Host
    Loader -->|Fetch Approved Model Artifact| S3Artifacts
    Loader -->|Resolve Model Version / Alias| MLflow
    FastAPI -->|Structured JSON Logs| CW
    FastAPI -->|Metrics & Prediction Logs| Prom
```

---

## 3. Component Architecture

### 3.1 Production Serving API (FastAPI + Pydantic + Uvicorn)
The inference service exposes a versioned, strongly typed HTTP interface:

| Endpoint | Method | Purpose | Readiness / Dependency |
| :--- | :--- | :--- | :--- |
| `/health` | `GET` | Liveness probe confirming process responsiveness | Independent of model state |
| `/ready` | `GET` | Readiness probe confirming model artifact is loaded in memory | Returns `503` until model load succeeds |
| `/model/info` | `GET` | Returns loaded `model_name`, `model_version`, `run_id`, and feature schema version | Requires loaded model |
| `/predict` | `POST` | Single customer churn prediction (`churn_probability`, `churn_label`, `model_version`, `request_id`, `latency_ms`) | Requires loaded model |
| `/predict/batch` | `POST` | Bounded batch churn scoring (capped record count and payload size) | Requires loaded model |
| `/metrics` | `GET` | Prometheus scrape endpoint (request counts, latency histograms, prediction scores) | Optional / internal network only |

**API Design Rules:**
- **Startup Loading:** The model and its fitted preprocessing pipeline are loaded once during FastAPI `lifespan` startup using a pinned model URI (e.g., `models:/churn-predictor@production` or immutable S3 artifact + version manifest).
- **Zero Retraining in API:** No training code, dataset ingestion, or MLflow experiment writes occur inside the serving process.
- **API Versioning:** Domain endpoints are mounted under `/api/v1` (with `/health` and `/ready` also available at root for standard load balancer/orchestrator probes).
- **Error Handling:** All `4xx`/`5xx` responses return a consistent structured JSON error envelope containing `request_id`, `error_code`, and safe diagnostic messages—never raw stack traces.

### 3.2 Docker & Local Environment Strategy
Containerization enforces parity between developer laptops, CI runners, and AWS EC2.

| Service | Environment Scope | Purpose |
| :--- | :--- | :--- |
| **`api` (FastAPI)** | **Production & Local Dev** | Multi-stage `python:3.12-slim` non-root container running Uvicorn workers |
| **`mlflow`** | **Local Dev / Shared MLOps** | MLflow Tracking & Registry server for logging experiments and promoting models |
| **`postgres`** | **Local Dev / MLOps Backend** | Relational backend store for MLflow metadata and optional prediction summary metadata |
| **`monitoring` (Prometheus / Grafana)** | **Optional / Phase 7** | Metrics scraping and dashboards; omitted from minimal production until Phase 7 |

Production deployments ship **only** the hardened `api` container (plus an optional lightweight reverse proxy on EC2 for TLS termination and rate limiting). Local `docker-compose.yml` orchestrates `api`, `mlflow`, and `postgres` for realistic end-to-end testing without cloud spend.

### 3.3 Storage & Database Responsibility Separation
To prevent duplicated state and oversized relational databases, storage responsibilities are strictly partitioned:

```text
Amazon S3      -> Raw/processed datasets, serialized MLflow model artifacts, drift reports
PostgreSQL     -> MLflow Tracking metadata, Model Registry versions/aliases, optional prediction audit metadata
Amazon ECR     -> Immutable versioned Docker container images
Amazon EC2     -> Stateless compute running the FastAPI serving container
```

**Why PostgreSQL Is Useful (and Bounded):**
- MLflow requires a transactional SQL backend (`backend-store-uri`) to support concurrent runs, search queries, and the Model Registry. SQLite is unsuitable beyond single-user local toys.
- PostgreSQL is **not** used to store raw training datasets, large feature matrices, or serialized model binaries (which belong in S3).

---

## 4. Security Architecture

Security controls are layered across secrets, API ingress, containers, and AWS infrastructure:

1. **Secrets Management:**
   - Zero secrets in Git (enforced via `.gitignore` and secret-scanning gates).
   - Local development reads from `.env` (gitignored) documented by `.env.example`.
   - Production EC2 uses **IAM Instance Profiles** (no static `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` stored on disk) and environment variables injected securely at deployment time.
   - GitHub Actions authenticates to AWS via **OIDC Federation**, eliminating long-lived IAM user keys in GitHub Secrets.
2. **API Hardening:**
   - Strict Pydantic input validation (types, numeric bounds, allowed categorical values, rejection of unexpected fields).
   - Payload size limits (e.g., `1 MB` max request body, max `500` items per `/predict/batch` request).
   - Rate limiting at the reverse proxy or middleware layer to mitigate abuse and resource exhaustion.
   - Sanitized error responses that omit internal file paths, SQL errors, or stack traces.
3. **Container Hardening:**
   - Multi-stage build: build dependencies (`gcc`, compilers) never enter the runtime image.
   - Non-root runtime user (`appuser`).
   - Automated **Trivy** vulnerability scanning in CI prior to ECR push.
4. **AWS Hardening:**
   - Least-privilege IAM policies scoped to specific S3 buckets/prefixes and ECR repositories.
   - EC2 Security Groups restricting inbound ports to HTTPS (`443`) / API port (`8000` behind proxy) and restricted SSH/SSM access.
   - S3 buckets configured with **Block Public Access** and server-side encryption (`SSE-S3` or `SSE-KMS`).

---

## 5. Non-Functional Requirements (NFRs)

These targets are calibrated for a realistic, single-developer production ML platform on modest AWS compute (e.g., `t3.small` or `t3.medium`):

| Category | Metric / Target | Measurement Method |
| :--- | :--- | :--- |
| **API Latency (Single)** | `p95 < 50 ms`, `p99 < 150 ms` for `POST /predict` | FastAPI latency middleware + Prometheus histogram |
| **API Latency (Batch)** | `p95 < 300 ms` for `100` records on `POST /predict/batch` | Integration benchmark / monitoring |
| **Availability** | `>= 99.0%` monthly uptime during active operation | CloudWatch / health-check probe synthetic checks |
| **Model Load Time** | `< 5 seconds` at container startup | Startup lifecycle log duration |
| **Max Payload Size** | `<= 1 MB` HTTP body; `<= 500` records per batch call | Reverse proxy + Pydantic validator |
| **Training Reproducibility** | Identical metrics (`delta <= 1e-4`) across runs with same code, data hash, config, and seed | ML test suite + MLflow parameter/metric comparison |
| **Test Coverage** | `>= 80%` line coverage across `src/ml_platform` | `pytest --cov` gate in CI |
| **Deployment Rollback** | `< 5 minutes` to restore previous stable image + model version | Automated re-deploy of prior ECR SHA tag / MLflow `@production` alias revert |
| **Drift Detection Cadence** | Daily scheduled evaluation (or per `1,000` scored predictions) | Evidently / statistical drift job comparing live window vs. training baseline |

---

## 6. Architectural Decision Records (ADRs)

### ADR-01: XGBoost & Tabular Baselines vs. Deep Learning
- **Decision:** Evaluate **Logistic Regression** (interpretable baseline), **Random Forest**, **Gradient Boosting**, and **XGBoost**, selecting the winner via validation PR-AUC and Recall gates.
- **Reasoning:** Customer churn is structured tabular data (10–50 features, mixed numeric/categorical). Gradient-boosted trees (especially XGBoost) consistently outperform deep neural networks on medium-sized tabular datasets, require far less tuning/compute, train deterministically in seconds on CPU, and natively support feature importance and SHAP explainability.

### ADR-02: MLflow vs. Alternatives (Weights & Biases, Custom JSON, SageMaker)
- **Decision:** Use self-hosted **MLflow** (Tracking + Model Registry) backed by PostgreSQL and S3.
- **Reasoning:** MLflow provides an open-source, industry-standard unified API for both experiment tracking and model lifecycle management without vendor lock-in or SaaS subscription costs. Unlike ad-hoc JSON files, MLflow natively links parameters, metrics, artifacts, and promotion stages/aliases.

### ADR-03: FastAPI vs. Flask / BentoML / TorchServe
- **Decision:** Use **FastAPI + Pydantic v2 + Uvicorn**.
- **Reasoning:** FastAPI offers native request/response schema validation, automatic OpenAPI documentation, async I/O support for telemetry/health checks, clean lifespan hooks for startup model loading, and minimal boilerplate. BentoML/TorchServe add unnecessary framework abstraction for a Scikit-learn/XGBoost tabular model.

### ADR-04: Docker & Multi-Stage Builds vs. Bare-Metal Python Deployments
- **Decision:** Package the API in a multi-stage **Docker** container.
- **Reasoning:** Eliminates OS/Python library drift between local development, GitHub Actions, and EC2. Enables Trivy security scanning on the exact artifact that runs in production and makes rollbacks atomic via immutable image tags.

### ADR-05: Amazon EC2 vs. ECS / EKS / AWS Lambda
- **Decision:** Deploy the production container to a single **Amazon EC2** instance (managed via Docker/Compose or systemd + SSM/SSH).
- **Reasoning:** For a small-to-medium single-service ML API, EC2 offers full transparency into networking, Docker runtime, memory limits, and CloudWatch logging at minimal cost (Free Tier / `t3.small`). AWS Lambda introduces cold-start latency and package-size friction for ML dependencies; ECS adds ALB/task-definition cost and complexity; EKS is over-engineered for one serving container.

### ADR-06: Amazon S3 vs. Local Disk / EFS / Database Blobs
- **Decision:** Store datasets, MLflow artifacts, and drift reports in **Amazon S3**.
- **Reasoning:** S3 provides durable, versioned, cheap object storage decoupled from EC2 instance lifecycle. If an EC2 instance is replaced, no datasets or trained model artifacts are lost.

### ADR-07: Amazon ECR vs. Docker Hub / GHCR
- **Decision:** Use **Amazon ECR** for production Docker images.
- **Reasoning:** Native IAM integration with EC2 instance profiles and GitHub Actions OIDC, private-by-default security, built-in vulnerability scanning, and low-latency pulls inside the same AWS region.

### ADR-08: PostgreSQL vs. SQLite / MySQL / DynamoDB
- **Decision:** Use **PostgreSQL** for MLflow's backend store and optional structured metadata.
- **Reasoning:** SQLite suffers from file-locking concurrency issues and cannot be shared cleanly across containers or hosts. PostgreSQL is the industry-standard relational store for MLflow, handles transactional model version promotions reliably, and supports JSONB if lightweight prediction metadata is stored later.

### ADR-09: CloudWatch vs. Prometheus & Grafana
- **Decision:** Use **CloudWatch** as the baseline AWS operational layer (EC2 host metrics, container stdout logs, uptime alarms) and pair it with **Prometheus + Grafana + Evidently** (Phase 7) for granular ML/API telemetry and drift dashboards.
- **Reasoning:** CloudWatch is native to EC2 with zero extra infrastructure to maintain for log retention and alerting. However, CloudWatch is weak at custom ML distribution histograms and drift visualizations; Prometheus + Grafana fill that MLOps observability gap cleanly.

### ADR-10: Why Kubernetes Is Not Core
- **Decision:** Do **not** use Kubernetes (EKS/k3s) in the core platform.
- **Reasoning:** Running EKS introduces significant control-plane cost (`~$73/month` before worker nodes), YAML/Helm operational overhead, and failure modes unrelated to ML engineering. A single container on EC2 satisfies availability and latency targets cleanly. Kubernetes is documented in `docs/AWS_ARCHITECTURE.md` only as a future horizontal scaling path.

### ADR-11: Why the System Is Not Microservices-Heavy
- **Decision:** Keep feature transformation and model inference inside **one** FastAPI service, separate from offline batch training.
- **Reasoning:** Splitting preprocessing, feature lookup, and model scoring into separate network hops adds serialization overhead, latency, distributed tracing complexity, and skew risks for zero benefit at this traffic scale.

### ADR-12: Model Registry Strategy
- **Decision:** Store immutable model artifacts (fitted preprocessing pipeline + model + signature + metadata) in S3 indexed by **MLflow Model Registry** versions and aliases (`@candidate`, `@staging`, `@production`).
- **Reasoning:** Decouples code deployments from model updates and guarantees every model version is linked to its training run, dataset hash, and evaluation metrics.

### ADR-13: Model Promotion Strategy
- **Decision:** Enforce a strict state progression (`Candidate -> Validated -> Registered -> Approved -> Production -> Retired`) gated by automated metric/schema checks plus explicit promotion approval.
- **Reasoning:** Prevents degraded or unvalidated models from silently overwriting production. Rollback simply reassigns the `@production` alias (or pinned `MODEL_VERSION`) and restarts/reloads the service without manual file copying.
