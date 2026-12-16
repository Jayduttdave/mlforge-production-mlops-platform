# Phase 0 Completion Report — Architecture & Technical Design

**Project:** MLForge — Production ML + MLOps + Cloud Platform  
**Use Case:** Customer Churn / Retention Prediction  
**Phase Completed:** Phase 0 — Architecture & Technical Design  
**Status:** Complete (Design-only; Phases 1–9 intentionally not started)

---

## 1. Files Created / Modified

| File | Purpose |
| :--- | :--- |
| [README.md](README.md) | Project overview, engineering principles, high-level system diagram, target repo layout, phased roadmap (Phases 0–9), and doc index |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | End-to-end system architecture, FastAPI serving topology, Docker/Compose strategy, storage/DB partitioning, security design, NFRs, and 13 Architectural Decision Records (ADRs) |
| [docs/TECHNICAL_DESIGN.md](docs/TECHNICAL_DESIGN.md) | Package module contracts (`src/ml_platform`), data validation & anti-leakage design, deterministic training CLI, imbalanced churn metrics, Pydantic API schemas, structured logging, monitoring diagram, reproducibility controls, and testing pyramid |
| [docs/ML_LIFECYCLE.md](docs/ML_LIFECYCLE.md) | End-to-end ML lifecycle diagram, ingestion/splitting rules, candidate model selection protocol, drift detection thresholds, and retraining loop |
| [docs/MLOPS_STRATEGY.md](docs/MLOPS_STRATEGY.md) | MLflow Experiment Tracking vs. Model Registry separation, model versioning state machine (`Candidate -> Validated -> Registered -> Approved -> Production -> Retired`), rollback mechanism, CI/CD GitHub Actions pipeline, monitoring & quality gates |
| [docs/AWS_ARCHITECTURE.md](docs/AWS_ARCHITECTURE.md) | AWS service topology (`S3`, `ECR`, `EC2`, `IAM`, `CloudWatch`), least-privilege IAM boundaries (EC2 instance profile & GitHub OIDC), VPC/Security Group hardening, cost-conscious sizing, deployment/rollback flow, and future scaling path |
| [PHASE_0_COMPLETION_REPORT.md](PHASE_0_COMPLETION_REPORT.md) | Phase 0 audit summary, validation log, limitations, and Phase 1 handoff |

No source code, Dockerfiles, CI/CD workflows, infrastructure scripts, or `.env` files were created.

---

## 2. Architecture Summary

MLForge separates **offline reproducible training** from **online stateless serving**:
1. **Data & Training Plane:** Deterministic CLI (`python -m ml_platform.training.train`) validates raw churn data, prevents target leakage via split-first rules, fits a unified `sklearn.pipeline.Pipeline` (preprocessing + candidate classifier), and logs parameters, metrics, dataset SHA-256, config YAML, and Git SHA to **MLflow Tracking** (PostgreSQL backend + S3 artifacts).
2. **Model Governance Plane:** Validated models meeting `PR-AUC` and `Recall` gates are registered in the **MLflow Model Registry** and move through `Candidate -> Validated -> Registered -> Approved -> Production -> Retired` with explicit approval and `< 5 min` rollback via `@production` alias or pinned ECR tag.
3. **Serving Plane:** A single hardened **FastAPI** container (Python 3.12, Pydantic v2, Uvicorn) loads the approved model artifact from MLflow/S3 once during startup `lifespan`, exposes `/health`, `/ready`, `/api/v1/model/info`, `/api/v1/predict`, `/api/v1/predict/batch`, and `/metrics`, and emits structured JSON logs with `X-Request-ID` correlation.
4. **Cloud & Delivery Plane:** **GitHub Actions** runs Ruff, Mypy, Pytest (unit/ML/API), Docker build, and Trivy security scanning, authenticates via **AWS OIDC**, pushes immutable `git_sha` images to **Amazon ECR**, deploys to **Amazon EC2** behind a TLS/rate-limiting reverse proxy, and runs post-deploy smoke tests. **CloudWatch** (plus Prometheus/Grafana/drift checks in Phase 7) provides system and ML observability.

---

## 3. Key Technology Decisions

- **Models:** Evaluate Logistic Regression (baseline), Random Forest, Gradient Boosting, and XGBoost; select using validation **PR-AUC** and **Recall** rather than raw accuracy due to churn class imbalance.
- **MLOps:** Self-hosted **MLflow** backed by **PostgreSQL** (transactional metadata/registry) and **Amazon S3** (durable datasets/artifacts/drift snapshots).
- **Serving & Packaging:** **FastAPI + Pydantic + Uvicorn** inside a multi-stage non-root **Docker** container; local multi-service stack (`api`, `mlflow`, `postgres`) orchestrated via Docker Compose.
- **Cloud Footprint:** **EC2 + S3 + ECR + IAM + CloudWatch** — deliberately omitting EKS, ECS, NAT Gateways, and premature microservices to keep cost, complexity, and failure modes realistic for a single developer.

---

## 4. Phase Boundaries

- **Completed:** Phase 0 (Architecture & Technical Design only).
- **Deferred (Not Started):**
  - Phase 1: ML Foundation & Reproducible Training (`pyproject.toml`, `src/ml_platform/data`, `features`, `training`, `evaluation`, unit/ML tests)
  - Phase 2: MLflow & Experiment Management
  - Phase 3: Production Model Serving (FastAPI)
  - Phase 4: Docker & Local Production Environment
  - Phase 5: CI/CD & Automated MLOps (GitHub Actions)
  - Phase 6: AWS Cloud Deployment
  - Phase 7: Monitoring & Model Observability
  - Phase 8: Reliability, Security & Production Hardening
  - Phase 9: Documentation, Portfolio & Interview Preparation

---

## 5. Validation Performed

The following repository checks were executed directly after authoring the deliverables:

1. **Repository File Audit:** Verified via PowerShell directory listing that only the Phase 0 documentation files (`README.md`, `docs/*.md`, `PHASE_0_COMPLETION_REPORT.md`) exist—zero Phase 1–9 application code, Dockerfiles, workflows, empty scaffold folders, or cloud deployments were added.
2. **Mermaid Diagram Verification:** Verified 7 Mermaid diagrams are present across `README.md`, `docs/ARCHITECTURE.md`, `docs/TECHNICAL_DESIGN.md`, `docs/ML_LIFECYCLE.md`, `docs/MLOPS_STRATEGY.md`, and `docs/AWS_ARCHITECTURE.md`, with quoted labels and valid diagram types (`flowchart`, `stateDiagram-v2`).
3. **Secret Hygiene Scan:** Ran text pattern scan across `README.md` and `docs/*.md` confirming zero hardcoded credentials, API keys, or secrets exist.
4. **Internal Consistency Review:** Verified consistent naming of endpoints (`/health`, `/ready`, `/api/v1/model/info`, `/api/v1/predict`, `/api/v1/predict/batch`), model lifecycle states, AWS services (`S3`, `ECR`, `EC2`, `IAM`, `CloudWatch`), and NFR targets across all documents.

*Note:* No Python tests, Docker builds, or AWS deployments were executed because Phase 0 contains design documentation only.

---

## 6. Known Limitations (Design Stage)

- **Target Dataset Choice:** Specific column names and exact numeric validation bounds (`tenure_months`, `monthly_charges`, etc.) are illustrative contracts and must be finalized against the chosen churn dataset in Phase 1.
- **Metric Gate Thresholds:** Concrete numeric cutoffs for `PR-AUC` and `Recall` promotion gates cannot be set responsibly before establishing the Phase 1 Logistic Regression baseline on the actual dataset.
- **Single-EC2 Availability Ceiling:** The initial single-instance EC2 architecture targets `99.0%` availability without multi-AZ load balancing; zero-downtime blue/green scaling is documented as a future step if traffic requires it.

---

## 7. Recommended Next Step

Begin **Phase 1 — ML Foundation & Reproducible Training**:
1. Initialize Git repository, `.gitignore`, `.env.example`, and `pyproject.toml` (Python 3.12, pinned dependencies, Ruff, Mypy, Pytest).
2. Acquire and fingerprint the Customer Churn dataset (with reproducible fetch/validation script).
3. Implement `src/ml_platform/{config,data,features,models,evaluation,training,utils}` plus unit and ML pipeline tests (`tests/unit`, `tests/ml`).
4. Run the Phase 1 baseline benchmark (Logistic Regression vs. Random Forest vs. Gradient Boosting vs. XGBoost) to establish empirical `PR-AUC` and `Recall` gates for Phase 2.
