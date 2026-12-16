# MLForge — Portfolio Descriptions

Tailored project summaries for resumes, LinkedIn profiles, GitHub descriptions, and technical recruiters—strictly grounded in the implemented Phases 0–8 platform.

---

## 1. Short Version (2–3 Lines)

**MLForge** is an end-to-end customer churn prediction and MLOps platform combining deterministic Scikit-learn training, MLflow Tracking/Model Registry governance (`@candidate` -> `@approved`), and a hardened FastAPI serving layer. It includes multi-stage Docker Compose packaging, Prometheus/Grafana observability with PSI drift detection, GitHub Actions CI/CD, and modular Terraform AWS deployment architecture.

---

## 2. Resume Version (4 High-Impact Bullets)

- **Reproducible ML & MLflow Registry:** Built a leak-free Scikit-learn/XGBoost churn pipeline (`7,043` IBM Telco rows, SHA-256 verified) with 5-fold Stratified CV (`0.6703` PR-AUC, `0.7861` holdout Recall on selected Logistic Regression), nested MLflow runs, inferred 19-feature signatures, and 4 automated validation gates promoting `@candidate` -> `@approved`.
- **Hardened FastAPI Serving Layer:** Decoupled MLflow registry inference (`34.24 ms` local single prediction, `0.0` parity delta) with ASGI security middleware (`413` body-byte caps, per-peer `429` sliding-window rate limiting, optional constant-time API-key auth, security headers, `504` timeouts) and graceful `lifespan` shutdown.
- **Observability & Drift Monitoring:** Instrumented `GET /metrics` for Prometheus + provisioned 11-panel Grafana dashboards, structured CloudWatch-ready JSON logs with `X-Request-ID`, Prometheus alert rules, and a `5,000`-row bounded SQLite store computing PSI numerical/categorical/prediction drift while keeping inference `200` on monitoring DB degradation.
- **CI/CD & Cloud Infrastructure as Code:** Engineered a multi-stage non-root Docker Compose stack (`PostgreSQL`, `MLflow`, `API`, `Prometheus`, `Grafana`), 5-job GitHub Actions CI (`pytest` `89/89` tests at `92%` cov, Ruff, strict Mypy, `pip-audit`, Trivy), and modular Terraform for keyless GitHub OIDC -> ECR -> EC2/SSM rollback + S3 + CloudWatch.

---

## 3. LinkedIn Project Description

**MLForge — Production ML + MLOps + Cloud Platform**

I built **MLForge** around a clear engineering goal: *don't just train a model in a notebook—design, validate, serve, secure, monitor, and deploy it like a real production system.*

Using customer churn prediction on the IBM Telco dataset (`7,043` records, `26.54%` churn rate), MLForge separates offline training and governance from online low-latency inference:
- **Reproducible Training & Governance:** Deterministic feature preprocessing (`ChurnDataCleaner` + `ColumnTransformer`) packaged inside Scikit-learn `Pipeline` artifacts, 5-fold cross-validation (`PR-AUC` & `Recall` focus), MLflow experiment lineage, and automated registry approval gates (`@candidate` -> `@approved`).
- **Hardened Production Serving:** FastAPI microservice loading the registry alias once at startup, protected with bounded payload checks (`413`), sliding-window peer rate limiting (`429`), optional constant-time API key auth (`401`), security headers, load/request timeouts (`504`), and sanitized error contracts.
- **Observability & PSI Drift Detection:** Non-PII single-line JSON logs with `X-Request-ID` correlation, Prometheus `/metrics`, Grafana dashboard provisioning, alert rules, and a resilient bounded SQLite store computing PSI drift against versioned training baselines.
- **Automation & Cloud Design:** Non-root hardened containers, multi-job GitHub Actions validation (`pytest` `89/89` tests, `92%` coverage, Ruff, Mypy, secret hygiene), and Terraform AWS infrastructure using keyless GitHub OIDC, ECR, private S3, EC2/SSM deployment with rollback, and CloudWatch logs.

*(Local ML, FastAPI serving, security, drift, and Compose config checks are verified locally; live Docker container runtime, GitHub Actions runs, and AWS provisioning are prepared for cloud execution.)*

---

## 4. GitHub Repository About / Short Overview

**Description (`< 160` chars):**
`End-to-end Customer Churn ML & MLOps platform: deterministic training, MLflow Registry gates, hardened FastAPI serving, Prometheus/Grafana PSI drift, CI/CD & Terraform AWS.`

**Suggested Topics:**
`mlops` · `machine-learning` · `fastapi` · `mlflow` · `docker` · `prometheus` · `grafana` · `drift-detection` · `terraform` · `github-actions` · `aws` · `python`

---

## 5. Recruiter-Friendly Summary

**What MLForge Shows:**
Data scientists often build models that work on a laptop; production ML engineers build the systems that keep those models reliable, traceable, and safe in deployment.

**MLForge** takes a customer churn prediction problem and wraps it with real software engineering discipline:
- **Automated Quality & Safety:** Instead of manual steps, the system validates input schemas, checks models against automated promotion gates before serving, blocks oversized or abusive API traffic, never logs private customer IDs or API keys, and keeps predicting even if telemetry storage degrades.
- **End-to-End Engineering Stack:** Built in Python `3.12` with FastAPI, MLflow, Docker Compose, Prometheus, Grafana, GitHub Actions, and Terraform AWS infrastructure—backed by `89` automated tests (`92%` code coverage) and full operational runbooks.
