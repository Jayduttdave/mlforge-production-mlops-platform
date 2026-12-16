# MLForge — Demo & Screenshot Sequence Guide

Ordered walkthrough and screenshot checklist for presenting **MLForge** cleanly in a GitHub README, demo recording, or engineering portfolio review. Items requiring a running Docker daemon, GitHub push, or live AWS account are explicitly marked as optional until live verification.

| Step | Asset / View | Source / Command to Open | Status |
| :--- | :--- | :--- | :--- |
| **1** | **GitHub Repository Overview** | Root `README.md` showing clear structure (`src/`, `tests/`, `monitoring/`, `infra/`, `docs/`) | Ready locally (*GitHub web view: Optional — capture after live validation*) |
| **2** | **End-to-End Architecture Diagram** | Mermaid diagram in `README.md` / `docs/ARCHITECTURE_DEEP_DIVE.md` | Ready locally |
| **3** | **MLflow Experiment (`MLForge-Churn`)** | Run `.venv/Scripts/mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --port 5000` -> Parent & 4 nested candidate runs, CV metrics, and dataset SHA-256 | Can be captured locally right now |
| **4** | **MLflow Model Registry (`MLForge-Churn-Model`)** | MLflow UI -> Models -> `MLForge-Churn-Model` showing version `2`, `@candidate`, `@approved`, and inferred 19-feature signature | Can be captured locally right now |
| **5** | **FastAPI OpenAPI Swagger (`/docs`)** | Run `.venv/Scripts/uvicorn.exe ml_platform.serving.app:app --port 8000` -> `http://127.0.0.1:8000/docs` | Can be captured locally right now |
| **6** | **Single & Batch Prediction Request** | `POST /api/v1/predict` with `19` features (via Swagger UI or `curl`, including `X-Request-ID`) | Can be captured locally right now |
| **7** | **Structured Prediction Response & Headers** | Capture response JSON (`prediction`, `probability`, `model`, `latency_ms`) + `X-Request-ID` + security headers (`nosniff`, `DENY`, `no-store`) + stdout JSON log | Can be captured locally right now |
| **8** | **Prometheus Metrics & Drift Endpoints** | `GET http://127.0.0.1:8000/metrics`, `/api/v1/monitoring/summary`, and `/api/v1/monitoring/drift` | Can be captured locally right now |
| **9** | **Grafana Observability Dashboard (`:3000`)** | `docker compose --profile monitoring up -d` -> `http://127.0.0.1:3000` -> *MLForge API & ML Observability* (`11` panels) | **Optional — capture after live validation** *(Docker Desktop daemon required)* |
| **10** | **Docker Compose Stack & Alerts (`:9090`)** | `docker compose --profile monitoring ps` & Prometheus `/alerts` UI showing all `6` `alerts.yml` rules | **Optional — capture after live validation** *(Docker Desktop daemon required)* |
| **11** | **GitHub Actions CI/CD Pipeline** | GitHub Actions tab showing 5 green `ci.yml` jobs (`Quality`, `Tests`, `Docker`, `Security` Trivy, `Integration`) | **Optional — capture after live validation** *(Capture after pushing to GitHub)* |
| **12** | **AWS Cloud Deployment & CloudWatch Logs** | `terraform apply` outputs (`ecr`, `s3`, `ec2`), OIDC `deploy.yml` run, and `/aws/ec2/mlforge-*-api` JSON log stream | **Optional — capture after live validation** *(Capture after live AWS apply)* |

---

## Live Terminal Demo Script (Works Locally Without Docker/AWS)

```bash
# 1. Start local FastAPI server against local Phase 2 sqlite:///mlflow.db
.venv/Scripts/uvicorn.exe ml_platform.serving.app:app --host 127.0.0.1 --port 8000

# 2. Verify liveness, readiness, and loaded @approved model metadata
curl -i http://127.0.0.1:8000/health
curl -i http://127.0.0.1:8000/ready
curl -s http://127.0.0.1:8000/api/v1/model/info

# 3. Score a prediction with correlation ID & check monitoring endpoints
curl -i -X POST http://127.0.0.1:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -H "X-Request-ID: demo-req-001" \
  -d '{"tenure":12,"MonthlyCharges":70.35,"TotalCharges":844.20,"gender":"Female","SeniorCitizen":0,"Partner":"No","Dependents":"No","PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check"}'

curl -s http://127.0.0.1:8000/api/v1/monitoring/summary
curl -s http://127.0.0.1:8000/api/v1/monitoring/drift
```
