# MLForge — Operational Deployment Runbook

This runbook documents repeatable procedures for local development, validation gates, Docker Compose execution, GitHub Actions CI/CD, AWS Terraform provisioning, rollback, and incident troubleshooting.

---

## 1. Local Development

### Prerequisites
- Python `3.12`
- `uv` (`>= 0.6` recommended)
- Optional for containers / cloud: Docker + Docker Compose v2, Terraform `>= 1.6`, AWS CLI

### Environment Setup & Dataset Acquisition
```bash
# 1. Create virtual environment and install locked dependencies + dev tools
uv venv --python 3.12 .venv
uv sync --frozen --extra dev

# 2. Optional environment template (never commit .env)
cp .env.example .env

# 3. Acquire public IBM Telco Customer Churn CSV & verify SHA-256
.venv/Scripts/python.exe scripts/download_data.py \
  --expected-sha256 16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91
```

*(On Linux/macOS shells, substitute `.venv/bin/python`.)*

### Local Training, MLflow & Baseline Generation
```bash
# Run deterministic training + MLflow tracking + validation gates + @approved assignment
.venv/Scripts/python.exe -m ml_platform.training.train --config configs/training/default.yaml

# Inspect experiments & registry locally at http://127.0.0.1:5000
.venv/Scripts/mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --port 5000

# Generate / refresh drift reference baseline from verified dataset & @approved model
.venv/Scripts/python.exe -m ml_platform.monitoring.baseline --config configs/training/default.yaml
```

### Local FastAPI Serving
```bash
.venv/Scripts/uvicorn.exe ml_platform.serving.app:app --host 127.0.0.1 --port 8000
```
Test live local endpoints:
- `GET http://127.0.0.1:8000/health` -> `200 {"status": "ok"}`
- `GET http://127.0.0.1:8000/ready` -> `200 {"status": "ready", ...}`
- `GET http://127.0.0.1:8000/docs` -> OpenAPI Swagger UI
- `GET http://127.0.0.1:8000/metrics` -> Prometheus exposition

---

## 2. Verification & Quality Gates (Verified Locally)

Run these commands cleanly before committing or releasing:

```bash
# Unit, ML, API, and integration test suite with coverage
.venv/Scripts/pytest.exe

# Ruff linting & formatting check
.venv/Scripts/ruff.exe check .
.venv/Scripts/ruff.exe format --check .

# Strict static type checks across src/
.venv/Scripts/mypy.exe src

# Secret & .dockerignore build-context hygiene scan
.venv/Scripts/python.exe scripts/ci_check_secrets.py

# ML regression & reproducibility gate
.venv/Scripts/python.exe scripts/ci_ml_quality_gate.py

# Docker Compose schema validation
docker compose config -q
docker compose --profile monitoring config -q
```

---

## 3. Docker & Local Compose Stack *(Configured; Live Daemon Pending Locally)*

```bash
# Build API image directly & verify non-root user
docker build -t mlforge-api:local .
docker run --rm --entrypoint whoami mlforge-api:local   # expected: appuser

# Start core production-like stack (postgres, mlflow, mlflow-init, api)
docker compose up -d --build

# Or start full observability stack (+ Prometheus :9090 and Grafana :3000)
docker compose --profile monitoring up -d --build

# Verify container health & readiness
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/ready
curl -fsS http://127.0.0.1:8000/api/v1/model/info

# Stop cleanly while preserving PostgreSQL, MLflow artifacts, Prometheus, and Grafana volumes
docker compose --profile monitoring down

# Full clean reset (destroys persistent volumes)
docker compose --profile monitoring down -v
```

---

## 4. GitHub Actions CI/CD *(Configured; Pending Push to Remote)*

- **Continuous Integration (`.github/workflows/ci.yml`):** Triggers on `pull_request` and `push` to `main`:
  - `quality`: Secret check, Ruff lint/format, Mypy, Compose config validation (`default` & `monitoring`).
  - `tests`: `pytest` + dataset `SHA-256` check + `ci_ml_quality_gate.py`.
  - `docker`: Multi-stage image build (`mlforge-api:${{ github.sha }}`), `appuser` check, `/health` smoke test.
  - `security`: `pip-audit` runtime vulnerability scan, **Trivy** Docker image scan (`CRITICAL`/`HIGH` fail on fixable), and **Trivy** `config` scan across `Dockerfile`, `docker-compose.yml`, and `infra/terraform/`.
  - `integration`: `docker compose build && docker compose up -d`, `scripts/ci_smoke_test.py`, log collection on failure, `down -v`.
- **Continuous Deployment (`.github/workflows/deploy.yml`):** Triggers automatically when `CI` succeeds on `main` (never deploys pull requests), authenticating via AWS OIDC without static AWS keys.

---

## 5. AWS Provisioning & Deployment *(Configured / Not Live-Verified Locally)*

*(Requires `terraform >= 1.6`, `aws` CLI, and an authenticated AWS account with OIDC-enabled GitHub repository variables/secrets configured.)*

1. **Prepare Terraform variables (`infra/terraform/`):**
   ```bash
   cd infra/terraform
   cp terraform.tfvars.example terraform.tfvars
   # Configure aws_region, github_repository ("owner/repo"), github_branch ("main"), instance_type
   terraform init
   terraform fmt -check
   terraform validate
   terraform plan
   terraform apply
   ```
2. **Capture Terraform Outputs:** Record `ecr_repository_url`, `s3_bucket_name`, `ec2_instance_id`, `deployment_role_arn`, and `ec2_api_url`.
3. **Configure GitHub Repository Secrets/Variables for `deploy.yml`:**
   - Secrets: `AWS_ROLE_TO_ASSUME` (`deployment_role_arn`), `ECR_REPOSITORY_URL`, `S3_BUCKET_NAME`, `EC2_INSTANCE_ID`, `EC2_API_URL`
   - Optional Variables: `AWS_REGION` (`us-east-1`), `MLFORGE_SERVING_MODEL_ALIAS` (`approved`)
4. **Automated Deploy Sequence (`main` push -> `.github/workflows/deploy.yml`):**
   - Assumes IAM deployment role via GitHub OIDC.
   - Builds/pushes immutable `mlforge-api:${GITHUB_SHA}` to ECR.
   - Uploads verified Telco CSV to S3 (`scripts/aws_init_cloud.py`).
   - Sends `AWS-RunShellScript` command via SSM to EC2 executing `scripts/deploy_ec2.sh`.
   - Verifies EC2 API externally with `scripts/ci_smoke_test.py --base-url "${EC2_API_URL}"`.
5. **Cleanup to Avoid Ongoing AWS Charges:**
   ```bash
   cd infra/terraform
   terraform destroy
   ```

---

## 6. Rollback Procedures

### Automatic EC2 Rollback (`scripts/deploy_ec2.sh`)
During SSM deployment, `scripts/deploy_ec2.sh` records the prior running image digest/tag in `/opt/mlforge/current_image.txt`. If the new container fails local `/health` or `/ready` checks inside its startup window, the script automatically restores and restarts `PREV_IMAGE` and exits non-zero so GitHub Actions surfaces the failed deployment.

### Manual Commit-SHA Rollback (`.github/workflows/deploy.yml`)
1. Open GitHub Actions -> **Deploy AWS** -> **Run workflow** (`workflow_dispatch`).
2. Enter the known-good `rollback_sha` (40-char Git commit SHA already present in ECR) and set `deploy_mode` accordingly.
3. Wait for SSM deployment and external `scripts/ci_smoke_test.py` validation to succeed.

### Model Alias Rollback (MLflow Registry)
If an unwanted model version holds `@approved` or `@production`, reassign the alias back to the previous validated model version via MLflow Registry (`MlflowClient().set_registered_model_alias(...)` or `promote_model_alias`) and restart the API container so `ModelManager.load()` picks up the prior version without touching container code.

---

## 7. Quick Operational Checks

- **API not ready (`503 MODEL_NOT_READY`):** Check MLflow reachability (`MLFLOW_TRACKING_URI`), verify `MLForge-Churn-Model@approved` exists, and inspect container logs for startup `startup_model_load_failed`.
- **Monitoring degraded (`status: "degraded"`):** Inspect `mlforge_monitoring_write_errors_total` and `mlforge_monitoring_store_degraded`; check volume permissions on `/app/artifacts/monitoring` or `MLFORGE_MONITORING_DB_PATH`.
- **Rate limit / Auth errors (`429` / `401`):** Respect `Retry-After` on `429`; confirm `MLFORGE_API_AUTH_ENABLED` and injected `MLFORGE_API_KEY` header (`X-API-Key` or `Authorization: Bearer`) on `401`.
