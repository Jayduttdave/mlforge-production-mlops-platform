# Phase 4 Completion Report — Docker & Local Production Environment

**Project:** MLForge — Production ML + MLOps + Cloud Platform  
**Use Case:** Customer Churn / Retention Prediction  
**Phase:** Phase 4 — Docker & Local Production Environment  

---

## 1. Status

**Phase 4 — BLOCKED ON LIVE DOCKER DAEMON EXECUTION (Artifacts, Compose Config & Tests Complete)**

- All Phase 4 Dockerfiles, `.dockerignore`, `docker-compose.yml`, idempotent MLflow registry initialization script (`scripts/init_mlflow_registry.py`), HTTP/remote-artifact compatibility fixes, documentation (`docs/DOCKER.md`, `README.md`), and automated Python/Compose checks are implemented and passing.
- Live container runtime execution (`docker compose build`, `docker compose up -d`, container image sizing, live `whoami` inside container, and `docker compose down / up` persistence verification) is **blocked** in this environment because the Docker Desktop daemon is not running (`open //./pipe/docker_engine: The system cannot find the file specified`) and Docker Desktop's `dataFolder` (`C:\ProgramData\DockerDesktop\vm-data`) sits on `C:\` which has only `1.97 GB` free space (`D:\` has `99.98 GB` free).

---

## 2. Architecture

```text
                       Docker Compose (mlforge-net)
   ┌────────────────────┬────────────────────┬────────────────────┐
   ▼                    ▼                    ▼                    ▼
postgres             mlflow             mlflow-init              api
(postgres:16-alpine) (mlflow.Dockerfile) (Dockerfile one-shot)  (Dockerfile runtime)
   │                    │                    │                    │
   ▼                    ▼                    └─ trains/registers ─┘
[postgres-data]   [mlflow-artifacts]            @approved
```

- **Network:** Isolated bridge network `mlforge-net`. Inter-container communication uses service hostnames (`mlflow -> postgres:5432`, `mlflow-init -> http://mlflow:5000`, `api -> http://mlflow:5000`)—never `localhost`.
- **Volumes:** Named persistent volumes `postgres-data` (`/var/lib/postgresql/data`) and `mlflow-artifacts` (`/mlflow/artifacts`).
- **Dual-Mode Compatibility Preserved:** Local non-Docker Phase 2/3 execution continues using `sqlite:///mlflow.db` + `./mlartifacts`, while Docker Compose uses PostgreSQL + `--serve-artifacts` HTTP artifact proxying.

---

## 3. Dockerfile

Defined in [Dockerfile](Dockerfile) and [docker/mlflow.Dockerfile](docker/mlflow.Dockerfile), filtered by [.dockerignore](.dockerignore):

- **Base Image:** `python:3.12-slim`
- **Multi-Stage Build (`Dockerfile`):**
  1. `builder` stage: Installs `uv` (`ghcr.io/astral-sh/uv:0.6.14`) and runs `uv sync --frozen --no-dev --no-install-project`, followed by `uv sync --frozen --no-dev --no-editable` to install `ml_platform` non-editably into `/app/.venv` (excluding dev-only tools `pytest`, `mypy`, `ruff`, `httpx`).
  2. `runtime` stage: Installs only `libgomp1` (required by XGBoost/OpenMP), creates system user/group `appuser` (`uid=1001`, `gid=1001`), copies `/app/.venv`, `configs/`, and `scripts/` owned by `appuser`, sets `USER appuser`, exposes `8000`, defines a `/health` `HEALTHCHECK`, and runs:
     `CMD ["uvicorn", "ml_platform.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]`
- **No Secrets in Image:** `.dockerignore` excludes `.env`, `.env.*`, `.venv`, `.git`, `mlflow.db*`, `mlruns`, `mlartifacts`, `artifacts`, `data/raw`, `tests`, and `docs`.

---

## 4. Docker Compose

Defined in [docker-compose.yml](docker-compose.yml):

| Service | Port(s) | Dependency / Condition | Healthcheck | Volume(s) |
| :--- | :--- | :--- | :--- | :--- |
| `postgres` (`postgres:16-alpine`) | `5432:5432` | None | `pg_isready -U ${POSTGRES_USER:-mlflow} -d ${POSTGRES_DB:-mlflow}` | `postgres-data:/var/lib/postgresql/data` |
| `mlflow` (`docker/mlflow.Dockerfile`) | `5000:5000` | `postgres: service_healthy` | `GET http://127.0.0.1:5000/health` | `mlflow-artifacts:/mlflow/artifacts` |
| `mlflow-init` (`Dockerfile`) | None (one-shot) | `mlflow: service_healthy` | Exit status `0` | None |
| `api` (`Dockerfile`) | `8000:8000` | `mlflow: service_healthy`, `mlflow-init: service_completed_successfully` | `GET http://127.0.0.1:8000/health` | None |

---

## 5. MLflow

- **Docker Tracking URI:** `http://mlflow:5000` (via `MLFLOW_TRACKING_URI` env var; supported in both `serving/config.py` and `training/train.py` / `init_mlflow_registry.py`).
- **MLflow backend store = PostgreSQL:** Configured via `--backend-store-uri postgresql://${POSTGRES_USER:-mlflow}:${POSTGRES_PASSWORD:-mlflow_dev_password}@postgres:5432/${POSTGRES_DB:-mlflow}` in `docker-compose.yml` (verified zero SQLite usage in Docker config via unit tests).
- **Artifact Store:** `--serve-artifacts --artifacts-destination /mlflow/artifacts` backed by the persistent `mlflow-artifacts` named volume. Updated `ml_platform.mlops.tracking._resolve_artifact_location` so HTTP tracking URIs let the MLflow server manage `mlflow-artifacts:/` rather than binding a client-local `file://` path.
- **Experiment / Model / Alias:** `MLForge-Churn` -> `MLForge-Churn-Model` -> `@approved` (`@production` not auto-promoted).

---

## 6. Model Initialization

Implemented in [scripts/init_mlflow_registry.py](scripts/init_mlflow_registry.py):
1. Waits for `http://mlflow:5000/health` (`wait_for_mlflow`).
2. Checks `MlflowClient.get_model_version_by_alias("MLForge-Churn-Model", "approved")`.
3. If already registered (e.g., after container restarts), exits `0` immediately without retraining.
4. If absent on a fresh PostgreSQL volume, downloads the IBM Telco Customer Churn CSV to `/tmp/mlforge_data/` and executes the Phase 1/2 `run_training(config)` pipeline against `http://mlflow:5000`, registering `MLForge-Churn-Model`, running all 4 validation gates, and assigning `@candidate` and `@approved`.
5. Idempotency (`True` on first run, `False` on second run) is verified by `tests/integration/test_init_registry.py`.

---

## 7. API Validation

- **Local FastAPI / MLflow Integration Verified (via `pytest`):** `/health`, `/ready`, `/api/v1/model/info`, `/api/v1/predict`, `/api/v1/predict/batch`, `503` unloaded state, `422` batch limit and schema rejection.
- **Live Dockerized Container HTTP Validation:** **Unverified (blocked)** — Docker Desktop daemon is not running on host.

---

## 8. Prediction Parity

- **Local Phase 3 Parity Verified:** `0.0` probability difference between FastAPI and direct `mlflow.sklearn.load_model`.
- **Dockerized Container Parity:** **Unverified (blocked)** — awaiting live Docker daemon execution.

---

## 9. Persistence

- Compose stack defines persistent named volumes `postgres-data` and `mlflow-artifacts`, and `init_mlflow_registry.py` idempotency was verified in integration tests (`tests/integration/test_init_registry.py`).
- Live `docker compose down` + `docker compose up -d` persistence test: **Unverified (blocked)** — awaiting live Docker daemon execution.

---

## 10. Security

- Dedicated non-root `appuser` (`uid=1001`) configured in `Dockerfile` (`USER appuser`). *(Live `whoami` inside running container unverified until daemon starts.)*
- No secrets committed; `.env` gitignored; `.dockerignore` blocks `.env*` and local `mlflow.db*`.
- Runtime image excludes dev/test packages (`--no-dev`).
- Isolated Compose bridge network (`mlforge-net`); no `privileged: true`, no Docker socket mount, no host source mounts.
- Production warning documented in `.env.example` and `docs/DOCKER.md` not to reuse `mlflow_dev_password` outside local evaluation.

---

## 11. Image Size

- **Unverified (blocked)** — `docker compose build` could not run without the Docker daemon running.

---

## 12. Test Results

| Check | Command | Result |
| :--- | :--- | :--- |
| **Pytest + Coverage** | `.venv\Scripts\pytest.exe` *(loopback sockets permitted)* | **62 passed in 242.10s**, **92% line coverage** (`1,291` statements, `104` missed) |
| **Ruff Lint** | `.venv\Scripts\ruff.exe check .` | **All checks passed** (`0` errors) |
| **Ruff Format** | `.venv\Scripts\ruff.exe format --check .` | **62 files already formatted** |
| **Mypy Strict Typing** | `.venv\Scripts\mypy.exe src` | **Success: no issues found in 26 source files** |
| **Docker Compose Validation** | `docker compose config -q` | **Exit code `0`** (`compose_exit=0`) |
| **Live `docker compose build / up`** | `docker info` | **Blocked:** Docker Desktop daemon not running (`open //./pipe/docker_engine`), and `C:\` has `1.97 GB` free while `dataFolder` points to `C:\ProgramData\DockerDesktop\vm-data` |

---

## 13. Phase Boundary Verification

Confirmed **Phase 5–9 functionality was NOT implemented**:
- No GitHub Actions workflows
- No AWS (`S3`, `ECR`, `EC2`, `IAM`, `CloudWatch`) or Terraform code
- No Prometheus, Grafana, or drift detection
- No Kubernetes manifests
- No auto-promotion to `@production`

---

## 14. Known Limitations

- **Live Container Execution Unverified:** Docker Desktop daemon must be started (with adequate disk space—recommended pointing Docker Desktop's disk image location to `D:\` which has `99.98 GB` free rather than `C:\` at `1.97 GB` free) and then run:
  ```bash
  docker compose build
  docker compose up -d
  docker compose ps
  ```
  to complete live container runtime, image size, `whoami`, HTTP endpoint, and `docker compose down / up` persistence verification.

---

## 15. Phase 5 Handoff

Once Docker Desktop is started and `docker compose build && docker compose up -d` is verified locally, Phase 5 (**CI/CD & Automated MLOps**) will consume:
1. `Dockerfile` for CI container builds, Trivy security scanning, and immutable `git_sha` image tagging.
2. `pyproject.toml`, `uv.lock`, Ruff, Mypy, and Pytest (`tests/unit`, `tests/ml`, `tests/api`, `tests/integration`) as automated PR/push CI gates.
3. `scripts/init_mlflow_registry.py` and `/health` + `/ready` + `/api/v1/predict` as container smoke-test targets.
