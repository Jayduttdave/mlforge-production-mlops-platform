# Docker & Local Production Environment (`docs/DOCKER.md`)

This document specifies the Phase 4 multi-container Docker architecture for **MLForge**, running **PostgreSQL**, **MLflow Tracking/Registry**, idempotent model initialization, and the **FastAPI** serving container on an isolated Compose network.

---

## 1. Architecture

```text
                       Docker Compose (mlforge-net)
   ┌────────────────────┬────────────────────┬────────────────────┐
   ▼                    ▼                    ▼                    ▼
postgres             mlflow             mlflow-init              api
(PostgreSQL 16)   (MLflow Server)    (One-Shot Bootstrap)   (FastAPI / Uvicorn)
   │                    │                    │                    │
   ▼                    ▼                    └─ trains/registers ─┘
[postgres-data]   [mlflow-artifacts]            @approved vN
```

- **Local Development (Phase 2/3 non-Docker):** Continues using `sqlite:///mlflow.db` and `./mlartifacts`.
- **Docker Production-Like Stack (Phase 4):** Uses **PostgreSQL** as MLflow's backend/registry store and the `mlflow-artifacts` named volume served over HTTP (`--serve-artifacts`). Zero SQLite is used inside Docker.

---

## 2. Dockerfile (Multi-Stage API Image)

`Dockerfile` defines two stages on `python:3.12-slim`:
1. **`builder` stage:** Uses `uv` (`--frozen --no-dev`) to install locked runtime dependencies from `pyproject.toml` and `uv.lock`, then installs `ml_platform` non-editably into `/app/.venv`. Dev/test tools (`pytest`, `ruff`, `mypy`, `httpx`) are excluded.
2. **`runtime` stage:** Installs only `libgomp1` (required at runtime by XGBoost/OpenMP), creates non-root user `appuser` (UID `1001`), copies `/app/.venv`, `configs/`, and `scripts/` owned by `appuser`, sets `USER appuser`, exposes `8000`, configures a `/health` `HEALTHCHECK`, and runs:
   ```text
   uvicorn ml_platform.serving.app:app --host 0.0.0.0 --port 8000
   ```

`.dockerignore` excludes `.git`, `.venv`, `.env`, caches, `mlflow.db*`, `mlruns`, `mlartifacts`, `artifacts`, `data/raw`, `tests`, and `docs`.

---

## 3. Compose Services

| Service | Image / Build | Purpose | Dependency / Condition |
| :--- | :--- | :--- | :--- |
| `postgres` | `postgres:16-alpine` | Relational metadata & MLflow Model Registry store | Starts first; `pg_isready` healthcheck |
| `mlflow` | `docker/mlflow.Dockerfile` | MLflow Tracking & Registry Server (`mlflow==2.22.5`, `psycopg2-binary`) | `postgres` -> `service_healthy` |
| `mlflow-init` | `Dockerfile` | One-shot idempotent bootstrap (`scripts/init_mlflow_registry.py`) | `mlflow` -> `service_healthy` |
| `api` | `Dockerfile` | FastAPI inference server (`appuser`, port `8000`) | `mlflow` -> `service_healthy`, `mlflow-init` -> `service_completed_successfully` |

---

## 4. Networking

All services attach to the isolated bridge network `mlforge-net` and communicate strictly by Compose service hostname:
- `mlflow -> postgres:5432`
- `mlflow-init -> http://mlflow:5000`
- `api -> http://mlflow:5000`

`localhost` is never used for inter-container communication.

---

## 5. PostgreSQL Backend Store

- Image: `postgres:16-alpine`
- Volume: `postgres-data:/var/lib/postgresql/data`
- Connection string supplied to MLflow via environment substitution:
  `postgresql://${POSTGRES_USER:-mlflow}:${POSTGRES_PASSWORD:-mlflow_dev_password}@postgres:5432/${POSTGRES_DB:-mlflow}`
- **Security Note:** Default dev password values in `docker-compose.yml` / `.env.example` are for local Docker evaluation only; production deployments must supply strong secrets outside Git.

---

## 6. MLflow Server

- Built via `docker/mlflow.Dockerfile` (`mlflow==2.22.5`, `sqlalchemy>=2.0.0,<2.1.0`, `psycopg2-binary`).
- Runs `mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri postgresql://... --serve-artifacts --artifacts-destination /mlflow/artifacts`.
- Accessible on host at `http://localhost:5000`.

---

## 7. Artifact Storage

- Named volume `mlflow-artifacts` mounts at `/mlflow/artifacts` inside `mlflow`.
- Because `--serve-artifacts` is enabled, `mlflow-init` and `api` upload and download model artifacts over HTTP (`mlflow-artifacts:/...`) without needing shared host mounts.
- Artifacts survive container restarts (`docker compose down && docker compose up -d`).

---

## 8. Model Initialization (`scripts/init_mlflow_registry.py`)

On a fresh PostgreSQL volume, `mlflow-init` runs `scripts/init_mlflow_registry.py`:
1. Polls `http://mlflow:5000/health` until reachable.
2. Checks `MlflowClient.get_model_version_by_alias("MLForge-Churn-Model", "approved")`.
3. If already present (e.g., after restart), exits `0` immediately without retraining.
4. If absent, acquires the Telco Customer Churn CSV and executes `run_training(config)` against `http://mlflow:5000`, preserving Phase 1/2 determinism (`seed=42`, Logistic Regression selection, validation gates, `@candidate` + `@approved` aliases, and no auto-promotion to `@production`).

---

## 9. Environment Variables

Documented in `.env.example`:
- `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_PORT`
- `MLFLOW_PORT`, `MLFLOW_TRACKING_URI`
- `API_PORT`, `MLFORGE_SERVING_HOST`, `MLFORGE_SERVING_PORT`, `MLFORGE_SERVING_MODEL_NAME`, `MLFORGE_SERVING_MODEL_ALIAS`, `MLFORGE_SERVING_MAX_BATCH_SIZE`

---

## 10. Build & Startup Instructions

```bash
# Validate Compose configuration
docker compose config

# Build API and MLflow images
docker compose build

# Start full stack (Postgres -> MLflow -> Init -> API)
docker compose up -d

# Inspect service health
docker compose ps
```

---

## 11. Healthchecks

- **PostgreSQL:** `pg_isready -U ${POSTGRES_USER:-mlflow} -d ${POSTGRES_DB:-mlflow}`
- **MLflow:** HTTP GET `http://127.0.0.1:5000/health`
- **API:** HTTP GET `http://127.0.0.1:8000/health` (liveness), plus `GET /ready` for readiness once the `@approved` model is loaded.

---

## 12. API Testing Against Docker

- Root: `curl http://localhost:8000/`
- Liveness: `curl http://localhost:8000/health`
- Readiness: `curl http://localhost:8000/ready`
- Model Info: `curl http://localhost:8000/api/v1/model/info`
- Swagger UI: `http://localhost:8000/docs`
- MLflow UI: `http://localhost:5000`
- Single Predict: `POST http://localhost:8000/api/v1/predict` with the 19 predictive Telco features.

---

## 13. Persistence, Shutdown & Restart

```bash
# Stop containers while preserving named volumes (postgres-data, mlflow-artifacts)
docker compose down

# Restart stack; mlflow-init detects existing @approved model and skips retraining
docker compose up -d
```

*(Only use `docker compose down -v` when intentionally wiping local volumes for a clean slate.)*

---

## 14. Troubleshooting

- **Docker daemon unreachable (`open //./pipe/docker_engine`):** Start Docker Desktop and ensure sufficient disk space is available for WSL2 images (`>= 4 GB` recommended).
- **`/ready` returns `503 MODEL_NOT_READY`:** Check `docker compose logs mlflow-init` and `docker compose logs api` to confirm MLflow and the `@approved` model initialized cleanly.
- **Port conflict on `5000`, `5432`, or `8000`:** Override `MLFLOW_PORT`, `POSTGRES_PORT`, or `API_PORT` in `.env`.
