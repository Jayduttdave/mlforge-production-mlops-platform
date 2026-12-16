"""Unit tests validating Phase 4 Dockerfile, .dockerignore, Compose, and init script."""

from __future__ import annotations

from pathlib import Path

import yaml


def test_dockerfile_is_multistage_non_root_and_uses_uvicorn() -> None:
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.12-slim AS builder" in dockerfile
    assert "FROM python:3.12-slim AS runtime" in dockerfile
    assert "--no-dev" in dockerfile
    assert "USER appuser" in dockerfile
    assert "EXPOSE 8000" in dockerfile
    assert (
        'CMD ["uvicorn", "ml_platform.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]'
        in dockerfile
    )
    assert "/health" in dockerfile


def test_dockerignore_excludes_secrets_caches_and_local_sqlite() -> None:
    dockerignore = Path(".dockerignore").read_text(encoding="utf-8")
    for entry in (".venv", ".env", "mlflow.db", "mlruns", "mlartifacts", "tests", "data/raw"):
        assert entry in dockerignore


def test_docker_compose_structure_networking_and_healthchecks() -> None:
    compose = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]

    assert {"postgres", "mlflow", "mlflow-init", "api"}.issubset(services.keys())

    # PostgreSQL healthcheck & volume
    pg = services["postgres"]
    assert "pg_isready" in " ".join(pg["healthcheck"]["test"])
    assert "postgres-data:/var/lib/postgresql/data" in pg["volumes"]

    # MLflow uses PostgreSQL (never SQLite), serves artifacts on persistent volume, depends on postgres
    mlflow_svc = services["mlflow"]
    assert mlflow_svc["depends_on"]["postgres"]["condition"] == "service_healthy"
    cmd_str = " ".join(str(part) for part in mlflow_svc["command"])
    assert "postgresql://" in cmd_str
    assert "sqlite" not in cmd_str.lower()
    assert "--serve-artifacts" in cmd_str
    assert "mlflow-artifacts:/mlflow/artifacts" in mlflow_svc["volumes"]
    assert "/health" in " ".join(mlflow_svc["healthcheck"]["test"])

    # API depends on healthy mlflow and completed mlflow-init, uses service hostname & /health
    api = services["api"]
    assert api["depends_on"]["mlflow"]["condition"] == "service_healthy"
    assert api["depends_on"]["mlflow-init"]["condition"] == "service_completed_successfully"
    assert api["environment"]["MLFLOW_TRACKING_URI"] == "http://mlflow:5000"
    assert "/health" in " ".join(api["healthcheck"]["test"])
    assert "mlforge-net" in api["networks"]

    # Named persistent volumes exist
    assert {"postgres-data", "mlflow-artifacts"}.issubset(compose["volumes"].keys())


def test_env_example_documents_docker_variables() -> None:
    env_example = Path(".env.example").read_text(encoding="utf-8")
    for var in (
        "POSTGRES_DB",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "MLFLOW_TRACKING_URI",
        "MLFORGE_SERVING_MODEL_NAME",
        "MLFORGE_SERVING_MODEL_ALIAS",
    ):
        assert var in env_example
