"""FastAPI router serving the MLForge Control Center UI and read-only runtime context."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import FileResponse, HTMLResponse
from mlflow.tracking import MlflowClient

from ml_platform import __version__
from ml_platform.monitoring.baseline import load_reference_baseline
from ml_platform.serving.config import ServingRuntimeConfig

logger = logging.getLogger("ml_platform.serving.dashboard")

STATIC_DIR = Path(__file__).resolve().parent / "static"

ALLOWED_ASSETS: dict[str, str] = {
    "styles.css": "text/css; charset=utf-8",
    "api_client.js": "application/javascript; charset=utf-8",
    "components.js": "application/javascript; charset=utf-8",
    "app.js": "application/javascript; charset=utf-8",
}


def _detect_environment(config: ServingRuntimeConfig) -> str:
    explicit = os.getenv("MLFORGE_ENVIRONMENT", "").strip().upper()
    if explicit in {"LOCAL", "DOCKER", "AWS"}:
        return explicit
    if os.getenv("AWS_EXECUTION_ENV") or Path("/opt/mlforge").exists():
        return "AWS"
    if Path("/.dockerenv").exists() or "://mlflow:" in config.tracking_uri:
        return "DOCKER"
    return "LOCAL"


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _inspect_registry_aliases(config: ServingRuntimeConfig) -> dict[str, Any]:
    """Query configured MLflow registry for current aliases without inventing state."""
    aliases_info: dict[str, str | None] = {
        "candidate": None,
        "approved": None,
        "production": None,
    }
    try:
        client = MlflowClient(tracking_uri=config.tracking_uri)
        for alias in tuple(aliases_info.keys()):
            try:
                mv = client.get_model_version_by_alias(name=config.model_name, alias=alias)
                aliases_info[alias] = str(mv.version)
            except Exception:
                aliases_info[alias] = None
        return {"reachable": True, "aliases": aliases_info}
    except Exception:
        return {"reachable": False, "aliases": aliases_info}


def create_dashboard_router() -> APIRouter:
    """Create the Control Center UI and non-sensitive metadata router."""
    router = APIRouter(tags=["Control Center"])

    @router.get(
        "/dashboard",
        response_class=HTMLResponse,
        include_in_schema=False,
    )
    def dashboard_index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Dashboard entrypoint not found.",
            )
        return FileResponse(path=index_path, media_type="text/html; charset=utf-8")

    @router.get(
        "/dashboard/assets/{asset_name}",
        include_in_schema=False,
    )
    def dashboard_asset(asset_name: str) -> FileResponse:
        media_type = ALLOWED_ASSETS.get(asset_name)
        if media_type is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Dashboard asset not found.",
            )
        asset_path = STATIC_DIR / asset_name
        if not asset_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Dashboard asset file missing.",
            )
        return FileResponse(path=asset_path, media_type=media_type)

    @router.get(
        "/dashboard/api/context",
        summary="Non-sensitive Control Center platform context",
    )
    def dashboard_context(request: Request) -> dict[str, Any]:
        cfg: ServingRuntimeConfig = request.app.state.config
        env = _detect_environment(cfg)

        final_metrics = _read_json_if_exists(Path("artifacts/metrics/final_metrics.json"))
        model_comparison = _read_json_if_exists(Path("artifacts/metrics/model_comparison.json"))

        baseline_meta: dict[str, Any] = {"available": False}
        if cfg.monitoring.baseline_path.is_file():
            try:
                loaded_baseline = load_reference_baseline(cfg.monitoring.baseline_path)
                baseline_meta = {
                    "available": True,
                    "dataset_sha256": loaded_baseline.dataset_sha256,
                    "model_name": loaded_baseline.model_name,
                    "model_version": loaded_baseline.model_version,
                    "row_count": loaded_baseline.row_count,
                    "feature_count": len(loaded_baseline.feature_names),
                    "generated_at_utc": loaded_baseline.generated_at_utc,
                    "baseline_positive_rate": loaded_baseline.prediction_baseline.positive_rate,
                }
            except Exception:
                baseline_meta = {"available": False}

        registry_info = _inspect_registry_aliases(cfg)
        prom_present = Path("monitoring/prometheus/prometheus.yml").is_file()
        alerts_present = Path("monitoring/prometheus/alerts.yml").is_file()
        grafana_present = Path("monitoring/grafana/dashboards/mlforge_observability.json").is_file()

        return {
            "service_version": __version__,
            "environment": env,
            "serving": {
                "model_name": cfg.model_name,
                "model_alias": cfg.model_alias,
                "decision_threshold": cfg.decision_threshold,
                "max_batch_size": cfg.max_batch_size,
                "max_request_bytes": cfg.max_request_bytes,
                "request_timeout_seconds": cfg.request_timeout_seconds,
                "model_load_timeout_seconds": cfg.model_load_timeout_seconds,
                "monitoring_timeout_seconds": cfg.monitoring_timeout_seconds,
                "rate_limit_enabled": cfg.rate_limit_enabled,
                "rate_limit_requests": cfg.rate_limit_requests,
                "rate_limit_window_seconds": cfg.rate_limit_window_seconds,
                "api_auth_enabled": cfg.api_auth_enabled,
            },
            "monitoring_config": {
                "enabled": cfg.monitoring.enabled,
                "window_size": cfg.monitoring.window_size,
                "min_samples_for_drift": cfg.monitoring.min_samples_for_drift,
                "moderate_drift_threshold": cfg.monitoring.moderate_drift_threshold,
                "numerical_drift_threshold": cfg.monitoring.numerical_drift_threshold,
                "categorical_drift_threshold": cfg.monitoring.categorical_drift_threshold,
                "prediction_drift_threshold": cfg.monitoring.prediction_drift_threshold,
                "max_records": cfg.monitoring.max_records,
                "alerts": cfg.monitoring.alerts.model_dump(),
            },
            "registry": registry_info,
            "evaluation": {
                "final_metrics": final_metrics,
                "model_comparison": model_comparison,
            },
            "baseline": baseline_meta,
            "infrastructure": {
                "docker_configured": Path("Dockerfile").is_file()
                and Path("docker-compose.yml").is_file(),
                "docker_live": env in {"DOCKER", "AWS"},
                "ci_configured": Path(".github/workflows/ci.yml").is_file(),
                "cd_configured": Path(".github/workflows/deploy.yml").is_file(),
                "aws_configured": Path("infra/terraform/ec2.tf").is_file(),
                "aws_live": env == "AWS",
                "prometheus_configured": prom_present and alerts_present,
                "grafana_configured": grafana_present,
            },
            "verified_checks_baseline": {
                "source": "PHASE_9_COMPLETION_REPORT.md",
                "test_count": 89,
                "coverage_percent": 92,
                "ruff": "PASS",
                "mypy": "PASS",
                "secret_scan": "PASS",
                "compose_config": "PASS",
                "trivy_ci_configured": Path(".github/workflows/ci.yml").is_file(),
                "ml_quality_gate_configured": Path("scripts/ci_ml_quality_gate.py").is_file(),
            },
        }

    return router
