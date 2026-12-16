"""Deterministic idempotent MLflow Model Registry initialization script for Docker."""

from __future__ import annotations

import logging
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from ml_platform.config.settings import EnvSettings, load_training_config
from ml_platform.training.train import run_training

DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("ml_platform.init_registry")


def wait_for_mlflow(tracking_uri: str, timeout_seconds: int = 120) -> None:
    """Poll MLflow HTTP server /health endpoint until reachable or timeout."""
    if not tracking_uri.startswith(("http://", "https://")):
        return

    health_url = f"{tracking_uri.rstrip('/')}/health"
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=3) as response:
                if response.status == 200:
                    logger.info("MLflow tracking server is reachable at %s", tracking_uri)
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(2)
    raise TimeoutError(
        f"MLflow tracking server at '{tracking_uri}' did not become reachable within "
        f"{timeout_seconds}s."
    )


def model_alias_exists(tracking_uri: str, model_name: str, alias: str) -> bool:
    """Return True if registered model and target alias already exist in MLflow."""
    client = MlflowClient(tracking_uri=tracking_uri)
    try:
        mv = client.get_model_version_by_alias(name=model_name, alias=alias)
        logger.info(
            "Found existing registered model '%s@%s' (version=%s).",
            model_name,
            alias,
            mv.version,
        )
        return True
    except MlflowException:
        return False


def ensure_dataset_present(dataset_path: Path, url: str = DATASET_URL) -> Path:
    """Ensure the IBM Telco Customer Churn CSV exists locally before training."""
    if dataset_path.is_file() and dataset_path.stat().st_size > 0:
        return dataset_path

    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dataset_path.with_suffix(".csv.tmp")
    logger.info("Downloading Telco Customer Churn dataset to %s", dataset_path)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "MLForge-DockerInit/0.4"},
    )
    with urllib.request.urlopen(request, timeout=60) as response, tmp_path.open("wb") as out_file:
        out_file.write(response.read())
    tmp_path.replace(dataset_path)
    return dataset_path


def initialize_registry(
    config_path: Path = Path("configs/training/default.yaml"),
    timeout_seconds: int = 120,
) -> bool:
    """Initialize MLflow registry idempotently with the Phase 1/2 @approved model.

    Returns True if a new training/registration run was executed, False if already present.
    """
    env_settings = EnvSettings()
    resolved_cfg_path = config_path if config_path.is_file() else None
    config = load_training_config(config_path=resolved_cfg_path, env_settings=env_settings)

    tracking_uri = config.mlflow.tracking_uri
    if env_settings.mlflow_tracking_uri is None:
        standard_uri = os.getenv("MLFLOW_TRACKING_URI")
        if standard_uri:
            tracking_uri = standard_uri
            config = config.model_copy(
                update={"mlflow": config.mlflow.model_copy(update={"tracking_uri": tracking_uri})}
            )

    model_name = env_settings.serving_model_name or config.mlflow.registered_model_name
    model_alias = env_settings.serving_model_alias or "approved"

    if model_name != config.mlflow.registered_model_name:
        config = config.model_copy(
            update={
                "mlflow": config.mlflow.model_copy(update={"registered_model_name": model_name})
            }
        )

    wait_for_mlflow(tracking_uri=tracking_uri, timeout_seconds=timeout_seconds)

    if model_alias_exists(tracking_uri=tracking_uri, model_name=model_name, alias=model_alias):
        logger.info(
            "Skipping initialization; '%s@%s' is already registered.", model_name, model_alias
        )
        return False

    ensure_dataset_present(config.dataset_path)
    logger.info(
        "Model '%s@%s' not found; executing Phase 1/2 deterministic training against %s",
        model_name,
        model_alias,
        tracking_uri,
    )
    result = run_training(config)
    if result.mlflow_outcome is None or model_alias not in result.mlflow_outcome.aliases_assigned:
        raise RuntimeError(
            f"Initialization training did not produce required alias '{model_alias}' for '{model_name}'."
        )
    logger.info(
        "Initialized '%s@%s' (version=%s, selected_model=%s).",
        model_name,
        model_alias,
        result.mlflow_outcome.model_version,
        result.selected_model_name,
    )
    return True


def main() -> None:
    initialize_registry()


if __name__ == "__main__":
    main()
