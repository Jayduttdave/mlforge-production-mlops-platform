"""Serving configuration loader combining YAML defaults and environment overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from ml_platform.config.settings import (
    EnvSettings,
    MonitoringConfig,
    ServingConfig,
    load_training_config,
)

DEFAULT_CONFIG_PATH = Path("configs/training/default.yaml")


@dataclass(frozen=True)
class ServingRuntimeConfig:
    """Resolved runtime configuration for the FastAPI serving application."""

    host: str
    port: int
    model_name: str
    model_alias: str
    max_batch_size: int
    decision_threshold: float
    tracking_uri: str
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)
    max_request_bytes: int = 1048576
    request_timeout_seconds: float = 30.0
    model_load_timeout_seconds: float = 30.0
    monitoring_timeout_seconds: float = 5.0
    rate_limit_enabled: bool = True
    rate_limit_requests: int = 120
    rate_limit_window_seconds: int = 60
    api_auth_enabled: bool = False
    api_key: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.api_auth_enabled and (not self.api_key or not self.api_key.strip()):
            raise ValueError(
                "API authentication is enabled (MLFORGE_API_AUTH_ENABLED=true) "
                "but MLFORGE_API_KEY is missing or empty."
            )


def load_serving_runtime_config(
    config_path: Path | None = DEFAULT_CONFIG_PATH,
) -> ServingRuntimeConfig:
    """Resolve serving + MLflow + monitoring + security settings without exposing secrets."""
    env_settings = EnvSettings()
    resolved_path = config_path if (config_path is not None and config_path.is_file()) else None
    full_cfg = load_training_config(config_path=resolved_path, env_settings=env_settings)

    # Allow standard MLFLOW_TRACKING_URI when MLFORGE_MLFLOW_TRACKING_URI was not explicitly set
    tracking_uri = full_cfg.mlflow.tracking_uri
    if env_settings.mlflow_tracking_uri is None:
        standard_uri = os.getenv("MLFLOW_TRACKING_URI")
        if standard_uri:
            tracking_uri = standard_uri

    serving_cfg: ServingConfig = full_cfg.serving
    return ServingRuntimeConfig(
        host=serving_cfg.host,
        port=serving_cfg.port,
        model_name=serving_cfg.model_name,
        model_alias=serving_cfg.model_alias,
        max_batch_size=serving_cfg.max_batch_size,
        decision_threshold=serving_cfg.decision_threshold,
        tracking_uri=tracking_uri,
        monitoring=full_cfg.monitoring,
        max_request_bytes=serving_cfg.max_request_bytes,
        request_timeout_seconds=serving_cfg.request_timeout_seconds,
        model_load_timeout_seconds=serving_cfg.model_load_timeout_seconds,
        monitoring_timeout_seconds=serving_cfg.monitoring_timeout_seconds,
        rate_limit_enabled=serving_cfg.rate_limit_enabled,
        rate_limit_requests=serving_cfg.rate_limit_requests,
        rate_limit_window_seconds=serving_cfg.rate_limit_window_seconds,
        api_auth_enabled=serving_cfg.api_auth_enabled,
        api_key=env_settings.api_key,
    )
