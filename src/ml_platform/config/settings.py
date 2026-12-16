"""Typed configuration models and environment settings for Phase 1."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class EnvSettings(BaseSettings):
    """Environment-level overrides loaded from process env or .env."""

    model_config = SettingsConfigDict(
        env_prefix="MLFORGE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    seed: int = Field(default=42, ge=0)
    dataset_path: Path = Field(default=Path("data/raw/telco_customer_churn.csv"))
    output_dir: Path = Field(default=Path("artifacts"))
    log_level: str = Field(default="INFO")
    mlflow_enabled: bool | None = Field(default=None)
    mlflow_tracking_uri: str | None = Field(default=None)
    mlflow_artifact_location: str | None = Field(default=None)
    mlflow_experiment_name: str | None = Field(default=None)
    mlflow_registered_model_name: str | None = Field(default=None)
    serving_host: str | None = Field(default=None)
    serving_port: int | None = Field(default=None, ge=1, le=65535)
    serving_model_name: str | None = Field(default=None)
    serving_model_alias: str | None = Field(default=None)
    serving_max_batch_size: int | None = Field(default=None, ge=1, le=10000)
    max_batch_size: int | None = Field(default=None, ge=1, le=10000)
    max_request_bytes: int | None = Field(default=None, ge=1024, le=52428800)
    request_timeout_seconds: float | None = Field(default=None, gt=0.1, le=300.0)
    model_load_timeout_seconds: float | None = Field(default=None, gt=0.5, le=300.0)
    monitoring_timeout_seconds: float | None = Field(default=None, gt=0.1, le=60.0)
    rate_limit_enabled: bool | None = Field(default=None)
    rate_limit_requests: int | None = Field(default=None, ge=1, le=100000)
    rate_limit_window_seconds: int | None = Field(default=None, ge=1, le=86400)
    api_auth_enabled: bool | None = Field(default=None)
    api_key: str | None = Field(default=None, repr=False)
    monitoring_enabled: bool | None = Field(default=None)
    monitoring_baseline_path: Path | None = Field(default=None)
    monitoring_db_path: Path | None = Field(default=None)
    monitoring_window_size: int | None = Field(default=None, ge=10, le=50000)
    monitoring_min_samples: int | None = Field(default=None, ge=5, le=5000)
    monitoring_numerical_threshold: float | None = Field(default=None, gt=0.0)
    monitoring_categorical_threshold: float | None = Field(default=None, gt=0.0)
    monitoring_prediction_threshold: float | None = Field(default=None, gt=0.0)


class SplitConfig(BaseModel):
    """Configuration for deterministic stratified development/test splitting and CV."""

    model_config = ConfigDict(extra="forbid")

    test_size: float = Field(default=0.2, gt=0.0, lt=0.5)
    cv_folds: int = Field(default=5, ge=2, le=20)
    stratify: bool = Field(default=True)


class ValidationConfig(BaseModel):
    """Dataset validation thresholds."""

    model_config = ConfigDict(extra="forbid")

    min_rows: int = Field(default=100, ge=1)
    max_missing_fraction_per_column: float = Field(default=0.30, ge=0.0, le=1.0)
    fail_on_warnings: bool = Field(default=False)


class FeatureConfig(BaseModel):
    """Declarative schema and feature engineering configuration."""

    model_config = ConfigDict(extra="forbid")

    target_column: str = Field(default="Churn")
    positive_label: str | int = Field(default="Yes")
    negative_label: str | int = Field(default="No")
    identifier_columns: list[str] = Field(default_factory=lambda: ["customerID"])
    excluded_columns: list[str] = Field(default_factory=list)
    numeric_columns: list[str] = Field(
        default_factory=lambda: ["tenure", "MonthlyCharges", "TotalCharges"]
    )
    categorical_columns: list[str] = Field(
        default_factory=lambda: [
            "gender",
            "SeniorCitizen",
            "Partner",
            "Dependents",
            "PhoneService",
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
            "Contract",
            "PaperlessBilling",
            "PaymentMethod",
        ]
    )


class CandidateHyperparamsConfig(BaseModel):
    """Centralized candidate model hyperparameters."""

    model_config = ConfigDict(extra="forbid")

    logistic_regression: dict[str, Any] = Field(
        default_factory=lambda: {
            "alpha": 1.0,
            "max_iter": 1000,
            "class_weight": "balanced",
        }
    )
    random_forest: dict[str, Any] = Field(
        default_factory=lambda: {
            "n_estimators": 300,
            "max_depth": 10,
            "min_samples_leaf": 5,
            "class_weight": "balanced",
            "n_jobs": 1,
        }
    )
    gradient_boosting: dict[str, Any] = Field(
        default_factory=lambda: {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 3,
            "subsample": 0.8,
        }
    )
    xgboost: dict[str, Any] = Field(
        default_factory=lambda: {
            "n_estimators": 250,
            "learning_rate": 0.05,
            "max_depth": 4,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "eval_metric": "aucpr",
            "n_jobs": 1,
        }
    )


class SelectionConfig(BaseModel):
    """Model comparison and tie-breaking selection configuration."""

    model_config = ConfigDict(extra="forbid")

    primary_metric: str = Field(default="pr_auc")
    secondary_metric: str = Field(default="recall")
    tie_tolerance: float = Field(default=0.005, ge=0.0, le=0.1)
    min_recall_floor: float = Field(default=0.50, ge=0.0, le=1.0)
    decision_threshold: float = Field(default=0.50, gt=0.0, lt=1.0)


class MlflowConfig(BaseModel):
    """MLflow experiment tracking and Model Registry configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True)
    tracking_uri: str = Field(default="sqlite:///mlflow.db")
    artifact_location: str | None = Field(default="mlartifacts")
    experiment_name: str = Field(default="MLForge-Churn")
    registered_model_name: str = Field(default="MLForge-Churn-Model")
    project_version: str = Field(default="0.2.0")
    promote_to_production: bool = Field(default=False)


class ServingConfig(BaseModel):
    """Configuration for FastAPI production model serving and Phase 8 hardening."""

    model_config = ConfigDict(extra="forbid")

    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000, ge=1, le=65535)
    model_name: str = Field(default="MLForge-Churn-Model")
    model_alias: str = Field(default="approved")
    max_batch_size: int = Field(default=100, ge=1, le=10000)
    decision_threshold: float = Field(default=0.50, gt=0.0, lt=1.0)
    max_request_bytes: int = Field(default=1048576, ge=1024, le=52428800)
    request_timeout_seconds: float = Field(default=30.0, gt=0.1, le=300.0)
    model_load_timeout_seconds: float = Field(default=30.0, gt=0.5, le=300.0)
    monitoring_timeout_seconds: float = Field(default=5.0, gt=0.1, le=60.0)
    rate_limit_enabled: bool = Field(default=True)
    rate_limit_requests: int = Field(default=120, ge=1, le=100000)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=86400)
    api_auth_enabled: bool = Field(default=False)


class AlertThresholdsConfig(BaseModel):
    """Centralized Prometheus alert thresholds aligned with monitoring/prometheus/alerts.yml."""

    model_config = ConfigDict(extra="forbid")

    high_error_rate_threshold: float = Field(default=0.05, gt=0.0, le=1.0)
    high_latency_p95_seconds: float = Field(default=1.0, gt=0.0, le=60.0)
    high_prediction_failure_rate_threshold: float = Field(default=0.05, gt=0.0, le=1.0)
    significant_drift_status_code: int = Field(default=2, ge=1, le=2)


class MonitoringConfig(BaseModel):
    """Configuration for prediction monitoring, baselines, and PSI drift detection."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=True)
    baseline_path: Path = Field(default=Path("artifacts/monitoring/reference_baseline.json"))
    db_path: Path = Field(default=Path("artifacts/monitoring/monitoring.db"))
    window_size: int = Field(default=500, ge=10, le=50000)
    min_samples_for_drift: int = Field(default=30, ge=5, le=5000)
    moderate_drift_threshold: float = Field(default=0.10, gt=0.0)
    numerical_drift_threshold: float = Field(default=0.20, gt=0.0)
    categorical_drift_threshold: float = Field(default=0.20, gt=0.0)
    prediction_drift_threshold: float = Field(default=0.20, gt=0.0)
    max_records: int = Field(default=5000, ge=100, le=100000)
    psi_bins: int = Field(default=10, ge=2, le=50)
    alerts: AlertThresholdsConfig = Field(default_factory=AlertThresholdsConfig)

    @field_validator("baseline_path", "db_path", mode="before")
    @classmethod
    def _coerce_monitoring_path(cls, value: str | Path) -> Path:
        raw_str = str(value)
        if "\x00" in raw_str:
            raise ValueError("Monitoring path must not contain null bytes.")
        coerced = Path(value)
        if ".." in coerced.parts:
            raise ValueError("Monitoring path must not contain traversal segments ('..').")
        return coerced


class TrainingConfig(BaseModel):
    """Top-level configuration for a deterministic Phase 1/2/3/7 platform config."""

    model_config = ConfigDict(extra="forbid")

    seed: int = Field(default=42, ge=0)
    dataset_path: Path = Field(default=Path("data/raw/telco_customer_churn.csv"))
    output_dir: Path = Field(default=Path("artifacts"))
    split: SplitConfig = Field(default_factory=SplitConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    models: CandidateHyperparamsConfig = Field(default_factory=CandidateHyperparamsConfig)
    selection: SelectionConfig = Field(default_factory=SelectionConfig)
    mlflow: MlflowConfig = Field(default_factory=MlflowConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)

    @field_validator("dataset_path", "output_dir", mode="before")
    @classmethod
    def _coerce_path(cls, value: str | Path) -> Path:
        return Path(value)


def load_training_config(
    config_path: Path | None = None,
    env_settings: EnvSettings | None = None,
) -> TrainingConfig:
    """Load training configuration from YAML and apply optional env overrides."""
    raw_data: dict[str, Any] = {}
    if config_path is not None:
        if not config_path.is_file():
            raise FileNotFoundError(f"Training config file not found: {config_path}")
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if loaded is not None:
            if not isinstance(loaded, dict):
                raise ValueError(f"Config YAML must be a mapping, got {type(loaded).__name__}.")
            raw_data = loaded

    if env_settings is not None:
        raw_data.setdefault("seed", env_settings.seed)
        raw_data.setdefault("dataset_path", env_settings.dataset_path)
        raw_data.setdefault("output_dir", env_settings.output_dir)

        mlflow_section = dict(raw_data.get("mlflow") or {})
        if env_settings.mlflow_enabled is not None:
            mlflow_section["enabled"] = env_settings.mlflow_enabled
        if env_settings.mlflow_tracking_uri is not None:
            mlflow_section["tracking_uri"] = env_settings.mlflow_tracking_uri
        if env_settings.mlflow_artifact_location is not None:
            mlflow_section["artifact_location"] = env_settings.mlflow_artifact_location
        if env_settings.mlflow_experiment_name is not None:
            mlflow_section["experiment_name"] = env_settings.mlflow_experiment_name
        if env_settings.mlflow_registered_model_name is not None:
            mlflow_section["registered_model_name"] = env_settings.mlflow_registered_model_name
        if mlflow_section:
            raw_data["mlflow"] = mlflow_section

        serving_section = dict(raw_data.get("serving") or {})
        if env_settings.serving_host is not None:
            serving_section["host"] = env_settings.serving_host
        if env_settings.serving_port is not None:
            serving_section["port"] = env_settings.serving_port
        if env_settings.serving_model_name is not None:
            serving_section["model_name"] = env_settings.serving_model_name
        if env_settings.serving_model_alias is not None:
            serving_section["model_alias"] = env_settings.serving_model_alias
        if env_settings.serving_max_batch_size is not None:
            serving_section["max_batch_size"] = env_settings.serving_max_batch_size
        elif env_settings.max_batch_size is not None:
            serving_section["max_batch_size"] = env_settings.max_batch_size
        if env_settings.max_request_bytes is not None:
            serving_section["max_request_bytes"] = env_settings.max_request_bytes
        if env_settings.request_timeout_seconds is not None:
            serving_section["request_timeout_seconds"] = env_settings.request_timeout_seconds
        if env_settings.model_load_timeout_seconds is not None:
            serving_section["model_load_timeout_seconds"] = env_settings.model_load_timeout_seconds
        if env_settings.monitoring_timeout_seconds is not None:
            serving_section["monitoring_timeout_seconds"] = env_settings.monitoring_timeout_seconds
        if env_settings.rate_limit_enabled is not None:
            serving_section["rate_limit_enabled"] = env_settings.rate_limit_enabled
        if env_settings.rate_limit_requests is not None:
            serving_section["rate_limit_requests"] = env_settings.rate_limit_requests
        if env_settings.rate_limit_window_seconds is not None:
            serving_section["rate_limit_window_seconds"] = env_settings.rate_limit_window_seconds
        if env_settings.api_auth_enabled is not None:
            serving_section["api_auth_enabled"] = env_settings.api_auth_enabled
        if serving_section:
            raw_data["serving"] = serving_section

        monitoring_section = dict(raw_data.get("monitoring") or {})
        if env_settings.monitoring_enabled is not None:
            monitoring_section["enabled"] = env_settings.monitoring_enabled
        if env_settings.monitoring_baseline_path is not None:
            monitoring_section["baseline_path"] = env_settings.monitoring_baseline_path
        if env_settings.monitoring_db_path is not None:
            monitoring_section["db_path"] = env_settings.monitoring_db_path
        if env_settings.monitoring_window_size is not None:
            monitoring_section["window_size"] = env_settings.monitoring_window_size
        if env_settings.monitoring_min_samples is not None:
            monitoring_section["min_samples_for_drift"] = env_settings.monitoring_min_samples
        if env_settings.monitoring_numerical_threshold is not None:
            monitoring_section["numerical_drift_threshold"] = (
                env_settings.monitoring_numerical_threshold
            )
        if env_settings.monitoring_categorical_threshold is not None:
            monitoring_section["categorical_drift_threshold"] = (
                env_settings.monitoring_categorical_threshold
            )
        if env_settings.monitoring_prediction_threshold is not None:
            monitoring_section["prediction_drift_threshold"] = (
                env_settings.monitoring_prediction_threshold
            )
        if monitoring_section:
            raw_data["monitoring"] = monitoring_section

    return TrainingConfig.model_validate(raw_data)
