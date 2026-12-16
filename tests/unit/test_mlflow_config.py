"""Unit tests for Phase 2 MLflow configuration loading and overrides."""

from __future__ import annotations

from pathlib import Path

import pytest

from ml_platform.config.settings import EnvSettings, load_training_config


def test_default_yaml_contains_mlflow_config() -> None:
    cfg = load_training_config(Path("configs/training/default.yaml"))
    assert cfg.mlflow.enabled is True
    assert cfg.mlflow.tracking_uri == "sqlite:///mlflow.db"
    assert cfg.mlflow.experiment_name == "MLForge-Churn"
    assert cfg.mlflow.registered_model_name == "MLForge-Churn-Model"
    assert cfg.mlflow.promote_to_production is False


def test_env_overrides_mlflow_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFORGE_MLFLOW_ENABLED", "false")
    monkeypatch.setenv("MLFORGE_MLFLOW_TRACKING_URI", "sqlite:///custom.db")
    monkeypatch.setenv("MLFORGE_MLFLOW_EXPERIMENT_NAME", "Custom-Exp")
    monkeypatch.setenv("MLFORGE_MLFLOW_REGISTERED_MODEL_NAME", "Custom-Model")

    env = EnvSettings(_env_file=None)
    cfg = load_training_config(Path("configs/training/default.yaml"), env_settings=env)

    assert cfg.mlflow.enabled is False
    assert cfg.mlflow.tracking_uri == "sqlite:///custom.db"
    assert cfg.mlflow.experiment_name == "Custom-Exp"
    assert cfg.mlflow.registered_model_name == "Custom-Model"
