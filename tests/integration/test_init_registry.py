"""Integration test verifying idempotent MLflow registry initialization script."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest


def _load_init_module() -> ModuleType:
    script_path = Path("scripts/init_mlflow_registry.py").resolve()
    spec = importlib.util.spec_from_file_location("init_mlflow_registry", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_initialize_registry_is_idempotent(
    tmp_path: Path,
    synthetic_churn_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    init_mod = _load_init_module()
    dataset_path = tmp_path / "telco.csv"
    synthetic_churn_df.to_csv(dataset_path, index=False)

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow_init.db').as_posix()}"
    monkeypatch.setenv("MLFORGE_DATASET_PATH", str(dataset_path))
    monkeypatch.setenv("MLFORGE_OUTPUT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("MLFORGE_MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.setenv("MLFORGE_MLFLOW_ARTIFACT_LOCATION", str(tmp_path / "mlartifacts"))
    monkeypatch.setenv("MLFORGE_MLFLOW_EXPERIMENT_NAME", "MLForge-Init-Test")
    monkeypatch.setenv("MLFORGE_MLFLOW_REGISTERED_MODEL_NAME", "MLForge-Churn-Model-Init")
    monkeypatch.setenv("MLFORGE_SERVING_MODEL_NAME", "MLForge-Churn-Model-Init")
    monkeypatch.setenv("MLFORGE_SERVING_MODEL_ALIAS", "approved")

    first_run = init_mod.initialize_registry(config_path=tmp_path / "no_yaml.yaml")
    second_run = init_mod.initialize_registry(config_path=tmp_path / "no_yaml.yaml")

    assert first_run is True
    assert second_run is False
