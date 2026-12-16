"""Integration tests for MLflow tracking, model artifacts, signatures, and Model Registry."""

from __future__ import annotations

from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from ml_platform.config.settings import MlflowConfig, TrainingConfig
from ml_platform.data.schema import DatasetSchema, separate_features_and_target
from ml_platform.mlops.tracking import promote_model_alias
from ml_platform.training.train import run_training


def _with_local_mlflow(base_cfg: TrainingConfig, tmp_path: Path) -> TrainingConfig:
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow_test.db').as_posix()}"
    artifact_loc = str(tmp_path / "mlartifacts")
    return base_cfg.model_copy(
        update={
            "mlflow": MlflowConfig(
                enabled=True,
                tracking_uri=tracking_uri,
                artifact_location=artifact_loc,
                experiment_name="MLForge-Churn-Test",
                registered_model_name="MLForge-Churn-Model-Test",
                project_version="0.2.0",
                promote_to_production=False,
            )
        }
    )


def test_mlflow_end_to_end_tracking_registry_and_signature(
    fast_training_config: TrainingConfig,
    tmp_path: Path,
    default_schema: DatasetSchema,
) -> None:
    cfg = _with_local_mlflow(fast_training_config, tmp_path)
    result = run_training(cfg)

    outcome = result.mlflow_outcome
    assert outcome is not None
    assert outcome.validation_report.passed is True
    assert outcome.aliases_assigned == ["candidate", "approved"]
    assert len(outcome.child_run_ids) == 4

    client = MlflowClient(tracking_uri=cfg.mlflow.tracking_uri)
    parent_run = client.get_run(outcome.parent_run_id)

    # Verify dataset & environment params and final test metrics
    assert parent_run.data.params["dataset_sha256"] == result.dataset_fingerprint
    assert parent_run.data.params["random_seed"] == str(cfg.seed)
    assert "mlflow_version" in parent_run.data.params
    assert "scikit_learn_version" in parent_run.data.params
    assert "test_pr_auc" in parent_run.data.metrics
    assert "test_recall" in parent_run.data.metrics
    assert "test_tp" in parent_run.data.metrics
    assert parent_run.data.tags["validation_status"] == "passed"

    # Verify nested child runs have CV metrics
    for model_key, child_id in outcome.child_run_ids.items():
        child_run = client.get_run(child_id)
        assert child_run.data.params["model_type"] == model_key
        assert "cv_pr_auc_mean" in child_run.data.metrics
        assert "cv_recall_mean" in child_run.data.metrics
        assert "cv_roc_auc_mean" in child_run.data.metrics

    # Verify config & comparison artifacts exist in MLflow run
    config_artifacts = client.list_artifacts(outcome.parent_run_id, path="config")
    assert any(a.path == "config/training_config.yaml" for a in config_artifacts)
    report_artifacts = client.list_artifacts(outcome.parent_run_id, path="reports")
    assert any(a.path == "reports/model_comparison.md" for a in report_artifacts)

    # Verify signature & loading via @approved alias (no @production yet)
    approved_mv = client.get_model_version_by_alias(
        cfg.mlflow.registered_model_name,
        "approved",
    )
    assert str(approved_mv.version) == outcome.model_version

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    loaded_pyfunc = mlflow.pyfunc.load_model(f"models:/{cfg.mlflow.registered_model_name}@approved")
    assert loaded_pyfunc.metadata.signature is not None
    input_names = [col.name for col in loaded_pyfunc.metadata.signature.inputs.inputs]
    assert "customerID" not in input_names
    assert "Churn" not in input_names
    assert len(input_names) == len(default_schema.feature_columns)

    loaded_sklearn = mlflow.sklearn.load_model(
        f"models:/{cfg.mlflow.registered_model_name}@approved"
    )
    sample_df = pd_sample_from_cfg(cfg, default_schema)
    probs = loaded_sklearn.predict_proba(sample_df)[:, 1]
    assert probs.shape == (5,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    # Verify explicit controlled promotion to @production works when called
    promote_model_alias(
        tracking_uri=cfg.mlflow.tracking_uri,
        registered_model_name=cfg.mlflow.registered_model_name,
        model_version=outcome.model_version,
        alias="production",
    )
    prod_mv = client.get_model_version_by_alias(
        cfg.mlflow.registered_model_name,
        "production",
    )
    assert str(prod_mv.version) == outcome.model_version


def pd_sample_from_cfg(cfg: TrainingConfig, schema: DatasetSchema) -> pd.DataFrame:
    df = pd.read_csv(cfg.dataset_path)
    X, _ = separate_features_and_target(df, schema=schema)
    return X.head(5)


def test_mlflow_gate_blocks_approval_when_recall_fails(
    fast_training_config: TrainingConfig,
    tmp_path: Path,
) -> None:
    cfg = _with_local_mlflow(fast_training_config, tmp_path)
    cfg = cfg.model_copy(
        update={"selection": cfg.selection.model_copy(update={"min_recall_floor": 0.9999})}
    )
    result = run_training(cfg)

    outcome = result.mlflow_outcome
    assert outcome is not None
    assert outcome.validation_report.passed is False
    assert outcome.aliases_assigned == ["candidate"]

    client = MlflowClient(tracking_uri=cfg.mlflow.tracking_uri)
    candidate_mv = client.get_model_version_by_alias(
        cfg.mlflow.registered_model_name,
        "candidate",
    )
    assert str(candidate_mv.version) == outcome.model_version
    assert candidate_mv.tags["validation_status"] == "failed"


def test_mlflow_tracked_training_is_reproducible_across_runs(
    fast_training_config: TrainingConfig,
    tmp_path: Path,
    default_schema: DatasetSchema,
) -> None:
    cfg_base = _with_local_mlflow(fast_training_config, tmp_path)
    cfg_a = cfg_base.model_copy(update={"output_dir": tmp_path / "out_a"})
    cfg_b = cfg_base.model_copy(update={"output_dir": tmp_path / "out_b"})

    res_a = run_training(cfg_a)
    res_b = run_training(cfg_b)

    assert res_a.mlflow_outcome is not None
    assert res_b.mlflow_outcome is not None
    assert res_a.mlflow_outcome.parent_run_id != res_b.mlflow_outcome.parent_run_id
    assert res_a.dataset_fingerprint == res_b.dataset_fingerprint
    assert res_a.selected_model_key == res_b.selected_model_key
    assert res_a.final_test_metrics == res_b.final_test_metrics

    mlflow.set_tracking_uri(cfg_base.mlflow.tracking_uri)
    model_a = mlflow.sklearn.load_model(
        f"models:/{cfg_base.mlflow.registered_model_name}/{res_a.mlflow_outcome.model_version}"
    )
    model_b = mlflow.sklearn.load_model(
        f"models:/{cfg_base.mlflow.registered_model_name}/{res_b.mlflow_outcome.model_version}"
    )
    sample_df = pd_sample_from_cfg(cfg_base, default_schema)
    assert np.allclose(model_a.predict_proba(sample_df), model_b.predict_proba(sample_df))
