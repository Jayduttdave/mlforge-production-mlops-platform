"""MLflow experiment tracking, lineage logging, signature inference, and Model Registry."""

from __future__ import annotations

import json
import logging
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.pipeline import Pipeline

from ml_platform.config.settings import TrainingConfig
from ml_platform.data.schema import DatasetSchema
from ml_platform.evaluation.metrics import EvaluationMetrics
from ml_platform.mlops.gates import ModelValidationReport, evaluate_validation_gates
from ml_platform.models.candidates import CandidateModelSpec
from ml_platform.utils.reproducibility import GitMetadata

if TYPE_CHECKING:
    from ml_platform.training.train import CandidateCVSummary

logger = logging.getLogger("ml_platform.mlops")


@dataclass(frozen=True)
class MLflowRunOutcome:
    """Structured summary of an MLflow-tracked training and registry execution."""

    experiment_id: str
    experiment_name: str
    parent_run_id: str
    child_run_ids: dict[str, str]
    registered_model_name: str
    model_version: str
    aliases_assigned: list[str]
    validation_report: ModelValidationReport
    comparison_table_markdown: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["validation_report"] = self.validation_report.to_dict()
        return payload


def build_model_comparison_markdown(cv_results: list[CandidateCVSummary]) -> str:
    """Build a Markdown model comparison table strictly from measured CV run results."""
    lines = [
        "| Model | CV PR-AUC | CV Recall | CV ROC-AUC |",
        "|---|---:|---:|---:|",
    ]
    for item in cv_results:
        lines.append(
            f"| {item.display_name} | {item.pr_auc_mean:.4f} | "
            f"{item.recall_mean:.4f} | {item.roc_auc_mean:.4f} |"
        )
    return "\n".join(lines) + "\n"


def _resolve_artifact_location(
    artifact_location: str | None,
    tracking_uri: str,
) -> str | None:
    if not artifact_location:
        return None
    if "://" in artifact_location:
        return artifact_location
    # When talking to an HTTP MLflow tracking server, let the server manage mlflow-artifacts:/
    if tracking_uri.startswith(("http://", "https://")):
        return None
    return Path(artifact_location).resolve().as_uri()


def _ensure_experiment(
    client: MlflowClient,
    experiment_name: str,
    artifact_location: str | None,
    tracking_uri: str,
) -> str:
    existing = client.get_experiment_by_name(experiment_name)
    if existing is not None:
        return str(existing.experiment_id)
    resolved_location = _resolve_artifact_location(artifact_location, tracking_uri)
    return str(client.create_experiment(name=experiment_name, artifact_location=resolved_location))


def _flatten_hyperparams(hyperparams: dict[str, Any]) -> dict[str, str | int | float | bool]:
    flattened: dict[str, str | int | float | bool] = {}
    for key, value in hyperparams.items():
        if isinstance(value, (str, int, float, bool)):
            flattened[f"hp_{key}"] = value
        else:
            flattened[f"hp_{key}"] = str(value)
    return flattened


def _candidate_hyperparams_map(config: TrainingConfig) -> dict[str, dict[str, Any]]:
    return {
        "logistic_regression": config.models.logistic_regression,
        "random_forest": config.models.random_forest,
        "gradient_boosting": config.models.gradient_boosting,
        "xgboost": config.models.xgboost,
    }


def _class_imbalance_strategy(model_key: str, scale_pos_weight: float) -> str:
    if model_key in {"logistic_regression", "random_forest"}:
        return "class_weight=balanced"
    if model_key == "xgboost":
        return f"scale_pos_weight={scale_pos_weight}"
    return "unweighted_default"


def promote_model_alias(
    tracking_uri: str,
    registered_model_name: str,
    model_version: str,
    alias: str,
) -> None:
    """Assign a controlled MLflow Model Registry alias to an existing model version."""
    client = MlflowClient(tracking_uri=tracking_uri)
    client.set_registered_model_alias(
        name=registered_model_name,
        alias=alias,
        version=model_version,
    )


def track_and_register_run(
    config: TrainingConfig,
    schema: DatasetSchema,
    dataset_fingerprint: str,
    row_count: int,
    dev_rows: int,
    test_rows: int,
    scale_pos_weight: float,
    candidates: list[CandidateModelSpec],
    cv_results: list[CandidateCVSummary],
    selected_summary: CandidateCVSummary,
    selection_reason: str,
    final_pipeline: Pipeline,
    final_test_metrics: EvaluationMetrics,
    X_dev: pd.DataFrame,
    env_meta: dict[str, str],
    git_meta: GitMetadata,
    report_payload: dict[str, Any],
) -> MLflowRunOutcome:
    """Log parent/nested candidate runs, artifacts, signature, and registry aliases in MLflow."""
    tracking_uri = config.mlflow.tracking_uri
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    experiment_id = _ensure_experiment(
        client=client,
        experiment_name=config.mlflow.experiment_name,
        artifact_location=config.mlflow.artifact_location,
        tracking_uri=tracking_uri,
    )
    mlflow.set_experiment(experiment_id=experiment_id)

    git_commit = git_meta.commit_sha if git_meta.commit_sha else "unavailable"
    git_dirty = str(git_meta.is_dirty).lower() if git_meta.is_dirty is not None else "unavailable"
    comparison_md = build_model_comparison_markdown(cv_results)
    hyperparams_map = _candidate_hyperparams_map(config)
    child_run_ids: dict[str, str] = {}

    with mlflow.start_run(
        experiment_id=experiment_id,
        run_name=f"churn-train-seed-{config.seed}",
    ) as parent_run:
        parent_run_id = str(parent_run.info.run_id)

        # Parent tags
        mlflow.set_tags(
            {
                "project": "MLForge",
                "phase": "2",
                "task": "customer_churn",
                "dataset": "IBM_Telco_Churn",
                "pipeline_version": "phase_2",
                "selection_metric": f"cv_{config.selection.primary_metric}",
                "selected_model": selected_summary.key,
                "model_family": selected_summary.display_name,
                "git_commit": git_commit,
                "git_dirty": git_dirty,
            }
        )

        # Dataset lineage, split, selection, and environment metadata
        mlflow.log_params(
            {
                "dataset_name": config.dataset_path.stem,
                "dataset_source": str(config.dataset_path),
                "dataset_row_count": row_count,
                "dataset_feature_count": len(schema.feature_columns),
                "target_column": schema.target_column,
                "dataset_sha256": dataset_fingerprint,
                "random_seed": config.seed,
                "test_size": config.split.test_size,
                "cv_folds": config.split.cv_folds,
                "dev_rows": dev_rows,
                "test_rows": test_rows,
                "dev_scale_pos_weight": scale_pos_weight,
                "selection_metric": config.selection.primary_metric,
                "secondary_metric": config.selection.secondary_metric,
                "min_recall_floor": config.selection.min_recall_floor,
                "tie_tolerance": config.selection.tie_tolerance,
                "decision_threshold": config.selection.decision_threshold,
                "config_version": config.mlflow.project_version,
                "python_version": env_meta["python_version"],
                "mlflow_version": env_meta["mlflow_version"],
                "scikit_learn_version": env_meta["scikit_learn_version"],
                "xgboost_version": env_meta["xgboost_version"],
                "pandas_version": env_meta["pandas_version"],
                "numpy_version": env_meta["numpy_version"],
                "os_platform": env_meta["platform"],
            }
        )

        # Nested child runs for each candidate model
        cv_by_key = {summary.key: summary for summary in cv_results}
        for spec in candidates:
            summary = cv_by_key[spec.key]
            with mlflow.start_run(
                experiment_id=experiment_id,
                run_name=spec.display_name,
                nested=True,
            ) as child_run:
                child_run_ids[spec.key] = str(child_run.info.run_id)
                mlflow.set_tags(
                    {
                        "project": "MLForge",
                        "phase": "2",
                        "model_type": spec.key,
                        "model_family": spec.display_name,
                        "is_selected": str(spec.key == selected_summary.key).lower(),
                        "dataset_sha256": dataset_fingerprint,
                    }
                )
                child_params: dict[str, Any] = {
                    "model_type": spec.key,
                    "random_seed": config.seed,
                    "cv_folds": config.split.cv_folds,
                    "test_size": config.split.test_size,
                    "min_recall_floor": config.selection.min_recall_floor,
                    "selection_metric": config.selection.primary_metric,
                    "decision_threshold": config.selection.decision_threshold,
                    "class_imbalance_strategy": _class_imbalance_strategy(
                        spec.key, scale_pos_weight
                    ),
                    "preprocessing_scale_numeric": spec.key == "logistic_regression",
                    "complexity_rank": spec.complexity_rank,
                    **_flatten_hyperparams(hyperparams_map.get(spec.key, {})),
                }
                mlflow.log_params(child_params)
                mlflow.log_metrics(
                    {
                        "cv_pr_auc_mean": summary.pr_auc_mean,
                        "cv_pr_auc_std": summary.pr_auc_std,
                        "cv_recall_mean": summary.recall_mean,
                        "cv_recall_std": summary.recall_std,
                        "cv_roc_auc_mean": summary.roc_auc_mean,
                        "cv_roc_auc_std": summary.roc_auc_std,
                        "cv_f1_mean": summary.f1_mean,
                        "cv_f1_std": summary.f1_std,
                        "cv_precision_mean": summary.precision_mean,
                        "cv_precision_std": summary.precision_std,
                        "cv_accuracy_mean": summary.accuracy_mean,
                        "cv_accuracy_std": summary.accuracy_std,
                    }
                )

        # Log final holdout test metrics on parent run (selected model only)
        cm = final_test_metrics.confusion_matrix
        mlflow.log_metrics(
            {
                "selected_cv_pr_auc_mean": selected_summary.pr_auc_mean,
                "selected_cv_recall_mean": selected_summary.recall_mean,
                "selected_cv_roc_auc_mean": selected_summary.roc_auc_mean,
                "test_pr_auc": final_test_metrics.pr_auc,
                "test_recall": final_test_metrics.recall,
                "test_roc_auc": final_test_metrics.roc_auc,
                "test_precision": final_test_metrics.precision,
                "test_f1": final_test_metrics.f1,
                "test_accuracy": final_test_metrics.accuracy,
                "test_tn": float(cm["tn"]),
                "test_fp": float(cm["fp"]),
                "test_fn": float(cm["fn"]),
                "test_tp": float(cm["tp"]),
            }
        )

        # Log effective training config & comparison reports as MLflow artifacts
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            effective_cfg_path = tmp_dir / "training_config.yaml"
            effective_cfg_path.write_text(
                yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False),
                encoding="utf-8",
            )
            mlflow.log_artifact(str(effective_cfg_path), artifact_path="config")

            comparison_md_path = tmp_dir / "model_comparison.md"
            comparison_md_path.write_text(comparison_md, encoding="utf-8")
            mlflow.log_artifact(str(comparison_md_path), artifact_path="reports")

            comparison_json_path = tmp_dir / "model_comparison.json"
            comparison_json_path.write_text(
                json.dumps(
                    {
                        "selected_model_key": selected_summary.key,
                        "selected_model_name": selected_summary.display_name,
                        "selection_reason": selection_reason,
                        "candidates_cv": [c.to_dict() for c in cv_results],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            mlflow.log_artifact(str(comparison_json_path), artifact_path="reports")

            training_report_tmp = tmp_dir / "training_report.json"
            training_report_tmp.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(training_report_tmp), artifact_path="reports")

        # Log complete preprocessing + model pipeline with signature & representative input example
        input_example = X_dev.head(5).copy()
        sample_proba = final_pipeline.predict_proba(input_example)
        signature = infer_signature(input_example, sample_proba)
        model_info = mlflow.sklearn.log_model(
            sk_model=final_pipeline,
            artifact_path="model",
            signature=signature,
            input_example=input_example,
        )

        # Register model in MLflow Model Registry & assign @candidate alias
        reg_name = config.mlflow.registered_model_name
        reg_version = mlflow.register_model(model_uri=model_info.model_uri, name=reg_name)
        version_str = str(reg_version.version)

        version_tags = {
            "project": "MLForge",
            "phase": "2",
            "selected_model": selected_summary.key,
            "model_family": selected_summary.display_name,
            "dataset_sha256": dataset_fingerprint,
            "git_commit": git_commit,
            "test_pr_auc": f"{final_test_metrics.pr_auc:.6f}",
            "test_recall": f"{final_test_metrics.recall:.6f}",
        }
        for tag_key, tag_val in version_tags.items():
            client.set_model_version_tag(
                name=reg_name,
                version=version_str,
                key=tag_key,
                value=tag_val,
            )

        aliases_assigned: list[str] = ["candidate"]
        client.set_registered_model_alias(name=reg_name, alias="candidate", version=version_str)

        # Evaluate explicit Phase 2 validation gates before promoting to @approved
        validation_report = evaluate_validation_gates(
            test_metrics=final_test_metrics,
            min_recall_floor=config.selection.min_recall_floor,
            model_uri=f"models:/{reg_name}@candidate",
            representative_input=input_example,
            lineage_metadata={
                "dataset_sha256": dataset_fingerprint,
                "seed": config.seed,
                "training_config": config.model_dump(mode="json"),
                "environment": env_meta,
            },
            tracking_uri=tracking_uri,
        )

        validation_status = "passed" if validation_report.passed else "failed"
        mlflow.set_tag("validation_status", validation_status)
        client.set_model_version_tag(
            name=reg_name,
            version=version_str,
            key="validation_status",
            value=validation_status,
        )

        if validation_report.passed:
            client.set_registered_model_alias(name=reg_name, alias="approved", version=version_str)
            aliases_assigned.append("approved")
            if config.mlflow.promote_to_production:
                client.set_registered_model_alias(
                    name=reg_name, alias="production", version=version_str
                )
                aliases_assigned.append("production")
            logger.info(
                "Model '%s' v%s passed all validation gates; aliases=%s",
                reg_name,
                version_str,
                aliases_assigned,
            )
        else:
            client.set_model_version_tag(
                name=reg_name,
                version=version_str,
                key="validation_failure_reasons",
                value="; ".join(validation_report.failure_reasons)[:250],
            )
            logger.warning(
                "Model '%s' v%s FAILED validation gates (%s); @approved not assigned.",
                reg_name,
                version_str,
                validation_report.failure_reasons,
            )

    return MLflowRunOutcome(
        experiment_id=experiment_id,
        experiment_name=config.mlflow.experiment_name,
        parent_run_id=parent_run_id,
        child_run_ids=child_run_ids,
        registered_model_name=reg_name,
        model_version=version_str,
        aliases_assigned=aliases_assigned,
        validation_report=validation_report,
        comparison_table_markdown=comparison_md,
    )
