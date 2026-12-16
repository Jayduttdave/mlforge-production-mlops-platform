"""CI ML quality and reproducibility gate on the IBM Telco Customer Churn dataset."""

from __future__ import annotations

import logging
import math
import tempfile
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from ml_platform.config.settings import MlflowConfig, load_training_config
from ml_platform.training.train import run_training

EXPECTED_DATASET_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
EXPECTED_FEATURE_COUNT = 19
MIN_RECALL_FLOOR = 0.50

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("ml_platform.ci_ml_gate")


def run_ml_quality_gate(
    config_path: Path = Path("configs/training/default.yaml"),
    dataset_path: Path | None = None,
) -> None:
    """Execute deterministic tracked training twice and enforce ML regression gates."""
    base_cfg = load_training_config(config_path=config_path)
    if dataset_path is not None:
        base_cfg = base_cfg.model_copy(update={"dataset_path": dataset_path})

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        tracking_uri = f"sqlite:///{(tmp_dir / 'mlflow_ci.db').as_posix()}"
        artifact_loc = str(tmp_dir / "mlartifacts")

        run_a_cfg = base_cfg.model_copy(
            update={
                "output_dir": tmp_dir / "artifacts_a",
                "mlflow": MlflowConfig(
                    enabled=True,
                    tracking_uri=tracking_uri,
                    artifact_location=artifact_loc,
                    experiment_name="MLForge-CI-Gate",
                    registered_model_name="MLForge-CI-Model",
                    project_version=base_cfg.mlflow.project_version,
                    promote_to_production=False,
                ),
            }
        )
        run_b_cfg = run_a_cfg.model_copy(update={"output_dir": tmp_dir / "artifacts_b"})

        res_a = run_training(run_a_cfg)
        res_b = run_training(run_b_cfg)

        # 1. Dataset fingerprint & feature contract
        if res_a.dataset_fingerprint != EXPECTED_DATASET_SHA256:
            raise AssertionError(
                f"Dataset SHA-256 mismatch: expected {EXPECTED_DATASET_SHA256}, "
                f"got {res_a.dataset_fingerprint}."
            )
        feature_count = int(res_a.report["dataset"]["feature_count"])
        if feature_count != EXPECTED_FEATURE_COUNT:
            raise AssertionError(
                f"Expected {EXPECTED_FEATURE_COUNT} features, got {feature_count}."
            )

        # 2. Metric sanity & recall floor
        metrics = res_a.final_test_metrics
        for name, value in (
            ("pr_auc", metrics.pr_auc),
            ("roc_auc", metrics.roc_auc),
            ("recall", metrics.recall),
        ):
            if not math.isfinite(value) or value <= 0.0 or value > 1.0:
                raise AssertionError(f"Invalid {name} value: {value}")
        if metrics.recall < MIN_RECALL_FLOOR:
            raise AssertionError(
                f"Final test recall {metrics.recall:.4f} < {MIN_RECALL_FLOOR:.2f}."
            )

        # 3. MLflow registry, validation gates, and signature
        outcome = res_a.mlflow_outcome
        if outcome is None or not outcome.validation_report.passed:
            raise AssertionError("MLflow validation gates did not pass.")
        if "approved" not in outcome.aliases_assigned:
            raise AssertionError(f"Expected '@approved' alias, got {outcome.aliases_assigned}.")

        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri)
        approved_mv = client.get_model_version_by_alias("MLForge-CI-Model", "approved")
        model_info = mlflow.models.get_model_info(f"models:/MLForge-CI-Model/{approved_mv.version}")
        if model_info.signature is None or model_info.signature.inputs is None:
            raise AssertionError("MLflow registered model is missing signature inputs.")
        sig_cols = [col.name for col in model_info.signature.inputs.inputs]
        if (
            len(sig_cols) != EXPECTED_FEATURE_COUNT
            or "customerID" in sig_cols
            or "Churn" in sig_cols
        ):
            raise AssertionError(f"Unexpected signature columns: {sig_cols}")

        # 4. Reproducibility check across independent deterministic runs
        if res_a.selected_model_key != res_b.selected_model_key:
            raise AssertionError(
                f"Selected model drifted: {res_a.selected_model_key} vs {res_b.selected_model_key}"
            )
        if not math.isclose(
            res_a.final_test_metrics.pr_auc, res_b.final_test_metrics.pr_auc, abs_tol=1e-6
        ):
            raise AssertionError("PR-AUC is not deterministic across repeated CI runs.")
        if not math.isclose(
            res_a.final_test_metrics.recall, res_b.final_test_metrics.recall, abs_tol=1e-6
        ):
            raise AssertionError("Recall is not deterministic across repeated CI runs.")

        logger.info(
            "CI ML quality gate PASSED: model=%s, pr_auc=%.4f, recall=%.4f, roc_auc=%.4f, features=%d",
            res_a.selected_model_name,
            metrics.pr_auc,
            metrics.recall,
            metrics.roc_auc,
            feature_count,
        )


def main() -> None:
    run_ml_quality_gate()


if __name__ == "__main__":
    main()
