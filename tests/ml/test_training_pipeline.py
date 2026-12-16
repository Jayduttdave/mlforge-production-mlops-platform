"""End-to-end training pipeline and reproducibility tests."""

from __future__ import annotations

import json

import numpy as np

from ml_platform.config.settings import TrainingConfig
from ml_platform.training.train import run_training


def test_training_pipeline_generates_expected_artifacts(
    fast_training_config: TrainingConfig,
) -> None:
    result = run_training(fast_training_config)

    assert result.validation.passed is True
    assert len(result.cv_results) == 4
    assert result.artifacts.model_path.is_file()
    assert result.artifacts.model_comparison_path.is_file()
    assert result.artifacts.final_metrics_path.is_file()
    assert result.artifacts.training_report_path.is_file()

    report = json.loads(result.artifacts.training_report_path.read_text(encoding="utf-8"))
    assert report["dataset"]["sha256"] == result.dataset_fingerprint
    assert report["seed"] == fast_training_config.seed
    assert len(report["candidates_cv"]) == 4
    assert "final_test_metrics" in report


def test_training_pipeline_is_deterministic_across_repeated_runs(
    fast_training_config: TrainingConfig,
) -> None:
    run_a_cfg = fast_training_config.model_copy(
        update={"output_dir": fast_training_config.output_dir / "run_a"}
    )
    run_b_cfg = fast_training_config.model_copy(
        update={"output_dir": fast_training_config.output_dir / "run_b"}
    )

    res_a = run_training(run_a_cfg)
    res_b = run_training(run_b_cfg)

    assert res_a.dataset_fingerprint == res_b.dataset_fingerprint
    assert res_a.selected_model_key == res_b.selected_model_key
    assert res_a.cv_results == res_b.cv_results
    assert np.isclose(
        res_a.final_test_metrics.pr_auc,
        res_b.final_test_metrics.pr_auc,
        atol=1e-6,
    )
    assert np.isclose(
        res_a.final_test_metrics.recall,
        res_b.final_test_metrics.recall,
        atol=1e-6,
    )
    assert res_a.final_test_metrics.confusion_matrix == res_b.final_test_metrics.confusion_matrix
