"""Unit tests for reproducibility utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ml_platform.utils.reproducibility import (
    compute_dataframe_sha256,
    compute_file_sha256,
    get_environment_metadata,
    get_git_metadata,
    set_global_seed,
)


def test_global_seed_produces_identical_numpy_draws() -> None:
    set_global_seed(123)
    draw_a = np.random.rand(5)
    set_global_seed(123)
    draw_b = np.random.rand(5)
    assert np.array_equal(draw_a, draw_b)


def test_file_and_dataframe_sha256_are_deterministic(tmp_path: Path) -> None:
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    csv_path = tmp_path / "sample.csv"
    df.to_csv(csv_path, index=False)

    assert compute_file_sha256(csv_path) == compute_file_sha256(csv_path)
    assert compute_dataframe_sha256(df) == compute_dataframe_sha256(df.copy())


def test_metadata_helpers_return_structured_fields() -> None:
    git_meta = get_git_metadata()
    assert isinstance(git_meta.is_git_repo, bool)
    env_meta = get_environment_metadata()
    assert "python_version" in env_meta
    assert "scikit_learn_version" in env_meta
    assert "xgboost_version" in env_meta
