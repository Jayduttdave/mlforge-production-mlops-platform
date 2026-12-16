"""Unit tests for dataset ingestion."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ml_platform.data.ingestion import load_dataset


def test_load_csv_dataset(tmp_path: Path) -> None:
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_csv(csv_path, index=False)
    df = load_dataset(csv_path)
    assert len(df) == 2
    assert list(df.columns) == ["a", "b"]


def test_load_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.csv")


def test_load_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="directory"):
        load_dataset(tmp_path)


def test_load_unsupported_extension_raises(tmp_path: Path) -> None:
    txt_path = tmp_path / "bad.txt"
    txt_path.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        load_dataset(txt_path)
