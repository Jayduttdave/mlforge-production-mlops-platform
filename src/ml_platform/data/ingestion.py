"""Data ingestion layer responsible for loading raw tabular datasets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

SUPPORTED_EXTENSIONS = {".csv", ".parquet"}


def load_dataset(path: Path) -> pd.DataFrame:
    """Load a raw dataset from disk after validating existence and file format."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset file does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Dataset path must point to a file, not a directory: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported dataset format '{suffix}'. Supported: {supported}")

    df = pd.read_csv(path) if suffix == ".csv" else pd.read_parquet(path)

    if df.empty and len(df.columns) == 0:
        raise ValueError(f"Dataset file is completely empty: {path}")

    return df
