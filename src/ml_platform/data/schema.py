"""Declarative dataset schema contracts and target separation helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ml_platform.config.settings import FeatureConfig


@dataclass(frozen=True)
class DatasetSchema:
    """Typed column contract derived from FeatureConfig."""

    target_column: str
    positive_label: str | int
    negative_label: str | int
    identifier_columns: tuple[str, ...]
    excluded_columns: tuple[str, ...]
    numeric_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]

    @property
    def feature_columns(self) -> tuple[str, ...]:
        """Allowlisted predictive feature columns (never includes target or identifiers)."""
        return self.numeric_columns + self.categorical_columns

    @property
    def required_columns(self) -> tuple[str, ...]:
        """Columns required to exist in raw ingested data."""
        return (self.target_column, *self.feature_columns)

    @classmethod
    def from_feature_config(cls, config: FeatureConfig) -> DatasetSchema:
        return cls(
            target_column=config.target_column,
            positive_label=config.positive_label,
            negative_label=config.negative_label,
            identifier_columns=tuple(config.identifier_columns),
            excluded_columns=tuple(config.excluded_columns),
            numeric_columns=tuple(config.numeric_columns),
            categorical_columns=tuple(config.categorical_columns),
        )


def separate_features_and_target(
    df: pd.DataFrame,
    schema: DatasetSchema,
) -> tuple[pd.DataFrame, NDArray[np.int_]]:
    """Split a validated DataFrame into allowlisted features X and binary target y.

    Explicitly excludes target, identifier, and excluded columns from X to prevent leakage.
    """
    if schema.target_column not in df.columns:
        raise ValueError(f"Target column '{schema.target_column}' missing from dataset.")

    missing_features = [col for col in schema.feature_columns if col not in df.columns]
    if missing_features:
        raise ValueError(f"Missing required feature columns: {missing_features}")

    raw_target = df[schema.target_column]
    mapping = {schema.negative_label: 0, schema.positive_label: 1}
    if not set(raw_target.dropna().unique().tolist()).issubset(mapping.keys()):
        raise ValueError(
            f"Unexpected values in target '{schema.target_column}'. "
            f"Expected {set(mapping.keys())}, got {set(raw_target.dropna().unique().tolist())}."
        )
    if raw_target.isna().any():
        raise ValueError(f"Target column '{schema.target_column}' contains missing values.")

    y: NDArray[np.int_] = np.asarray(raw_target.map(mapping), dtype=np.int_)
    # Allowlist strictly selects declared predictive features; target/IDs/excluded cols are omitted.
    x = df.loc[:, list(schema.feature_columns)].copy()
    return x, y
