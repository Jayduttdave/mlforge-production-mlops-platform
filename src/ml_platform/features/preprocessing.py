"""Reusable preprocessing and feature engineering pipeline."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class ChurnDataCleaner(BaseEstimator, TransformerMixin):
    """Stateless transformer ensuring training/inference parity on raw types and engineered features.

    - Coerces numeric columns (handling blank strings such as TotalCharges=' ').
    - Normalizes categorical columns to strings so mixed int/str inputs remain consistent.
    - Adds deterministic ratio feature `charges_to_tenure_ratio` without fitting on target/test data.
    """

    def __init__(
        self,
        numeric_columns: tuple[str, ...],
        categorical_columns: tuple[str, ...],
    ) -> None:
        self.numeric_columns = numeric_columns
        self.categorical_columns = categorical_columns

    def fit(self, X: pd.DataFrame, y: Any = None) -> ChurnDataCleaner:
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for col in self.numeric_columns:
            if col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]):
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                else:
                    cleaned = df[col].astype(str).str.strip()
                    df[col] = pd.to_numeric(cleaned, errors="coerce")

        for col in self.categorical_columns:
            if col in df.columns:
                # Preserve missing values while standardizing non-nulls as strings (e.g. SeniorCitizen 0/1)
                series = df[col]
                df[col] = series.where(series.isna(), series.astype(str).str.strip())

        if "MonthlyCharges" in df.columns and "tenure" in df.columns:
            df["charges_per_tenure_month"] = np.where(
                df["tenure"].fillna(0) > 0,
                df["MonthlyCharges"] / df["tenure"],
                df["MonthlyCharges"],
            )

        return df


def build_preprocessor(
    numeric_columns: tuple[str, ...],
    categorical_columns: tuple[str, ...],
    scale_numeric: bool = True,
) -> Pipeline:
    """Build a scikit-learn preprocessing Pipeline reusable across training and inference."""
    engineered_numeric = list(numeric_columns)
    if "MonthlyCharges" in numeric_columns and "tenure" in numeric_columns:
        engineered_numeric.append("charges_per_tenure_month")

    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, engineered_numeric),
            ("cat", categorical_pipeline, list(categorical_columns)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            (
                "cleaner",
                ChurnDataCleaner(
                    numeric_columns=numeric_columns,
                    categorical_columns=categorical_columns,
                ),
            ),
            ("column_transformer", column_transformer),
        ]
    )
