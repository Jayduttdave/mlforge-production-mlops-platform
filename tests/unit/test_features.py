"""Unit tests for reusable feature engineering and preprocessing pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml_platform.data.schema import DatasetSchema, separate_features_and_target
from ml_platform.features.preprocessing import build_preprocessor


def test_preprocessor_handles_blank_numeric_and_unseen_categories(
    synthetic_churn_df: pd.DataFrame,
    default_schema: DatasetSchema,
) -> None:
    X, _ = separate_features_and_target(synthetic_churn_df, schema=default_schema)
    X_train = X.iloc[:120].copy()
    X_test = X.iloc[120:].copy()

    # Inject blank TotalCharges string and an unseen categorical value in test
    X_test.iloc[0, X_test.columns.get_loc("TotalCharges")] = " "
    X_test.iloc[1, X_test.columns.get_loc("Contract")] = "Lifetime"

    preprocessor = build_preprocessor(
        numeric_columns=default_schema.numeric_columns,
        categorical_columns=default_schema.categorical_columns,
        scale_numeric=True,
    )
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    assert X_train_t.shape[0] == len(X_train)
    assert X_test_t.shape[0] == len(X_test)
    assert X_train_t.shape[1] == X_test_t.shape[1]
    assert not np.isnan(X_train_t).any()
    assert not np.isnan(X_test_t).any()
