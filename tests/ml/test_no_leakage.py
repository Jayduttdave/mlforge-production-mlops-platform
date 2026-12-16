"""ML tests verifying strict target-leakage and train/test isolation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml_platform.data.schema import DatasetSchema, separate_features_and_target
from ml_platform.features.preprocessing import build_preprocessor


def test_target_and_identifiers_excluded_from_features(
    synthetic_churn_df: pd.DataFrame,
    default_schema: DatasetSchema,
) -> None:
    X, y = separate_features_and_target(synthetic_churn_df, schema=default_schema)
    assert default_schema.target_column not in X.columns
    for id_col in default_schema.identifier_columns:
        assert id_col not in X.columns
    assert len(X) == len(y)


def test_preprocessing_fitted_strictly_on_training_split(
    synthetic_churn_df: pd.DataFrame,
    default_schema: DatasetSchema,
) -> None:
    X, _ = separate_features_and_target(synthetic_churn_df, schema=default_schema)
    X_train = X.iloc[:120].copy()
    X_test_baseline = X.iloc[120:].copy()
    X_test_extreme = X.iloc[120:].copy()

    # Inject extreme values in test split; fitted training scaler/imputer must be unaffected
    X_test_extreme["MonthlyCharges"] = 999999.0

    prep_a = build_preprocessor(
        numeric_columns=default_schema.numeric_columns,
        categorical_columns=default_schema.categorical_columns,
        scale_numeric=True,
    )
    prep_b = build_preprocessor(
        numeric_columns=default_schema.numeric_columns,
        categorical_columns=default_schema.categorical_columns,
        scale_numeric=True,
    )

    train_a = prep_a.fit_transform(X_train)
    _ = prep_a.transform(X_test_baseline)

    train_b = prep_b.fit_transform(X_train)
    _ = prep_b.transform(X_test_extreme)

    # Identical training representations and identical fitted imputer/scaler statistics
    assert np.allclose(train_a, train_b)
    ct_a = prep_a.named_steps["column_transformer"]
    ct_b = prep_b.named_steps["column_transformer"]
    scaler_a = ct_a.named_transformers_["num"].named_steps["scaler"]
    scaler_b = ct_b.named_transformers_["num"].named_steps["scaler"]
    assert np.allclose(scaler_a.mean_, scaler_b.mean_)
    assert np.allclose(scaler_a.scale_, scaler_b.scale_)
