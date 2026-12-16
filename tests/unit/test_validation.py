"""Unit tests for deterministic dataset schema and quality validation."""

from __future__ import annotations

import pandas as pd

from ml_platform.config.settings import ValidationConfig
from ml_platform.data.schema import DatasetSchema
from ml_platform.data.validation import validate_dataset


def test_valid_dataset_passes(
    synthetic_churn_df: pd.DataFrame,
    default_schema: DatasetSchema,
) -> None:
    result = validate_dataset(
        synthetic_churn_df,
        schema=default_schema,
        config=ValidationConfig(min_rows=50),
    )
    assert result.passed is True
    assert result.errors == []
    assert result.statistics["row_count"] == len(synthetic_churn_df)


def test_empty_dataset_fails(default_schema: DatasetSchema) -> None:
    empty_df = pd.DataFrame(columns=list(default_schema.required_columns))
    result = validate_dataset(empty_df, schema=default_schema, config=ValidationConfig(min_rows=10))
    assert result.passed is False
    assert any("empty" in err.lower() for err in result.errors)


def test_missing_target_fails(
    synthetic_churn_df: pd.DataFrame,
    default_schema: DatasetSchema,
) -> None:
    df_no_target = synthetic_churn_df.drop(columns=["Churn"])
    result = validate_dataset(
        df_no_target, schema=default_schema, config=ValidationConfig(min_rows=10)
    )
    assert result.passed is False
    assert any("Churn" in err for err in result.errors)


def test_invalid_target_value_fails(
    synthetic_churn_df: pd.DataFrame,
    default_schema: DatasetSchema,
) -> None:
    df_bad_target = synthetic_churn_df.copy()
    df_bad_target.loc[0, "Churn"] = "Maybe"
    result = validate_dataset(
        df_bad_target, schema=default_schema, config=ValidationConfig(min_rows=10)
    )
    assert result.passed is False
    assert any("unexpected values" in err.lower() for err in result.errors)


def test_single_class_target_fails(
    synthetic_churn_df: pd.DataFrame,
    default_schema: DatasetSchema,
) -> None:
    df_one_class = synthetic_churn_df.copy()
    df_one_class["Churn"] = "No"
    result = validate_dataset(
        df_one_class, schema=default_schema, config=ValidationConfig(min_rows=10)
    )
    assert result.passed is False
    assert any("both binary classes" in err.lower() for err in result.errors)


def test_duplicate_rows_warn_without_failing(
    synthetic_churn_df: pd.DataFrame,
    default_schema: DatasetSchema,
) -> None:
    df_dup = pd.concat([synthetic_churn_df, synthetic_churn_df.iloc[[0]]], ignore_index=True)
    result = validate_dataset(
        df_dup,
        schema=default_schema,
        config=ValidationConfig(min_rows=10, fail_on_warnings=False),
    )
    assert result.passed is True
    assert result.statistics["exact_duplicate_rows"] >= 1
    assert any("duplicate" in w.lower() for w in result.warnings)


def test_excessive_missing_values_fail(
    synthetic_churn_df: pd.DataFrame,
    default_schema: DatasetSchema,
) -> None:
    df_missing = synthetic_churn_df.copy()
    df_missing.loc[:100, "MonthlyCharges"] = pd.NA
    result = validate_dataset(
        df_missing,
        schema=default_schema,
        config=ValidationConfig(min_rows=10, max_missing_fraction_per_column=0.2),
    )
    assert result.passed is False
    assert any("MonthlyCharges" in err for err in result.errors)


def test_unparseable_numeric_fails(
    synthetic_churn_df: pd.DataFrame,
    default_schema: DatasetSchema,
) -> None:
    df_bad_num = synthetic_churn_df.copy()
    df_bad_num.loc[5, "TotalCharges"] = "not-a-number"
    result = validate_dataset(
        df_bad_num, schema=default_schema, config=ValidationConfig(min_rows=10)
    )
    assert result.passed is False
    assert any("non-numeric" in err.lower() for err in result.errors)
