"""Deterministic dataset schema and data quality validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from ml_platform.config.settings import ValidationConfig
from ml_platform.data.schema import DatasetSchema


@dataclass
class ValidationResult:
    """Structured outcome of dataset schema and quality checks."""

    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    statistics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coerce_numeric_preview(series: pd.Series[Any]) -> pd.Series[Any]:
    if pd.api.types.is_numeric_dtype(series):
        return series
    stripped = series.astype(str).str.strip()
    coerced: pd.Series[Any] = pd.to_numeric(stripped, errors="coerce")
    return coerced


def validate_dataset(
    df: pd.DataFrame,
    schema: DatasetSchema,
    config: ValidationConfig,
) -> ValidationResult:
    """Run deterministic structural, target, and feature quality checks."""
    errors: list[str] = []
    warnings: list[str] = []
    stats: dict[str, Any] = {
        "row_count": len(df),
        "column_count": len(df.columns),
        "columns": list(df.columns),
    }

    if df.empty or len(df) == 0:
        errors.append("Dataset is empty (0 rows).")
        return ValidationResult(passed=False, errors=errors, warnings=warnings, statistics=stats)

    if len(df) < config.min_rows:
        errors.append(f"Row count {len(df)} is below minimum threshold {config.min_rows}.")

    # Check required columns
    missing_cols = [col for col in schema.required_columns if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")

    # Check completely empty columns
    empty_cols = [col for col in df.columns if df[col].isna().all()]
    if empty_cols:
        errors.append(f"Completely empty columns detected: {empty_cols}")

    # Exact duplicate rows
    exact_duplicates = int(df.duplicated().sum())
    stats["exact_duplicate_rows"] = exact_duplicates
    if exact_duplicates > 0:
        warnings.append(f"Found {exact_duplicates} exact duplicate rows.")

    # Target checks
    target_col = schema.target_column
    if target_col in df.columns:
        target_series = df[target_col]
        target_nulls = int(target_series.isna().sum())
        stats["target_null_count"] = target_nulls
        if target_nulls > 0:
            errors.append(f"Target column '{target_col}' has {target_nulls} missing values.")

        allowed_labels = {schema.negative_label, schema.positive_label}
        observed_labels = set(target_series.dropna().unique().tolist())
        unexpected = observed_labels - allowed_labels
        if unexpected:
            errors.append(
                f"Target column '{target_col}' contains unexpected values: {sorted(map(str, unexpected))}."
            )

        if len(observed_labels & allowed_labels) < 2:
            errors.append(
                f"Target column '{target_col}' must contain both binary classes {allowed_labels}, "
                f"found {observed_labels}."
            )
        else:
            counts = target_series.value_counts().to_dict()
            pos_count = int(counts.get(schema.positive_label, 0))
            neg_count = int(counts.get(schema.negative_label, 0))
            total_valid = pos_count + neg_count
            stats["target_distribution"] = {
                str(schema.negative_label): neg_count,
                str(schema.positive_label): pos_count,
                "positive_rate": round(pos_count / total_valid, 6) if total_valid > 0 else 0.0,
            }

    # Identifier checks
    present_ids = [col for col in schema.identifier_columns if col in df.columns]
    stats["identifier_columns_present"] = present_ids
    for id_col in present_ids:
        id_dups = int(df[id_col].duplicated().sum())
        if id_dups > 0:
            warnings.append(f"Identifier column '{id_col}' has {id_dups} duplicate values.")

    # Feature checks (numeric coercibility, missingness, constant columns, feature duplicates)
    missing_summary: dict[str, int] = {}
    constant_cols: list[str] = []
    for col in schema.numeric_columns:
        if col not in df.columns:
            continue
        numeric_series = _coerce_numeric_preview(df[col])
        null_count = int(numeric_series.isna().sum())
        missing_summary[col] = null_count
        raw_non_null = df[col].dropna()
        if not pd.api.types.is_numeric_dtype(df[col]):
            non_blank_strings = raw_non_null.astype(str).str.strip().ne("")
            coerced_non_blank = numeric_series.loc[non_blank_strings.index[non_blank_strings]]
            unparseable = int(coerced_non_blank.isna().sum())
            if unparseable > 0:
                errors.append(
                    f"Numeric column '{col}' contains {unparseable} non-numeric unparseable values."
                )
            elif null_count > 0:
                warnings.append(
                    f"Numeric column '{col}' contains {null_count} blank/missing values coerced to NaN."
                )
        missing_frac = null_count / len(df)
        if missing_frac > config.max_missing_fraction_per_column:
            errors.append(
                f"Column '{col}' missing fraction {missing_frac:.2%} exceeds limit "
                f"{config.max_missing_fraction_per_column:.2%}."
            )
        if numeric_series.nunique(dropna=True) <= 1:
            constant_cols.append(col)

    for col in schema.categorical_columns:
        if col not in df.columns:
            continue
        null_count = int(df[col].isna().sum())
        missing_summary[col] = null_count
        missing_frac = null_count / len(df)
        if missing_frac > config.max_missing_fraction_per_column:
            errors.append(
                f"Column '{col}' missing fraction {missing_frac:.2%} exceeds limit "
                f"{config.max_missing_fraction_per_column:.2%}."
            )
        if df[col].nunique(dropna=True) <= 1:
            constant_cols.append(col)

    present_features = [col for col in schema.feature_columns if col in df.columns]
    if present_features:
        feature_duplicates = int(df[present_features].duplicated().sum())
        stats["duplicate_feature_rows"] = feature_duplicates
        if feature_duplicates > 0:
            warnings.append(
                f"Found {feature_duplicates} rows with duplicate feature values (excluding identifiers)."
            )

    if constant_cols:
        warnings.append(f"Suspicious constant columns detected: {constant_cols}")

    stats["missing_values"] = missing_summary
    stats["constant_columns"] = constant_cols

    passed = len(errors) == 0 and not (config.fail_on_warnings and len(warnings) > 0)
    return ValidationResult(
        passed=passed,
        errors=errors,
        warnings=warnings,
        statistics=stats,
    )
