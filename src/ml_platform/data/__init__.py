"""Data ingestion, schema contracts, and validation."""

from ml_platform.data.ingestion import load_dataset
from ml_platform.data.schema import DatasetSchema, separate_features_and_target
from ml_platform.data.validation import ValidationResult, validate_dataset

__all__ = [
    "DatasetSchema",
    "ValidationResult",
    "load_dataset",
    "separate_features_and_target",
    "validate_dataset",
]
