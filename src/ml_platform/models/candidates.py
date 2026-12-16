"""Centralized candidate model definitions wrapped in reusable preprocessing pipelines."""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ml_platform.config.settings import CandidateHyperparamsConfig
from ml_platform.data.schema import DatasetSchema
from ml_platform.features.preprocessing import build_preprocessor


@dataclass(frozen=True)
class CandidateModelSpec:
    """Metadata and unfitted sklearn Pipeline for a candidate classifier."""

    key: str
    display_name: str
    complexity_rank: int
    pipeline: Pipeline


def get_candidate_models(
    schema: DatasetSchema,
    hyperparams: CandidateHyperparamsConfig,
    seed: int,
    scale_pos_weight: float | None = None,
) -> list[CandidateModelSpec]:
    """Build all four candidate model pipelines using a shared preprocessing framework."""
    lr_params = {**hyperparams.logistic_regression, "random_state": seed}
    rf_params = {**hyperparams.random_forest, "random_state": seed}
    gb_params = {**hyperparams.gradient_boosting, "random_state": seed}
    xgb_params = {
        **hyperparams.xgboost,
        "random_state": seed,
    }
    if scale_pos_weight is not None and "scale_pos_weight" not in xgb_params:
        xgb_params["scale_pos_weight"] = scale_pos_weight

    return [
        CandidateModelSpec(
            key="logistic_regression",
            display_name="Logistic Regression",
            complexity_rank=1,
            pipeline=Pipeline(
                steps=[
                    (
                        "preprocessor",
                        build_preprocessor(
                            numeric_columns=schema.numeric_columns,
                            categorical_columns=schema.categorical_columns,
                            scale_numeric=True,
                        ),
                    ),
                    ("classifier", LogisticRegression(**lr_params)),
                ]
            ),
        ),
        CandidateModelSpec(
            key="random_forest",
            display_name="Random Forest",
            complexity_rank=2,
            pipeline=Pipeline(
                steps=[
                    (
                        "preprocessor",
                        build_preprocessor(
                            numeric_columns=schema.numeric_columns,
                            categorical_columns=schema.categorical_columns,
                            scale_numeric=False,
                        ),
                    ),
                    ("classifier", RandomForestClassifier(**rf_params)),
                ]
            ),
        ),
        CandidateModelSpec(
            key="gradient_boosting",
            display_name="Gradient Boosting",
            complexity_rank=3,
            pipeline=Pipeline(
                steps=[
                    (
                        "preprocessor",
                        build_preprocessor(
                            numeric_columns=schema.numeric_columns,
                            categorical_columns=schema.categorical_columns,
                            scale_numeric=False,
                        ),
                    ),
                    ("classifier", GradientBoostingClassifier(**gb_params)),
                ]
            ),
        ),
        CandidateModelSpec(
            key="xgboost",
            display_name="XGBoost",
            complexity_rank=4,
            pipeline=Pipeline(
                steps=[
                    (
                        "preprocessor",
                        build_preprocessor(
                            numeric_columns=schema.numeric_columns,
                            categorical_columns=schema.categorical_columns,
                            scale_numeric=False,
                        ),
                    ),
                    ("classifier", XGBClassifier(**xgb_params)),
                ]
            ),
        ),
    ]
