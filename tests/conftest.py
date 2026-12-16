"""Shared pytest fixtures for Phase 1 unit and ML pipeline tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_platform.config.settings import (
    CandidateHyperparamsConfig,
    FeatureConfig,
    MlflowConfig,
    SelectionConfig,
    SplitConfig,
    TrainingConfig,
    ValidationConfig,
)
from ml_platform.data.schema import DatasetSchema


def make_synthetic_churn_df(n_rows: int = 180, seed: int = 42) -> pd.DataFrame:
    """Create a deterministic synthetic Telco-like churn DataFrame."""
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 72, size=n_rows)
    monthly = np.round(rng.uniform(20.0, 110.0, size=n_rows), 2)
    total_vals: list[str] = []
    for t, m in zip(tenure, monthly, strict=True):
        if t == 0:
            total_vals.append(" ")
        else:
            total_vals.append(f"{t * m:.2f}")

    contracts = rng.choice(
        ["Month-to-month", "One year", "Two year"], size=n_rows, p=[0.55, 0.25, 0.20]
    )
    internet = rng.choice(["Fiber optic", "DSL", "No"], size=n_rows, p=[0.45, 0.35, 0.20])

    # Signal correlated with contract & tenure so models achieve meaningful PR-AUC/Recall
    logits = (
        -0.04 * tenure
        + 0.02 * monthly
        + np.where(contracts == "Month-to-month", 1.1, -0.8)
        + np.where(internet == "Fiber optic", 0.5, -0.3)
        + rng.normal(0.0, 0.4, size=n_rows)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    churn = np.where(probs > 0.52, "Yes", "No")

    # Guarantee both classes exist even for small n_rows
    churn[0] = "Yes"
    churn[1] = "No"

    return pd.DataFrame(
        {
            "customerID": [f"CUST-{i:05d}" for i in range(n_rows)],
            "gender": rng.choice(["Male", "Female"], size=n_rows),
            "SeniorCitizen": rng.choice([0, 1], size=n_rows, p=[0.84, 0.16]),
            "Partner": rng.choice(["Yes", "No"], size=n_rows),
            "Dependents": rng.choice(["Yes", "No"], size=n_rows),
            "tenure": tenure,
            "PhoneService": rng.choice(["Yes", "No"], size=n_rows, p=[0.9, 0.1]),
            "MultipleLines": rng.choice(["Yes", "No", "No phone service"], size=n_rows),
            "InternetService": internet,
            "OnlineSecurity": rng.choice(["Yes", "No", "No internet service"], size=n_rows),
            "OnlineBackup": rng.choice(["Yes", "No", "No internet service"], size=n_rows),
            "DeviceProtection": rng.choice(["Yes", "No", "No internet service"], size=n_rows),
            "TechSupport": rng.choice(["Yes", "No", "No internet service"], size=n_rows),
            "StreamingTV": rng.choice(["Yes", "No", "No internet service"], size=n_rows),
            "StreamingMovies": rng.choice(["Yes", "No", "No internet service"], size=n_rows),
            "Contract": contracts,
            "PaperlessBilling": rng.choice(["Yes", "No"], size=n_rows),
            "PaymentMethod": rng.choice(
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                size=n_rows,
            ),
            "MonthlyCharges": monthly,
            "TotalCharges": total_vals,
            "Churn": churn,
        }
    )


@pytest.fixture()
def synthetic_churn_df() -> pd.DataFrame:
    return make_synthetic_churn_df(n_rows=180, seed=42)


@pytest.fixture()
def default_schema() -> DatasetSchema:
    return DatasetSchema.from_feature_config(FeatureConfig())


@pytest.fixture()
def fast_training_config(tmp_path: Path, synthetic_churn_df: pd.DataFrame) -> TrainingConfig:
    dataset_path = tmp_path / "churn.csv"
    synthetic_churn_df.to_csv(dataset_path, index=False)
    return TrainingConfig(
        seed=42,
        dataset_path=dataset_path,
        output_dir=tmp_path / "artifacts",
        split=SplitConfig(test_size=0.2, cv_folds=3, stratify=True),
        validation=ValidationConfig(
            min_rows=50, max_missing_fraction_per_column=0.3, fail_on_warnings=False
        ),
        features=FeatureConfig(),
        models=CandidateHyperparamsConfig(
            logistic_regression={"alpha": 1.0, "max_iter": 500, "class_weight": "balanced"},
            random_forest={
                "n_estimators": 20,
                "max_depth": 5,
                "class_weight": "balanced",
                "n_jobs": 1,
            },
            gradient_boosting={"n_estimators": 20, "learning_rate": 0.1, "max_depth": 3},
            xgboost={
                "n_estimators": 20,
                "learning_rate": 0.1,
                "max_depth": 3,
                "eval_metric": "aucpr",
                "n_jobs": 1,
            },
        ),
        selection=SelectionConfig(min_recall_floor=0.30),
        mlflow=MlflowConfig(enabled=False),
    )
