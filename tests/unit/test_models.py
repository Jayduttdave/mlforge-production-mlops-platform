"""Unit tests for candidate model factory."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml_platform.config.settings import CandidateHyperparamsConfig
from ml_platform.data.schema import DatasetSchema, separate_features_and_target
from ml_platform.models.candidates import get_candidate_models


def test_all_candidate_models_fit_and_predict_valid_probabilities(
    synthetic_churn_df: pd.DataFrame,
    default_schema: DatasetSchema,
) -> None:
    X, y = separate_features_and_target(synthetic_churn_df, schema=default_schema)
    X_train, X_test = X.iloc[:130], X.iloc[130:]
    y_train = y[:130]

    hyperparams = CandidateHyperparamsConfig(
        logistic_regression={"alpha": 1.0, "max_iter": 500, "class_weight": "balanced"},
        random_forest={"n_estimators": 10, "max_depth": 4, "n_jobs": 1},
        gradient_boosting={"n_estimators": 10, "learning_rate": 0.1, "max_depth": 2},
        xgboost={"n_estimators": 10, "learning_rate": 0.1, "max_depth": 2, "n_jobs": 1},
    )
    candidates = get_candidate_models(
        schema=default_schema,
        hyperparams=hyperparams,
        seed=42,
        scale_pos_weight=2.0,
    )
    assert [c.key for c in candidates] == [
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
        "xgboost",
    ]

    for spec in candidates:
        spec.pipeline.fit(X_train, y_train)
        preds = spec.pipeline.predict(X_test)
        probas = spec.pipeline.predict_proba(X_test)
        assert preds.shape == (len(X_test),)
        assert probas.shape == (len(X_test), 2)
        assert set(np.unique(preds).tolist()).issubset({0, 1})
        assert np.all((probas >= 0.0) & (probas <= 1.0))
