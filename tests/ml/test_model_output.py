"""ML tests verifying serialized model output shape and prediction range."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from ml_platform.config.settings import TrainingConfig
from ml_platform.data.schema import DatasetSchema, separate_features_and_target
from ml_platform.training.train import run_training


def test_saved_model_predicts_valid_shapes_and_probabilities(
    fast_training_config: TrainingConfig,
    synthetic_churn_df: pd.DataFrame,
    default_schema: DatasetSchema,
) -> None:
    result = run_training(fast_training_config)
    loaded_pipeline = joblib.load(result.artifacts.model_path)

    X, _ = separate_features_and_target(synthetic_churn_df.iloc[:15], schema=default_schema)
    preds = loaded_pipeline.predict(X)
    probas = loaded_pipeline.predict_proba(X)

    assert preds.shape == (15,)
    assert probas.shape == (15, 2)
    assert set(np.unique(preds).tolist()).issubset({0, 1})
    assert np.all((probas >= 0.0) & (probas <= 1.0))
    assert np.allclose(probas.sum(axis=1), 1.0, atol=1e-5)
