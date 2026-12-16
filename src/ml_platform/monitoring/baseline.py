"""Reference baseline generation and serialization for drift monitoring."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from ml_platform.config.settings import EnvSettings, load_training_config
from ml_platform.data.ingestion import load_dataset
from ml_platform.data.schema import DatasetSchema, separate_features_and_target
from ml_platform.features.preprocessing import ChurnDataCleaner
from ml_platform.utils.reproducibility import compute_file_sha256

logger = logging.getLogger("ml_platform.monitoring.baseline")


class NumericalFeatureBaseline(BaseModel):
    """Reference distribution statistics and quantile cutpoints for a numeric feature."""

    model_config = ConfigDict(extra="forbid")

    mean: float
    std: float
    min: float
    max: float
    quantiles: dict[str, float]
    cut_points: list[float]
    bin_proportions: list[float]


class CategoricalFeatureBaseline(BaseModel):
    """Reference category counts and proportions for a categorical feature."""

    model_config = ConfigDict(extra="forbid")

    frequencies: dict[str, int]
    proportions: dict[str, float]


class PredictionBaseline(BaseModel):
    """Reference model prediction probability distribution."""

    model_config = ConfigDict(extra="forbid")

    positive_rate: float
    mean_probability: float
    cut_points: list[float]
    bin_proportions: list[float]


class ReferenceBaseline(BaseModel):
    """Versioned training reference baseline artifact used for drift detection."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    dataset_sha256: str
    model_name: str
    model_version: str
    generated_at_utc: str
    row_count: int
    feature_names: list[str]
    numeric_features: dict[str, NumericalFeatureBaseline]
    categorical_features: dict[str, CategoricalFeatureBaseline]
    prediction_baseline: PredictionBaseline


def _compute_numeric_histogram(
    values: NDArray[np.float64],
    num_bins: int,
) -> tuple[list[float], list[float]]:
    clean = values[~np.isnan(values)]
    if clean.size == 0:
        return [], [1.0]

    quantile_grid = np.linspace(0.0, 1.0, num_bins + 1)
    edges = np.quantile(clean, quantile_grid)
    # Deduplicate inner cutpoints in case of discrete/zero-inflated distributions
    inner_cuts = sorted({float(x) for x in edges[1:-1]})
    full_edges = [-np.inf, *inner_cuts, np.inf]
    counts, _ = np.histogram(clean, bins=full_edges)
    proportions = (counts / clean.size).astype(float).tolist()
    return inner_cuts, [round(float(p), 8) for p in proportions]


def generate_reference_baseline(
    df: pd.DataFrame,
    schema: DatasetSchema,
    model_pipeline: Any,
    dataset_sha256: str,
    model_name: str,
    model_version: str,
    psi_bins: int = 10,
    decision_threshold: float = 0.50,
) -> ReferenceBaseline:
    """Compute immutable numerical, categorical, and prediction baselines from training data."""
    X_raw, _ = separate_features_and_target(df, schema=schema)
    cleaner = ChurnDataCleaner(
        numeric_columns=schema.numeric_columns,
        categorical_columns=schema.categorical_columns,
    )
    cleaned = cleaner.transform(X_raw)

    numeric_baselines: dict[str, NumericalFeatureBaseline] = {}
    for col in schema.numeric_columns:
        series = pd.to_numeric(cleaned[col], errors="coerce").dropna()
        arr = series.to_numpy(dtype=float)
        cut_points, bin_props = _compute_numeric_histogram(arr, num_bins=psi_bins)
        quantiles = {
            "q10": round(float(np.quantile(arr, 0.10)), 6),
            "q25": round(float(np.quantile(arr, 0.25)), 6),
            "q50": round(float(np.quantile(arr, 0.50)), 6),
            "q75": round(float(np.quantile(arr, 0.75)), 6),
            "q90": round(float(np.quantile(arr, 0.90)), 6),
        }
        numeric_baselines[col] = NumericalFeatureBaseline(
            mean=round(float(np.mean(arr)), 6),
            std=round(float(np.std(arr)), 6),
            min=round(float(np.min(arr)), 6),
            max=round(float(np.max(arr)), 6),
            quantiles=quantiles,
            cut_points=cut_points,
            bin_proportions=bin_props,
        )

    categorical_baselines: dict[str, CategoricalFeatureBaseline] = {}
    for col in schema.categorical_columns:
        series = cleaned[col].fillna("__missing__").astype(str)
        counts_dict = {str(k): int(v) for k, v in series.value_counts().items()}
        total = max(sum(counts_dict.values()), 1)
        props_dict = {k: round(v / total, 8) for k, v in counts_dict.items()}
        categorical_baselines[col] = CategoricalFeatureBaseline(
            frequencies=counts_dict,
            proportions=props_dict,
        )

    probs = np.asarray(model_pipeline.predict_proba(X_raw)[:, 1], dtype=float)
    pred_cuts, pred_props = _compute_numeric_histogram(probs, num_bins=psi_bins)
    pred_baseline = PredictionBaseline(
        positive_rate=round(float(np.mean(probs >= decision_threshold)), 6),
        mean_probability=round(float(np.mean(probs)), 6),
        cut_points=pred_cuts,
        bin_proportions=pred_props,
    )

    return ReferenceBaseline(
        dataset_sha256=dataset_sha256,
        model_name=model_name,
        model_version=model_version,
        generated_at_utc=datetime.now(UTC).isoformat(),
        row_count=len(X_raw),
        feature_names=list(schema.feature_columns),
        numeric_features=numeric_baselines,
        categorical_features=categorical_baselines,
        prediction_baseline=pred_baseline,
    )


def save_reference_baseline(baseline: ReferenceBaseline, output_path: Path) -> Path:
    """Persist reference baseline JSON deterministically."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(baseline.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    return output_path


def load_reference_baseline(path: Path) -> ReferenceBaseline:
    """Load and validate a reference baseline JSON artifact from disk."""
    if not path.is_file():
        raise FileNotFoundError(f"Reference baseline file not found: {path}")
    return ReferenceBaseline.model_validate_json(path.read_text(encoding="utf-8"))


def build_baseline_from_config(
    config_path: Path = Path("configs/training/default.yaml"),
) -> Path:
    """Generate and save reference baseline from configured dataset and MLflow/local model."""
    env_settings = EnvSettings()
    resolved_cfg = config_path if config_path.is_file() else None
    cfg = load_training_config(config_path=resolved_cfg, env_settings=env_settings)

    df = load_dataset(cfg.dataset_path)
    dataset_sha256 = compute_file_sha256(cfg.dataset_path)
    schema = DatasetSchema.from_feature_config(cfg.features)

    model_name = cfg.serving.model_name
    model_version = "local"
    model_pipeline: Any
    try:
        mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
        client = mlflow.MlflowClient(tracking_uri=cfg.mlflow.tracking_uri)
        mv = client.get_model_version_by_alias(model_name, cfg.serving.model_alias)
        model_version = str(mv.version)
        model_pipeline = mlflow.sklearn.load_model(
            f"models:/{model_name}@{cfg.serving.model_alias}"
        )
    except Exception:
        local_model_path = cfg.output_dir / "models" / "best_model.joblib"
        if not local_model_path.is_file():
            raise
        logger.warning("MLflow model unavailable; falling back to %s", local_model_path)
        model_pipeline = joblib.load(local_model_path)

    baseline = generate_reference_baseline(
        df=df,
        schema=schema,
        model_pipeline=model_pipeline,
        dataset_sha256=dataset_sha256,
        model_name=model_name,
        model_version=model_version,
        psi_bins=cfg.monitoring.psi_bins,
        decision_threshold=cfg.serving.decision_threshold,
    )
    saved = save_reference_baseline(baseline, cfg.monitoring.baseline_path)
    logger.info(
        "Saved reference baseline to %s (rows=%d, sha256=%s, model=%s v%s)",
        saved,
        baseline.row_count,
        baseline.dataset_sha256[:12],
        baseline.model_name,
        baseline.model_version,
    )
    return saved


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Generate Phase 7 reference drift baseline.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/training/default.yaml"),
    )
    args = parser.parse_args()
    build_baseline_from_config(config_path=args.config)


if __name__ == "__main__":
    main()
