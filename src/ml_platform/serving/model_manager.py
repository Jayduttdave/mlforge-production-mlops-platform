"""MLflow Model Registry loader, startup validator, and thread-safe inference wrapper."""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from numpy.typing import NDArray

from ml_platform.serving.schemas import EXAMPLE_CHURN_FEATURES, FEATURE_COLUMNS

logger = logging.getLogger("ml_platform.serving.model_manager")


class ModelNotLoadedError(RuntimeError):
    """Raised when inference or metadata is requested before a model is loaded."""


class ModelLoadError(RuntimeError):
    """Raised when loading or validating the MLflow model fails."""


class PredictionError(RuntimeError):
    """Raised when model inference fails on validated inputs."""


@dataclass(frozen=True)
class LoadedModelMetadata:
    """Non-sensitive metadata captured at startup when loading from MLflow Registry."""

    model_name: str
    alias: str
    version: str
    run_id: str
    model_uri: str
    model_type: str
    dataset_sha256: str | None
    signature_inputs: tuple[str, ...]
    loaded_at_utc: str
    load_time_ms: float


class ModelManager:
    """Manages lifecycle, metadata, and inference for a single MLflow-registered pipeline."""

    def __init__(
        self,
        tracking_uri: str,
        model_name: str,
        model_alias: str,
        load_timeout_seconds: float = 30.0,
    ) -> None:
        self._tracking_uri = tracking_uri
        self._model_name = model_name
        self._model_alias = model_alias
        self._load_timeout_seconds = load_timeout_seconds
        self._model: Any | None = None
        self._metadata: LoadedModelMetadata | None = None
        self._last_error: str | None = None

    @property
    def model_uri(self) -> str:
        """Dynamically construct the registry alias URI (never from client input)."""
        return f"models:/{self._model_name}@{self._model_alias}"

    @property
    def is_ready(self) -> bool:
        return self._model is not None and self._metadata is not None

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def metadata(self) -> LoadedModelMetadata:
        if self._metadata is None:
            raise ModelNotLoadedError("Model has not been loaded yet.")
        return self._metadata

    def load(self) -> LoadedModelMetadata:
        """Load the MLflow registered model once with a bounded timeout and validation."""
        uri = self.model_uri
        logger.info("Loading MLflow model from URI '%s'", uri)
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlflow-loader")
        future = executor.submit(self._load_sync)
        try:
            meta = future.result(timeout=self._load_timeout_seconds)
            executor.shutdown(wait=True)
            return meta
        except FuturesTimeoutError as exc:
            executor.shutdown(wait=False, cancel_futures=True)
            self._model = None
            self._metadata = None
            self._last_error = f"Timed out loading model '{uri}'."
            logger.error(
                "Timed out loading MLflow model '%s' after %.2fs",
                uri,
                self._load_timeout_seconds,
            )
            raise ModelLoadError(self._last_error) from exc
        except Exception:
            executor.shutdown(wait=True)
            raise

    def close(self) -> None:
        """Release model references during graceful shutdown."""
        self._model = None
        self._metadata = None

    def _load_sync(self) -> LoadedModelMetadata:
        start = time.perf_counter()
        uri = self.model_uri
        try:
            os.environ.setdefault(
                "MLFLOW_HTTP_REQUEST_TIMEOUT",
                str(max(1, int(self._load_timeout_seconds))),
            )
            mlflow.set_tracking_uri(self._tracking_uri)
            client = MlflowClient(tracking_uri=self._tracking_uri)
            model_version = client.get_model_version_by_alias(
                name=self._model_name,
                alias=self._model_alias,
            )

            model_info = mlflow.models.get_model_info(uri)
            signature_inputs = self._extract_signature_inputs(model_info)

            loaded_model = mlflow.sklearn.load_model(uri)
            self._validate_loaded_model(loaded_model, signature_inputs)

            model_type = self._resolve_model_type(loaded_model)
            dataset_sha256 = self._resolve_dataset_sha256(
                client=client,
                version_tags=dict(model_version.tags or {}),
                run_id=str(model_version.run_id or ""),
            )
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

            meta = LoadedModelMetadata(
                model_name=self._model_name,
                alias=self._model_alias,
                version=str(model_version.version),
                run_id=str(model_version.run_id or ""),
                model_uri=uri,
                model_type=model_type,
                dataset_sha256=dataset_sha256,
                signature_inputs=signature_inputs,
                loaded_at_utc=datetime.now(UTC).isoformat(),
                load_time_ms=elapsed_ms,
            )
            self._model = loaded_model
            self._metadata = meta
            self._last_error = None
            logger.info(
                "Loaded model '%s' (alias=%s, version=%s, type=%s) in %.2f ms",
                meta.model_name,
                meta.alias,
                meta.version,
                meta.model_type,
                meta.load_time_ms,
            )
            return meta
        except ModelLoadError:
            self._model = None
            self._metadata = None
            raise
        except Exception as exc:
            self._model = None
            self._metadata = None
            self._last_error = f"Failed to load model '{uri}'."
            logger.exception("Failed to load MLflow model from '%s'", uri)
            raise ModelLoadError(self._last_error) from exc

    def predict_proba_batch(self, df: pd.DataFrame) -> NDArray[np.float64]:
        """Score a validated feature DataFrame through the loaded sklearn Pipeline."""
        if not self.is_ready or self._model is None:
            raise ModelNotLoadedError("Model is not loaded and ready for inference.")

        try:
            ordered_df = df.loc[:, list(FEATURE_COLUMNS)].copy()
            if hasattr(self._model, "predict_proba"):
                proba = np.asarray(self._model.predict_proba(ordered_df), dtype=float)
                if proba.ndim != 2 or proba.shape[1] < 2:
                    raise PredictionError("Model returned unexpected probability shape.")
                pos_proba: NDArray[np.float64] = proba[:, 1]
            else:
                preds = np.asarray(self._model.predict(ordered_df), dtype=float)
                pos_proba = preds

            if np.any(np.isnan(pos_proba)) or np.any((pos_proba < 0.0) | (pos_proba > 1.0)):
                raise PredictionError("Model produced invalid probability values.")
            return pos_proba
        except PredictionError:
            raise
        except Exception as exc:
            logger.exception("Prediction execution failed.")
            raise PredictionError("Prediction failed during model inference.") from exc

    @staticmethod
    def _extract_signature_inputs(model_info: Any) -> tuple[str, ...]:
        signature = getattr(model_info, "signature", None)
        if signature is None or getattr(signature, "inputs", None) is None:
            raise ModelLoadError("Loaded MLflow model is missing a required input signature.")
        return tuple(str(col.name) for col in signature.inputs.inputs)

    @staticmethod
    def _validate_loaded_model(model: Any, signature_inputs: tuple[str, ...]) -> None:
        if not hasattr(model, "predict") and not hasattr(model, "predict_proba"):
            raise ModelLoadError("Loaded object does not implement predict/predict_proba.")
        if set(signature_inputs) != set(FEATURE_COLUMNS):
            raise ModelLoadError(
                "Model signature inputs do not match expected 19 predictive features."
            )

        sample_df = pd.DataFrame([EXAMPLE_CHURN_FEATURES]).loc[:, list(FEATURE_COLUMNS)]
        if hasattr(model, "predict_proba"):
            probs = np.asarray(model.predict_proba(sample_df), dtype=float)
            if probs.shape != (1, 2) or np.any(np.isnan(probs)):
                raise ModelLoadError("Startup validation produced invalid probability shape.")
            pos = float(probs[0, 1])
            if not 0.0 <= pos <= 1.0:
                raise ModelLoadError("Startup validation produced out-of-range probability.")
        else:
            preds = np.asarray(model.predict(sample_df))
            if preds.shape != (1,):
                raise ModelLoadError("Startup validation produced invalid prediction shape.")

    @staticmethod
    def _resolve_model_type(model: Any) -> str:
        named_steps = getattr(model, "named_steps", None)
        if isinstance(named_steps, dict) and "classifier" in named_steps:
            return type(named_steps["classifier"]).__name__
        return type(model).__name__

    @staticmethod
    def _resolve_dataset_sha256(
        client: MlflowClient,
        version_tags: dict[str, str],
        run_id: str,
    ) -> str | None:
        if "dataset_sha256" in version_tags:
            return version_tags["dataset_sha256"]
        if run_id:
            run = client.get_run(run_id)
            sha = run.data.params.get("dataset_sha256")
            return str(sha) if sha is not None else None
        return None
