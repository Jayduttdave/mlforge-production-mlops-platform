"""Bounded SQLite monitoring store for rolling prediction aggregates and drift windows."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ml_platform.config.settings import FeatureConfig

FEATURE_COLUMNS: tuple[str, ...] = tuple(
    FeatureConfig().numeric_columns + FeatureConfig().categorical_columns
)

logger = logging.getLogger("ml_platform.monitoring.store")


class MonitoringStoreError(RuntimeError):
    """Raised when monitoring telemetry storage cannot read or persist observations."""


@dataclass(frozen=True)
class MonitoringSummary:
    """Aggregate prediction statistics returned by /api/v1/monitoring/summary."""

    total_predictions: int
    positive_predictions: int
    negative_predictions: int
    positive_rate: float
    average_latency_ms: float
    average_batch_size: float
    window_size: int
    current_window_count: int
    model_name: str
    model_version: str


class BoundedMonitoringStore:
    """Thread-safe bounded SQLite ring-buffer storing anonymized feature snapshots and outcomes."""

    def __init__(
        self,
        db_path: Path,
        max_records: int = 5000,
        timeout_seconds: float = 5.0,
    ) -> None:
        self._db_path = db_path
        self._max_records = max_records
        self._timeout_seconds = timeout_seconds
        self._lock = threading.Lock()
        self._degraded = False
        self._closed = False
        self._init_schema_safely()

    @property
    def is_degraded(self) -> bool:
        return self._degraded

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self._db_path,
            timeout=self._timeout_seconds,
            check_same_thread=False,
        )
        busy_ms = max(100, int(self._timeout_seconds * 1000))
        conn.execute(f"PRAGMA busy_timeout = {busy_ms};")
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema_safely(self) -> None:
        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock, closing(self._connect()) as conn, conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS prediction_observations (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp_utc TEXT NOT NULL,
                        model_name TEXT NOT NULL,
                        model_version TEXT NOT NULL,
                        endpoint TEXT NOT NULL,
                        batch_size INTEGER NOT NULL,
                        latency_ms REAL NOT NULL,
                        probability REAL NOT NULL,
                        prediction INTEGER NOT NULL,
                        features_json TEXT NOT NULL
                    )
                    """
                )
                conn.commit()
            self._degraded = False
        except (sqlite3.Error, OSError) as exc:
            self._degraded = True
            logger.error(
                "monitoring_store_init_failed",
                extra={"error_code": type(exc).__name__},
            )

    def _ensure_ready(self) -> None:
        if self._closed:
            raise MonitoringStoreError("Monitoring store has already been closed.")
        if self._degraded:
            self._init_schema_safely()
            if self._degraded:
                raise MonitoringStoreError("Monitoring store is currently unavailable.")

    def record_predictions(
        self,
        model_name: str,
        model_version: str,
        endpoint: str,
        batch_size: int,
        latency_ms: float,
        feature_rows: list[dict[str, Any]],
        probabilities: list[float],
        predictions: list[int],
    ) -> None:
        """Persist anonymized predictive features and prediction outcomes with retention cap."""
        self._ensure_ready()
        now_utc = datetime.now(UTC).isoformat()
        rows_to_insert: list[tuple[Any, ...]] = []
        for feat_row, prob, pred in zip(feature_rows, probabilities, predictions, strict=True):
            # Strict allowlist: never store customerID or non-feature metadata
            sanitized_features = {col: feat_row.get(col) for col in FEATURE_COLUMNS}
            rows_to_insert.append(
                (
                    now_utc,
                    model_name,
                    model_version,
                    endpoint,
                    batch_size,
                    float(latency_ms),
                    float(prob),
                    int(pred),
                    json.dumps(sanitized_features),
                )
            )

        try:
            with self._lock, closing(self._connect()) as conn, conn:
                conn.executemany(
                    """
                    INSERT INTO prediction_observations (
                        timestamp_utc, model_name, model_version, endpoint,
                        batch_size, latency_ms, probability, prediction, features_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows_to_insert,
                )
                # Enforce bounded retention so monitoring storage never grows unboundedly
                conn.execute(
                    """
                    DELETE FROM prediction_observations
                    WHERE id NOT IN (
                        SELECT id FROM prediction_observations
                        ORDER BY id DESC
                        LIMIT ?
                    )
                    """,
                    (self._max_records,),
                )
                conn.commit()
            self._degraded = False
        except (sqlite3.Error, OSError) as exc:
            self._degraded = True
            raise MonitoringStoreError(
                "Failed to persist prediction monitoring telemetry."
            ) from exc

    def get_summary(
        self,
        window_size: int,
        default_model_name: str,
        default_model_version: str,
    ) -> MonitoringSummary:
        """Compute aggregate statistics over the bounded monitoring store and rolling window."""
        self._ensure_ready()
        try:
            with self._lock, closing(self._connect()) as conn, conn:
                total_row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total_count,
                        COALESCE(SUM(CASE WHEN prediction = 1 THEN 1 ELSE 0 END), 0) AS pos_count,
                        COALESCE(SUM(CASE WHEN prediction = 0 THEN 1 ELSE 0 END), 0) AS neg_count,
                        COALESCE(AVG(latency_ms), 0.0) AS avg_latency,
                        COALESCE(AVG(batch_size), 0.0) AS avg_batch
                    FROM prediction_observations
                    """
                ).fetchone()

                window_count_row = conn.execute(
                    """
                    SELECT COUNT(*) FROM (
                        SELECT id FROM prediction_observations ORDER BY id DESC LIMIT ?
                    )
                    """,
                    (window_size,),
                ).fetchone()

                latest_model_row = conn.execute(
                    """
                    SELECT model_name, model_version
                    FROM prediction_observations
                    ORDER BY id DESC
                    LIMIT 1
                    """
                ).fetchone()
            self._degraded = False
        except (sqlite3.Error, OSError) as exc:
            self._degraded = True
            raise MonitoringStoreError("Failed to query monitoring summary.") from exc

        total_predictions = int(total_row[0]) if total_row else 0
        positive_predictions = int(total_row[1]) if total_row else 0
        negative_predictions = int(total_row[2]) if total_row else 0
        avg_latency = round(float(total_row[3]), 3) if total_row else 0.0
        avg_batch = round(float(total_row[4]), 3) if total_row else 0.0
        positive_rate = (
            round(positive_predictions / total_predictions, 6) if total_predictions > 0 else 0.0
        )
        current_window_count = int(window_count_row[0]) if window_count_row else 0

        model_name = str(latest_model_row[0]) if latest_model_row else default_model_name
        model_version = str(latest_model_row[1]) if latest_model_row else default_model_version

        return MonitoringSummary(
            total_predictions=total_predictions,
            positive_predictions=positive_predictions,
            negative_predictions=negative_predictions,
            positive_rate=positive_rate,
            average_latency_ms=avg_latency,
            average_batch_size=avg_batch,
            window_size=window_size,
            current_window_count=current_window_count,
            model_name=model_name,
            model_version=model_version,
        )

    def get_recent_window(self, window_size: int) -> tuple[pd.DataFrame, NDArray[np.float64]]:
        """Return recent anonymized feature DataFrame and probability array for drift checks."""
        self._ensure_ready()
        try:
            with self._lock, closing(self._connect()) as conn, conn:
                rows = conn.execute(
                    """
                    SELECT features_json, probability
                    FROM prediction_observations
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (window_size,),
                ).fetchall()
            self._degraded = False
        except (sqlite3.Error, OSError) as exc:
            self._degraded = True
            raise MonitoringStoreError("Failed to query recent monitoring window.") from exc

        if not rows:
            return pd.DataFrame(columns=list(FEATURE_COLUMNS)), np.asarray([], dtype=float)

        try:
            feature_dicts = [json.loads(r[0]) for r in rows]
            probs = np.asarray([float(r[1]) for r in rows], dtype=float)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._degraded = True
            raise MonitoringStoreError(
                "Corrupted monitoring telemetry record encountered."
            ) from exc

        df = pd.DataFrame(feature_dicts).loc[:, list(FEATURE_COLUMNS)]
        return df, probs

    def close(self) -> None:
        """Checkpoint SQLite WAL cleanly during graceful shutdown."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._degraded or not self._db_path.exists():
                return
            try:
                with closing(self._connect()) as conn:
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except (sqlite3.Error, OSError):
                logger.warning("monitoring_store_close_checkpoint_skipped")
