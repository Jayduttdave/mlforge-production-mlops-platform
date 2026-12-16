"""Pydantic v2 request and response schemas matching the Phase 2 MLflow model contract."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

FEATURE_COLUMNS: tuple[str, ...] = (
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
)

EXAMPLE_CHURN_FEATURES: dict[str, Any] = {
    "tenure": 12,
    "MonthlyCharges": 70.35,
    "TotalCharges": 844.20,
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
}


class ChurnFeaturesRequest(BaseModel):
    """Exact 19 predictive features from the Telco Churn MLflow signature.

    Explicitly excludes `customerID` and `Churn` and forbids extra unexpected fields.
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"example": EXAMPLE_CHURN_FEATURES},
    )

    tenure: int = Field(..., ge=0, le=1200, description="Customer tenure in months.")
    MonthlyCharges: float = Field(..., gt=0.0, le=100000.0, description="Monthly charge amount.")
    TotalCharges: float | int | str | None = Field(
        ...,
        description="Cumulative charges; numeric >= 0 or blank string/null for tenure=0.",
    )
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1] = Field(
        ..., description="Senior citizen binary indicator (0 or 1)."
    )
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ]

    @field_validator("SeniorCitizen", mode="before")
    @classmethod
    def _reject_bool_for_senior_citizen(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("SeniorCitizen must be integer 0 or 1, not boolean.")
        return value

    @field_validator("tenure", mode="before")
    @classmethod
    def _reject_bool_for_tenure(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("tenure must be an integer, not boolean.")
        return value

    @field_validator("MonthlyCharges")
    @classmethod
    def _validate_finite_monthly_charges(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("MonthlyCharges must be finite.")
        return value

    @field_validator("TotalCharges")
    @classmethod
    def _validate_total_charges(cls, value: float | int | str | None) -> float | int | str | None:
        if isinstance(value, bool):
            raise ValueError("TotalCharges must be numeric, blank string, or null.")
        if value is None:
            return None
        if isinstance(value, str):
            if len(value) > 64:
                raise ValueError("TotalCharges string exceeds maximum allowed length (64).")
            stripped = value.strip()
            if stripped == "":
                return value
            try:
                parsed = float(stripped)
            except ValueError as exc:
                raise ValueError("TotalCharges string must be numeric or blank.") from exc
            if not math.isfinite(parsed) or parsed < 0.0 or parsed > 1_000_000.0:
                raise ValueError("TotalCharges must be a finite number in [0, 1000000].")
            return value
        if not math.isfinite(float(value)) or float(value) < 0.0 or float(value) > 1_000_000.0:
            raise ValueError("TotalCharges must be a finite number in [0, 1000000].")
        return value


class BatchPredictRequest(BaseModel):
    """Batch prediction payload bounded by runtime max_batch_size."""

    model_config = ConfigDict(extra="forbid")

    instances: list[ChurnFeaturesRequest] = Field(
        ...,
        min_length=1,
        description="List of customer feature payloads to score.",
    )


class ModelReference(BaseModel):
    """Non-sensitive identity of the registered MLflow model used for scoring."""

    name: str
    alias: str
    version: str


class SinglePredictionResult(BaseModel):
    """Individual prediction item inside a batch response."""

    prediction: Literal[0, 1]
    prediction_label: Literal["No", "Yes"]
    probability: float = Field(..., ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    """Single customer churn prediction response."""

    prediction: Literal[0, 1]
    prediction_label: Literal["No", "Yes"]
    probability: float = Field(..., ge=0.0, le=1.0)
    model: ModelReference
    latency_ms: float = Field(..., ge=0.0)


class BatchPredictResponse(BaseModel):
    """Batch customer churn prediction response."""

    predictions: list[SinglePredictionResult]
    count: int = Field(..., ge=1)
    model: ModelReference
    latency_ms: float = Field(..., ge=0.0)


class ModelInfoResponse(BaseModel):
    """Non-sensitive metadata describing the loaded MLflow model."""

    model_name: str
    alias: str
    version: str
    run_id: str
    model_uri: str
    model_type: str
    dataset_sha256: str | None
    signature_inputs: list[str]
    loaded_at_utc: str
    status: Literal["loaded"]


class HealthResponse(BaseModel):
    """Liveness response indicating the API process is alive."""

    status: Literal["ok"]


class ReadyResponse(BaseModel):
    """Readiness response indicating the MLflow model is loaded and validated."""

    status: Literal["ready"]
    model_loaded: Literal[True]
    model_name: str
    alias: str
    version: str


class ServiceRootResponse(BaseModel):
    """Root metadata response for service discovery."""

    service: str
    version: str
    status: Literal["running"]


class ErrorResponse(BaseModel):
    """Sanitized structured error envelope omitting tracebacks and secrets."""

    error_code: str
    message: str
    request_id: str | None = None


class MonitoringSummaryResponse(BaseModel):
    """Aggregate rolling prediction telemetry returned by /api/v1/monitoring/summary."""

    status: Literal["ok", "degraded"] = "ok"
    total_predictions: int = Field(..., ge=0)
    positive_predictions: int = Field(..., ge=0)
    negative_predictions: int = Field(..., ge=0)
    positive_rate: float = Field(..., ge=0.0, le=1.0)
    average_latency_ms: float = Field(..., ge=0.0)
    average_batch_size: float = Field(..., ge=0.0)
    window_size: int = Field(..., ge=1)
    current_window_count: int = Field(..., ge=0)
    model_name: str
    model_version: str
