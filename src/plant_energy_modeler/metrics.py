"""Shared prediction metrics used for fair OLS/PLS comparison."""

from __future__ import annotations

from enum import StrEnum

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, field_validator
from statsmodels.stats.stattools import durbin_watson as statsmodels_durbin_watson

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ModelingError


class ModelMethod(StrEnum):
    OLS = "ols"
    PLS = "pls"


class ModelPeriod(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"


class CoefficientSign(StrEnum):
    NEGATIVE = "negative"
    ZERO = "zero"
    POSITIVE = "positive"


class PredictionMetrics(StrictModel):
    """Metrics whose denominator convention is identical for OLS and PLS."""

    row_count: int = Field(ge=1)
    r_squared: float | None
    rmse_prediction: float = Field(ge=0)
    cv_rmse_prediction_pct: float | None
    residual_bias_actual_minus_predicted: float
    durbin_watson: float | None
    unavailable_reasons: list[str] = Field(default_factory=list)

    @field_validator(
        "r_squared",
        "rmse_prediction",
        "cv_rmse_prediction_pct",
        "residual_bias_actual_minus_predicted",
        "durbin_watson",
    )
    @classmethod
    def values_must_be_finite(cls, value: float | None) -> float | None:
        if value is not None and not np.isfinite(value):
            raise ValueError("metric values must be finite or null with an unavailable reason")
        return value


class ComparisonRow(StrictModel):
    """One method/period row in the common prediction comparison table."""

    method: ModelMethod
    period: ModelPeriod
    row_count: int = Field(ge=1)
    r_squared: float | None
    rmse_prediction: float = Field(ge=0)
    cv_rmse_prediction_pct: float | None
    residual_bias_actual_minus_predicted: float
    durbin_watson: float | None

    @field_validator(
        "r_squared",
        "rmse_prediction",
        "cv_rmse_prediction_pct",
        "residual_bias_actual_minus_predicted",
        "durbin_watson",
    )
    @classmethod
    def values_must_be_finite(cls, value: float | None) -> float | None:
        if value is not None and not np.isfinite(value):
            raise ValueError("comparison metric values must be finite or null")
        return value


def _one_dimensional_finite(values: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ModelingError(f"{name} must be a nonempty one-dimensional float array")
    if not np.isfinite(array).all():
        raise ModelingError(f"{name} contains a non-finite value")
    return array


def coefficient_sign(value: float) -> CoefficientSign:
    """Return an explicit sign label without a hidden numerical tolerance."""

    if value > 0:
        return CoefficientSign.POSITIVE
    if value < 0:
        return CoefficientSign.NEGATIVE
    return CoefficientSign.ZERO


def prediction_metrics(
    actual: NDArray[np.float64], predicted: NDArray[np.float64]
) -> PredictionMetrics:
    """Calculate common prediction metrics with residual = actual - predicted."""

    y = _one_dimensional_finite(actual, "actual")
    y_hat = _one_dimensional_finite(predicted, "predicted")
    if y.shape != y_hat.shape:
        raise ModelingError(
            f"actual and predicted shapes differ: actual={y.shape}, predicted={y_hat.shape}"
        )

    residual = y - y_hat
    squared_error_sum = float(np.dot(residual, residual))
    rmse = float(np.sqrt(squared_error_sum / y.size))
    mean_actual = float(np.mean(y))
    unavailable: list[str] = []

    centered = y - mean_actual
    total_sum_squares = float(np.dot(centered, centered))
    if y.size < 2 or total_sum_squares == 0.0:
        r_squared = None
        unavailable.append("r_squared requires at least two nonconstant actual values")
    else:
        r_squared = float(1.0 - squared_error_sum / total_sum_squares)

    if mean_actual <= 0.0:
        cv_rmse = None
        unavailable.append("CV(RMSE) is unavailable because mean actual is not positive")
    else:
        cv_rmse = float(100.0 * rmse / mean_actual)

    if squared_error_sum == 0.0:
        dw = None
        unavailable.append("Durbin-Watson is unavailable because all residuals are zero")
    else:
        dw = float(statsmodels_durbin_watson(residual))

    return PredictionMetrics(
        row_count=int(y.size),
        r_squared=r_squared,
        rmse_prediction=rmse,
        cv_rmse_prediction_pct=cv_rmse,
        residual_bias_actual_minus_predicted=float(np.mean(residual)),
        durbin_watson=dw,
        unavailable_reasons=unavailable,
    )


def comparison_row(
    method: ModelMethod, period: ModelPeriod, metrics: PredictionMetrics
) -> ComparisonRow:
    """Copy only shared metrics into one comparison row."""

    return ComparisonRow(
        method=method,
        period=period,
        row_count=metrics.row_count,
        r_squared=metrics.r_squared,
        rmse_prediction=metrics.rmse_prediction,
        cv_rmse_prediction_pct=metrics.cv_rmse_prediction_pct,
        residual_bias_actual_minus_predicted=metrics.residual_bias_actual_minus_predicted,
        durbin_watson=metrics.durbin_watson,
    )
