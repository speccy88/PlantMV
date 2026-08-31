from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from plant_energy_modeler.errors import ModelingError
from plant_energy_modeler.metrics import (
    CoefficientSign,
    ComparisonRow,
    ModelMethod,
    ModelPeriod,
    PredictionMetrics,
    coefficient_sign,
    comparison_row,
    prediction_metrics,
)


def test_prediction_metrics_match_hand_calculation_including_durbin_watson() -> None:
    actual = np.array([10.0, 12.0, 14.0, 16.0])
    predicted = np.array([9.0, 13.0, 13.0, 18.0])

    result = prediction_metrics(actual, predicted)

    # residuals = [1, -1, 1, -2], SSE = 7, SST = 20, and
    # sum(diff(residual)^2) = 17.
    assert result.row_count == 4
    assert result.r_squared == pytest.approx(1.0 - 7.0 / 20.0)
    assert result.rmse_prediction == pytest.approx(np.sqrt(7.0 / 4.0))
    assert result.cv_rmse_prediction_pct == pytest.approx(100.0 * np.sqrt(7.0 / 4.0) / 13.0)
    assert result.residual_bias_actual_minus_predicted == pytest.approx(-0.25)
    assert result.durbin_watson == pytest.approx(17.0 / 7.0)
    assert result.unavailable_reasons == []

    row = comparison_row(ModelMethod.OLS, ModelPeriod.TRAIN, result)
    assert row.model_dump() == {
        "method": ModelMethod.OLS,
        "period": ModelPeriod.TRAIN,
        "row_count": 4,
        "r_squared": pytest.approx(0.65),
        "rmse_prediction": pytest.approx(np.sqrt(7.0 / 4.0)),
        "cv_rmse_prediction_pct": pytest.approx(100.0 * np.sqrt(7.0 / 4.0) / 13.0),
        "residual_bias_actual_minus_predicted": pytest.approx(-0.25),
        "durbin_watson": pytest.approx(17.0 / 7.0),
    }


def test_prediction_metrics_explain_zero_mean_and_perfect_residual_undefined_values() -> None:
    result = prediction_metrics(
        np.array([-1.0, 1.0]),
        np.array([-1.0, 1.0]),
    )

    assert result.r_squared == pytest.approx(1.0)
    assert result.rmse_prediction == 0.0
    assert result.cv_rmse_prediction_pct is None
    assert result.residual_bias_actual_minus_predicted == 0.0
    assert result.durbin_watson is None
    assert result.unavailable_reasons == [
        "CV(RMSE) is unavailable because mean actual is not positive",
        "Durbin-Watson is unavailable because all residuals are zero",
    ]


@pytest.mark.parametrize(
    ("actual", "predicted", "expected_dw"),
    [
        (np.array([5.0]), np.array([4.0]), 0.0),
        (np.array([3.0, 3.0]), np.array([2.0, 4.0]), 2.0),
    ],
)
def test_prediction_r_squared_is_explicitly_unavailable_for_insufficient_or_constant_actual(
    actual: np.ndarray, predicted: np.ndarray, expected_dw: float
) -> None:
    result = prediction_metrics(actual, predicted)

    assert result.r_squared is None
    assert result.durbin_watson == pytest.approx(expected_dw)
    assert result.unavailable_reasons == [
        "r_squared requires at least two nonconstant actual values"
    ]


def test_prediction_metrics_reject_mismatched_or_nonfinite_inputs() -> None:
    with pytest.raises(
        ModelingError,
        match=r"actual and predicted shapes differ: actual=\(2,\), predicted=\(1,\)",
    ):
        prediction_metrics(np.array([1.0, 2.0]), np.array([1.0]))

    with pytest.raises(ModelingError, match="predicted contains a non-finite value"):
        prediction_metrics(np.array([1.0, 2.0]), np.array([1.0, np.inf]))


def test_prediction_metric_contract_cannot_store_nan() -> None:
    with pytest.raises(
        ValidationError,
        match="metric values must be finite or null with an unavailable reason",
    ):
        PredictionMetrics(
            row_count=2,
            r_squared=np.nan,
            rmse_prediction=0.0,
            cv_rmse_prediction_pct=None,
            residual_bias_actual_minus_predicted=0.0,
            durbin_watson=None,
        )


def test_comparison_row_contract_cannot_store_nan_or_infinity() -> None:
    for invalid in (np.nan, np.inf, -np.inf):
        with pytest.raises(
            ValidationError, match="comparison metric values must be finite or null"
        ):
            ComparisonRow(
                method=ModelMethod.OLS,
                period=ModelPeriod.TRAIN,
                row_count=2,
                r_squared=invalid,
                rmse_prediction=1.0,
                cv_rmse_prediction_pct=1.0,
                residual_bias_actual_minus_predicted=0.0,
                durbin_watson=2.0,
            )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (-0.01, CoefficientSign.NEGATIVE),
        (0.0, CoefficientSign.ZERO),
        (0.01, CoefficientSign.POSITIVE),
    ],
)
def test_coefficient_sign_has_no_hidden_tolerance(value: float, expected: CoefficientSign) -> None:
    assert coefficient_sign(value) == expected
