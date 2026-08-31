"""PLS regression with train-only scaling and honest method-specific diagnostics."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import Field, field_validator
from sklearn.cross_decomposition import PLSRegression
from sklearn.exceptions import ConvergenceWarning

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ModelingError
from plant_energy_modeler.features import PERIOD_START_UTC
from plant_energy_modeler.metrics import (
    CoefficientSign,
    ModelPeriod,
    PredictionMetrics,
    coefficient_sign,
    prediction_metrics,
)
from plant_energy_modeler.modeling import SharedModelDataset

PLS_HQ_STATUS = "PLS candidate — Hydro-Québec method review required"
PLS_MAX_ITER = 500
PLS_TOLERANCE = 1e-6


class PLSCoefficient(StrictModel):
    term: str
    estimate_original_space: float
    sign: CoefficientSign
    vip: float = Field(ge=0)


class PLSScalingParameters(StrictModel):
    terms: list[str]
    x_center: list[float]
    x_scale_sample_std: list[float]
    y_center: float
    y_scale_sample_std: float
    standard_deviation_ddof: int = 1
    learned_from: str = "training_rows_only"

    @field_validator("x_center", "x_scale_sample_std")
    @classmethod
    def arrays_must_be_finite(cls, value: list[float]) -> list[float]:
        if not np.isfinite(np.asarray(value, dtype=float)).all():
            raise ValueError("PLS scaling arrays must be finite")
        return value


class PLSAlgorithmSettings(StrictModel):
    implementation: str = "sklearn.cross_decomposition.PLSRegression"
    component_count: int = Field(ge=1)
    scale: bool = True
    max_iter: int = PLS_MAX_ITER
    tolerance: float = PLS_TOLERANCE


class PLSRawSpaceParity(StrictModel):
    max_absolute_discrepancy: float = Field(ge=0)
    max_allowed_forward_error: float = Field(ge=0)
    machine_epsilon: float = Field(gt=0)
    safety_factor: float = Field(gt=0)
    operation_count_per_equation: int = Field(ge=1)
    bound: str = (
        "safety_factor * gamma(operation_count) * max(1, raw_equation_magnitude + "
        "centered_equation_magnitude)"
    )
    all_rows_within_bound: bool = True


class PLSResultSummary(StrictModel):
    method: str = "pls"
    method_acceptance_status: str = PLS_HQ_STATUS
    inference_limitation: str = (
        "Ordinary OLS coefficient significance inference is not calculated for PLS; VIP is an "
        "importance diagnostic, not a substitute."
    )
    algorithm: PLSAlgorithmSettings
    conventional_intercept_original_space: float
    coefficients: list[PLSCoefficient]
    scaling: PLSScalingParameters
    train_prediction_metrics: PredictionMetrics
    validation_prediction_metrics: PredictionMetrics
    coefficient_signs: dict[str, CoefficientSign]
    fit_warnings: list[str] = Field(default_factory=list)
    raw_space_prediction_parity: PLSRawSpaceParity


@dataclass(frozen=True)
class PLSFit:
    summary: PLSResultSummary
    train_predictions: NDArray[np.float64]
    train_residuals: NDArray[np.float64]
    validation_predictions: NDArray[np.float64]
    validation_residuals: NDArray[np.float64]
    terms_table: pd.DataFrame
    scores_table: pd.DataFrame
    components_table: pd.DataFrame


def calculate_vip(
    x_scores: NDArray[np.float64],
    x_weights: NDArray[np.float64],
    y_loadings: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Calculate standard VIP from component Y sums of squares and normalized X weights."""

    scores = np.asarray(x_scores, dtype=np.float64)
    weights = np.asarray(x_weights, dtype=np.float64)
    loadings = np.asarray(y_loadings, dtype=np.float64)
    if scores.ndim != 2 or weights.ndim != 2 or loadings.ndim != 2:
        raise ModelingError("PLS VIP inputs must be two-dimensional matrices")
    component_count = scores.shape[1]
    if weights.shape[1] != component_count or loadings.shape[1] != component_count:
        raise ModelingError("PLS VIP matrices disagree on component count")
    feature_count = weights.shape[0]
    weight_norm_squared = np.sum(weights**2, axis=0)
    if np.any(weight_norm_squared <= 0.0):
        raise ModelingError("PLS VIP is undefined because a component has zero X-weight norm")
    explained_y = np.sum(scores**2, axis=0) * np.sum(loadings**2, axis=0)
    total_explained_y = float(np.sum(explained_y))
    if total_explained_y <= 0.0 or not np.isfinite(total_explained_y):
        raise ModelingError("PLS VIP is undefined because component Y sum of squares is zero")
    normalized_weights = weights**2 / weight_norm_squared
    vip = np.sqrt(feature_count * (normalized_weights @ explained_y) / total_explained_y)
    if not np.isfinite(vip).all():
        raise ModelingError("PLS VIP calculation produced a non-finite value")
    return np.asarray(vip, dtype=np.float64)


def _validate_component_count(dataset: SharedModelDataset) -> int:
    x_train = dataset.x_train
    row_count = int(x_train.shape[0])
    term_count = int(x_train.shape[1])
    x_scale = np.std(x_train, axis=0, ddof=1)
    constant_positions = np.flatnonzero(x_scale == 0.0)
    if constant_positions.size:
        names = [dataset.recipe.model_terms[index] for index in constant_positions]
        raise ModelingError(f"PLS training terms must vary; constant terms={names}")
    y_scale = float(np.std(dataset.y_train, ddof=1))
    if y_scale == 0.0:
        raise ModelingError("PLS training target must vary; all shared training Y values are equal")
    standardized = (x_train - np.mean(x_train, axis=0)) / x_scale
    numerical_rank = int(np.linalg.matrix_rank(standardized))
    maximum = min(term_count, row_count - 1, numerical_rank)
    requested = dataset.recipe.pls_components
    if requested > maximum:
        raise ModelingError(
            f"Requested {requested} PLS components, but the maximum is {maximum} for "
            f"{row_count} training rows, {term_count} terms, and centered-X rank "
            f"{numerical_rank}; reduce components or remove duplicate/constant terms"
        )
    return maximum


def _coefficient_vector(model: PLSRegression, term_count: int) -> NDArray[np.float64]:
    coefficients = np.asarray(model.coef_, dtype=np.float64)
    if coefficients.shape == (1, term_count):
        return cast(NDArray[np.float64], coefficients[0].copy())
    if coefficients.shape == (term_count, 1):  # compatibility with older sklearn layouts
        return cast(NDArray[np.float64], coefficients[:, 0].copy())
    flattened = coefficients.reshape(-1)
    if flattened.size != term_count:
        raise ModelingError(
            f"Unexpected PLS coefficient shape {coefficients.shape} for {term_count} terms"
        )
    return flattened.copy()


def _scores_table(
    dataset: SharedModelDataset,
    train_scores: NDArray[np.float64],
    validation_scores: NDArray[np.float64],
) -> pd.DataFrame:
    component_columns = [f"component_{index:03d}" for index in range(1, train_scores.shape[1] + 1)]
    train = pd.DataFrame(train_scores, columns=component_columns)
    train.insert(0, "split", ModelPeriod.TRAIN.value)
    train.insert(0, PERIOD_START_UTC, dataset.train_timestamps)
    validation = pd.DataFrame(validation_scores, columns=component_columns)
    validation.insert(0, "split", ModelPeriod.VALIDATION.value)
    validation.insert(0, PERIOD_START_UTC, dataset.validation_timestamps)
    return pd.concat([train, validation], ignore_index=True)


def _components_table(
    terms: list[str],
    x_weights: NDArray[np.float64],
    x_loadings: NDArray[np.float64],
    x_rotations: NDArray[np.float64],
    y_loadings: NDArray[np.float64],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for component_index in range(x_weights.shape[1]):
        for term_index, term in enumerate(terms):
            rows.append(
                {
                    "component": component_index + 1,
                    "term": term,
                    "x_weight": float(x_weights[term_index, component_index]),
                    "x_loading": float(x_loadings[term_index, component_index]),
                    "x_rotation": float(x_rotations[term_index, component_index]),
                    "y_loading": float(y_loadings[0, component_index]),
                }
            )
    return pd.DataFrame(rows)


def _raw_space_forward_error_bound(
    x: NDArray[np.float64],
    *,
    coefficients: NDArray[np.float64],
    conventional_intercept: float,
    x_center: NDArray[np.float64],
    y_center: float,
) -> NDArray[np.float64]:
    """Bound roundoff when comparing raw and centered forms of the same equation."""

    operation_count = 2 * x.shape[1] + 3
    epsilon = np.finfo(np.float64).eps
    gamma = operation_count * epsilon / (1.0 - operation_count * epsilon)
    safety_factor = 16.0
    raw_magnitude = abs(conventional_intercept) + np.sum(np.abs(x * coefficients), axis=1)
    centered_magnitude = abs(y_center) + np.sum(np.abs((x - x_center) * coefficients), axis=1)
    bound = safety_factor * gamma * np.maximum(1.0, raw_magnitude + centered_magnitude)
    return cast(NDArray[np.float64], np.asarray(bound, dtype=np.float64))


def fit_pls(dataset: SharedModelDataset) -> PLSFit:
    """Fit one train-only-scaled PLS model and export its raw-space linear equation."""

    _validate_component_count(dataset)
    model = PLSRegression(
        n_components=dataset.recipe.pls_components,
        scale=True,
        max_iter=PLS_MAX_ITER,
        tol=PLS_TOLERANCE,
        copy=True,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(dataset.x_train, dataset.y_train)
    convergence = [item for item in caught if issubclass(item.category, ConvergenceWarning)]
    if convergence:
        raise ModelingError(f"PLS did not converge: {convergence[0].message}")
    fit_warnings = [str(item.message) for item in caught]

    x_center = np.mean(dataset.x_train, axis=0)
    x_scale = np.std(dataset.x_train, axis=0, ddof=1)
    y_center = float(np.mean(dataset.y_train))
    y_scale = float(np.std(dataset.y_train, ddof=1))
    coefficients = _coefficient_vector(model, len(dataset.recipe.model_terms))
    conventional_intercept = float(y_center - np.dot(x_center, coefficients))

    reference_train_predictions = np.asarray(
        model.predict(dataset.x_train), dtype=np.float64
    ).reshape(-1)
    reference_validation_predictions = np.asarray(
        model.predict(dataset.x_validation), dtype=np.float64
    ).reshape(-1)
    train_predictions = conventional_intercept + dataset.x_train @ coefficients
    validation_predictions = conventional_intercept + dataset.x_validation @ coefficients
    train_difference = np.abs(train_predictions - reference_train_predictions)
    validation_difference = np.abs(validation_predictions - reference_validation_predictions)
    train_allowed = _raw_space_forward_error_bound(
        dataset.x_train,
        coefficients=coefficients,
        conventional_intercept=conventional_intercept,
        x_center=x_center,
        y_center=y_center,
    )
    validation_allowed = _raw_space_forward_error_bound(
        dataset.x_validation,
        coefficients=coefficients,
        conventional_intercept=conventional_intercept,
        x_center=x_center,
        y_center=y_center,
    )
    all_differences = np.concatenate([train_difference, validation_difference])
    all_allowed = np.concatenate([train_allowed, validation_allowed])
    if np.any(all_differences > all_allowed):
        worst = int(np.argmax(all_differences - all_allowed))
        raise ModelingError(
            "PLS original-space equation exceeds its scale-aware floating-point forward-error "
            f"bound; discrepancy={all_differences[worst]!r}, allowed={all_allowed[worst]!r}"
        )
    raw_space_parity = PLSRawSpaceParity(
        max_absolute_discrepancy=float(np.max(all_differences)),
        max_allowed_forward_error=float(np.max(all_allowed)),
        machine_epsilon=float(np.finfo(np.float64).eps),
        safety_factor=16.0,
        operation_count_per_equation=2 * len(dataset.recipe.model_terms) + 3,
    )

    x_scores = np.asarray(model.x_scores_, dtype=np.float64)
    x_weights = np.asarray(model.x_weights_, dtype=np.float64)
    x_loadings = np.asarray(model.x_loadings_, dtype=np.float64)
    x_rotations = np.asarray(model.x_rotations_, dtype=np.float64)
    y_loadings = np.asarray(model.y_loadings_, dtype=np.float64)
    validation_scores = np.asarray(model.transform(dataset.x_validation), dtype=np.float64).reshape(
        len(dataset.y_validation), dataset.recipe.pls_components
    )
    vip = calculate_vip(x_scores, x_weights, y_loadings)

    term_records = [
        PLSCoefficient(
            term=term,
            estimate_original_space=float(coefficients[index]),
            sign=coefficient_sign(float(coefficients[index])),
            vip=float(vip[index]),
        )
        for index, term in enumerate(dataset.recipe.model_terms)
    ]
    terms_table = pd.DataFrame(
        {
            "term": dataset.recipe.model_terms,
            "coefficient_original_space": coefficients,
            "coefficient_sign": [item.sign.value for item in term_records],
            "vip": vip,
            "x_center_training": x_center,
            "x_scale_sample_std_training": x_scale,
        }
    )
    scores_table = _scores_table(dataset, x_scores, validation_scores)
    components_table = _components_table(
        dataset.recipe.model_terms,
        x_weights,
        x_loadings,
        x_rotations,
        y_loadings,
    )

    train_residuals = dataset.y_train - train_predictions
    validation_residuals = dataset.y_validation - validation_predictions
    train_metrics = prediction_metrics(dataset.y_train, train_predictions)
    validation_metrics = prediction_metrics(dataset.y_validation, validation_predictions)
    summary = PLSResultSummary(
        algorithm=PLSAlgorithmSettings(component_count=dataset.recipe.pls_components),
        conventional_intercept_original_space=conventional_intercept,
        coefficients=term_records,
        scaling=PLSScalingParameters(
            terms=dataset.recipe.model_terms,
            x_center=x_center.astype(float).tolist(),
            x_scale_sample_std=x_scale.astype(float).tolist(),
            y_center=y_center,
            y_scale_sample_std=y_scale,
        ),
        train_prediction_metrics=train_metrics,
        validation_prediction_metrics=validation_metrics,
        coefficient_signs={item.term: item.sign for item in term_records},
        fit_warnings=fit_warnings,
        raw_space_prediction_parity=raw_space_parity,
    )
    return PLSFit(
        summary=summary,
        train_predictions=np.asarray(train_predictions, dtype=np.float64),
        train_residuals=np.asarray(train_residuals, dtype=np.float64),
        validation_predictions=np.asarray(validation_predictions, dtype=np.float64),
        validation_residuals=np.asarray(validation_residuals, dtype=np.float64),
        terms_table=terms_table,
        scores_table=scores_table,
        components_table=components_table,
    )
