"""Conventional OLS inference and Hydro-Québec-oriented diagnostics."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import statsmodels.api as sm
from numpy.typing import NDArray
from pydantic import Field, field_validator
from statsmodels.stats.outliers_influence import variance_inflation_factor

from plant_energy_modeler.config import Frequency, StrictModel
from plant_energy_modeler.errors import ModelingError
from plant_energy_modeler.metrics import (
    CoefficientSign,
    PredictionMetrics,
    coefficient_sign,
    prediction_metrics,
)
from plant_energy_modeler.modeling import SharedModelDataset


class GuideCheckStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    NOT_EVALUATED = "not_evaluated"
    MANUAL_REVIEW = "manual_review"


class GuideCheckSource(StrEnum):
    HQ_GUIDE_REQUIREMENT = "hq_guide_requirement"
    OPEN_DECISION = "open_decision"


class HQGuideCheck(StrictModel):
    name: str
    source: GuideCheckSource
    status: GuideCheckStatus
    value: float | int | None
    criterion: str
    note: str | None = None

    @field_validator("value")
    @classmethod
    def value_must_be_finite(cls, value: float | int | None) -> float | int | None:
        if value is not None and not np.isfinite(value):
            raise ValueError("guide-check value must be finite or null")
        return value


class OLSCoefficient(StrictModel):
    term: str
    estimate: float
    standard_error: float
    t_statistic: float
    p_value: float
    confidence_interval_lower: float
    confidence_interval_upper: float
    sign: CoefficientSign


class VIFDiagnostic(StrictModel):
    term: str
    value: float | None
    status: str


class OLSFitStatistics(StrictModel):
    row_count: int = Field(ge=1)
    model_term_count: int = Field(ge=1)
    residual_degrees_of_freedom: int = Field(ge=1)
    model_degrees_of_freedom: int = Field(ge=1)
    design_rank: int = Field(ge=2)
    sum_squared_errors: float = Field(ge=0)
    mean_training_target: float
    r_squared: float
    adjusted_r_squared: float
    rmse_regression: float = Field(ge=0)
    cv_rmse_regression_pct: float | None
    regression_rmse_convention: str = "sqrt(SSE / (n - k - 1))"
    confidence_level: float = 0.95
    covariance_type: str = "nonrobust"
    uses_student_t: bool = True
    inference_population: str = "training_rows_only"
    rmse_convention_provenance: str = "prototype/historical OLS policy"
    training_gap_count: int = Field(ge=0)
    residual_chronology_note: str


class OLSHQAssessment(StrictModel):
    candidate_label: str
    overall_status: GuideCheckStatus
    complete_hq_model_validity: GuideCheckStatus = GuideCheckStatus.NOT_EVALUATED
    checks: list[HQGuideCheck]
    durbin_watson_policy: str = (
        "Hydro-Québec says approximately 2; no universal fixed pass band is invented"
    )
    vif_policy: str = "VIF is diagnostic; the reviewed guide gives no mandatory numeric threshold"
    scope_note: str = (
        "Candidate checks are not a frozen official baseline or verified savings claim"
    )


class OLSResultSummary(StrictModel):
    method: str = "ols"
    coefficients: list[OLSCoefficient]
    fit_statistics: OLSFitStatistics
    train_prediction_metrics: PredictionMetrics
    validation_prediction_metrics: PredictionMetrics
    vif: list[VIFDiagnostic]
    maximum_vif: float | None
    maximum_vif_is_infinite: bool
    coefficient_signs: dict[str, CoefficientSign]
    hq_assessment: OLSHQAssessment


@dataclass(frozen=True)
class OLSFit:
    summary: OLSResultSummary
    train_predictions: NDArray[np.float64]
    train_residuals: NDArray[np.float64]
    validation_predictions: NDArray[np.float64]
    validation_residuals: NDArray[np.float64]


def _vif_diagnostics(
    x_train: NDArray[np.float64], terms: list[str]
) -> tuple[list[VIFDiagnostic], float | None, bool]:
    design = sm.add_constant(x_train, has_constant="add")
    diagnostics: list[VIFDiagnostic] = []
    finite_values: list[float] = []
    has_infinite = False
    for position, term in enumerate(terms, start=1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            value = float(variance_inflation_factor(design, position))
        if np.isinf(value):
            diagnostics.append(VIFDiagnostic(term=term, value=None, status="infinite"))
            has_infinite = True
        elif np.isnan(value):
            diagnostics.append(VIFDiagnostic(term=term, value=None, status="unavailable"))
        else:
            diagnostics.append(VIFDiagnostic(term=term, value=value, status="available"))
            finite_values.append(value)
    maximum = None if has_infinite or not finite_values else max(finite_values)
    return diagnostics, maximum, has_infinite


def _hq_assessment(
    dataset: SharedModelDataset,
    coefficients: list[OLSCoefficient],
    fit: OLSFitStatistics,
    train_metrics: PredictionMetrics,
) -> OLSHQAssessment:
    checks: list[HQGuideCheck] = []
    term_count = len(dataset.recipe.model_terms)
    checks.append(
        HQGuideCheck(
            name="model_term_count",
            source=GuideCheckSource.HQ_GUIDE_REQUIREMENT,
            status=GuideCheckStatus.PASSED if term_count <= 5 else GuideCheckStatus.FAILED,
            value=term_count,
            criterion="no more than five relevant variables",
        )
    )
    raw_count = dataset.lineage.distinct_raw_source_count
    checks.append(
        HQGuideCheck(
            name="distinct_raw_source_count",
            source=GuideCheckSource.OPEN_DECISION,
            status=GuideCheckStatus.NOT_EVALUATED,
            value=raw_count,
            criterion="OD-003: composite-feature counting is unresolved",
            note="Both selected-term and distinct raw-source counts are shown.",
        )
    )
    checks.append(
        HQGuideCheck(
            name="r_squared",
            source=GuideCheckSource.HQ_GUIDE_REQUIREMENT,
            status=(GuideCheckStatus.PASSED if fit.r_squared > 0.75 else GuideCheckStatus.FAILED),
            value=fit.r_squared,
            criterion="R² > 0.75",
        )
    )
    if dataset.recipe.prepared_frequency == Frequency.DAILY:
        cv_value = fit.cv_rmse_regression_pct
        if cv_value is None:
            cv_status = GuideCheckStatus.NOT_EVALUATED
            cv_note = "Mean training target is not positive."
        else:
            cv_status = GuideCheckStatus.PASSED if cv_value < 20.0 else GuideCheckStatus.FAILED
            cv_note = None
    else:
        cv_value = fit.cv_rmse_regression_pct
        cv_status = GuideCheckStatus.NOT_EVALUATED
        cv_note = "The reviewed guide states no hourly CV(RMSE) threshold."
    checks.append(
        HQGuideCheck(
            name="cv_rmse_regression",
            source=GuideCheckSource.HQ_GUIDE_REQUIREMENT,
            status=cv_status,
            value=cv_value,
            criterion="daily CV(RMSE) < 20%; hourly threshold not stated",
            note=cv_note,
        )
    )
    for coefficient in coefficients:
        if coefficient.term == "intercept":
            continue
        checks.extend(
            [
                HQGuideCheck(
                    name=f"absolute_t_statistic:{coefficient.term}",
                    source=GuideCheckSource.HQ_GUIDE_REQUIREMENT,
                    status=(
                        GuideCheckStatus.PASSED
                        if abs(coefficient.t_statistic) > 2.0
                        else GuideCheckStatus.FAILED
                    ),
                    value=abs(coefficient.t_statistic),
                    criterion="absolute t-statistic > 2.00 for every relevant variable",
                ),
                HQGuideCheck(
                    name=f"p_value:{coefficient.term}",
                    source=GuideCheckSource.HQ_GUIDE_REQUIREMENT,
                    status=(
                        GuideCheckStatus.PASSED
                        if coefficient.p_value < 0.05
                        else GuideCheckStatus.FAILED
                    ),
                    value=coefficient.p_value,
                    criterion="p-value < 0.05 for every relevant variable",
                ),
            ]
        )
    checks.append(
        HQGuideCheck(
            name="durbin_watson",
            source=GuideCheckSource.HQ_GUIDE_REQUIREMENT,
            status=GuideCheckStatus.MANUAL_REVIEW,
            value=train_metrics.durbin_watson,
            criterion="approximately 2; exact bounds depend on n, k, and significance level",
            note="No application pass band is substituted for the guide's qualitative criterion.",
        )
    )

    evaluated = [
        check
        for check in checks
        if check.source == GuideCheckSource.HQ_GUIDE_REQUIREMENT
        and check.status not in {GuideCheckStatus.MANUAL_REVIEW, GuideCheckStatus.NOT_EVALUATED}
    ]
    if any(check.status == GuideCheckStatus.FAILED for check in evaluated):
        overall = GuideCheckStatus.FAILED
    elif dataset.recipe.prepared_frequency == Frequency.HOURLY or any(
        check.source == GuideCheckSource.HQ_GUIDE_REQUIREMENT
        and check.status == GuideCheckStatus.NOT_EVALUATED
        for check in checks
    ):
        overall = GuideCheckStatus.NOT_EVALUATED
    else:
        overall = GuideCheckStatus.PASSED
    if dataset.recipe.prepared_frequency == Frequency.HOURLY:
        label = "Exploratory hourly model — complete Hydro-Québec validity not evaluated"
    else:
        label = (
            "OLS candidate — P0 quantitative screening "
            f"{overall.value.replace('_', ' ')}; complete Hydro-Québec validity not evaluated"
        )
    return OLSHQAssessment(candidate_label=label, overall_status=overall, checks=checks)


def fit_ols(dataset: SharedModelDataset) -> OLSFit:
    """Fit OLS once on shared training rows and predict the shared validation rows."""

    x_train = dataset.x_train
    y_train = dataset.y_train
    x_validation = dataset.x_validation
    design_train = np.asarray(sm.add_constant(x_train, has_constant="add"), dtype=np.float64)
    expected_rank = design_train.shape[1]
    actual_rank = int(np.linalg.matrix_rank(design_train))
    if actual_rank != expected_rank:
        raise ModelingError(
            "OLS inference requires a full-rank intercept-plus-terms design; "
            f"rank={actual_rank}, expected={expected_rank}. Remove constant or duplicate terms."
        )
    if float(np.var(y_train)) == 0.0:
        raise ModelingError("OLS training target must vary; all shared training Y values are equal")

    results = sm.OLS(y_train, design_train, hasconst=True).fit(use_t=True)
    expected_df = len(y_train) - len(dataset.recipe.model_terms) - 1
    if int(results.df_resid) != expected_df or expected_df <= 0:
        raise ModelingError(
            "OLS residual degrees of freedom do not equal n-k-1; official-style inference refused"
        )
    if not bool(results.use_t):
        raise ModelingError("Statsmodels did not provide verified Student-t coefficient inference")

    parameter_names = ["intercept", *dataset.recipe.model_terms]
    confidence = np.asarray(results.conf_int(alpha=0.05), dtype=np.float64)
    parameter_arrays = [
        np.asarray(results.params, dtype=np.float64),
        np.asarray(results.bse, dtype=np.float64),
        np.asarray(results.tvalues, dtype=np.float64),
        np.asarray(results.pvalues, dtype=np.float64),
        confidence.reshape(-1),
    ]
    if any(not np.isfinite(values).all() for values in parameter_arrays):
        raise ModelingError(
            "OLS coefficient inference contains an undefined value; official-style table refused"
        )
    coefficients = [
        OLSCoefficient(
            term=name,
            estimate=float(results.params[index]),
            standard_error=float(results.bse[index]),
            t_statistic=float(results.tvalues[index]),
            p_value=float(results.pvalues[index]),
            confidence_interval_lower=float(confidence[index, 0]),
            confidence_interval_upper=float(confidence[index, 1]),
            sign=coefficient_sign(float(results.params[index])),
        )
        for index, name in enumerate(parameter_names)
    ]

    train_predictions = np.asarray(results.predict(design_train), dtype=np.float64)
    design_validation = np.asarray(
        sm.add_constant(x_validation, has_constant="add"), dtype=np.float64
    )
    validation_predictions = np.asarray(results.predict(design_validation), dtype=np.float64)
    train_residuals = y_train - train_predictions
    validation_residuals = dataset.y_validation - validation_predictions
    train_prediction_metrics = prediction_metrics(y_train, train_predictions)
    validation_prediction_metrics = prediction_metrics(dataset.y_validation, validation_predictions)

    squared_error_sum = float(np.dot(train_residuals, train_residuals))
    rmse_regression = float(np.sqrt(squared_error_sum / expected_df))
    mean_training_target = float(np.mean(y_train))
    cv_rmse_regression = (
        None
        if mean_training_target <= 0.0
        else float(100.0 * rmse_regression / mean_training_target)
    )
    time_differences_hours = np.diff(dataset.train_timestamps.asi8) / 3_600_000_000_000.0
    if dataset.recipe.prepared_frequency == Frequency.HOURLY:
        consecutive = np.isclose(time_differences_hours, 1.0, rtol=0, atol=1e-9)
    else:
        consecutive = np.any(
            np.isclose(
                time_differences_hours[:, None],
                np.asarray([23.0, 24.0, 25.0])[None, :],
                rtol=0,
                atol=1e-9,
            ),
            axis=1,
        )
    gap_count = int((~consecutive).sum())
    chronology_note = (
        "Retained training rows contain gaps; Durbin-Watson still uses retained chronological "
        "residual order and requires cautious interpretation."
        if gap_count
        else "Retained training rows are consecutive at the declared prepared frequency."
    )
    fit_statistics = OLSFitStatistics(
        row_count=len(y_train),
        model_term_count=len(dataset.recipe.model_terms),
        residual_degrees_of_freedom=expected_df,
        model_degrees_of_freedom=int(results.df_model),
        design_rank=actual_rank,
        sum_squared_errors=squared_error_sum,
        mean_training_target=mean_training_target,
        r_squared=float(results.rsquared),
        adjusted_r_squared=float(results.rsquared_adj),
        rmse_regression=rmse_regression,
        cv_rmse_regression_pct=cv_rmse_regression,
        covariance_type=str(results.cov_type),
        training_gap_count=gap_count,
        residual_chronology_note=chronology_note,
    )
    vif, maximum_vif, maximum_is_infinite = _vif_diagnostics(x_train, dataset.recipe.model_terms)
    hq_assessment = _hq_assessment(dataset, coefficients, fit_statistics, train_prediction_metrics)
    signs = {item.term: item.sign for item in coefficients if item.term != "intercept"}
    return OLSFit(
        summary=OLSResultSummary(
            coefficients=coefficients,
            fit_statistics=fit_statistics,
            train_prediction_metrics=train_prediction_metrics,
            validation_prediction_metrics=validation_prediction_metrics,
            vif=vif,
            maximum_vif=maximum_vif,
            maximum_vif_is_infinite=maximum_is_infinite,
            coefficient_signs=signs,
            hq_assessment=hq_assessment,
        ),
        train_predictions=train_predictions,
        train_residuals=train_residuals,
        validation_predictions=validation_predictions,
        validation_residuals=validation_residuals,
    )
