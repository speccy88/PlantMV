from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from numpy.typing import NDArray
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

from plant_energy_modeler.config import Frequency
from plant_energy_modeler.errors import ModelingError
from plant_energy_modeler.model_config import ChronologicalSplit, ModelRunRecipe, SplitKind
from plant_energy_modeler.modeling import (
    LineageSummary,
    ModelDatasetAudit,
    ModelTermLineage,
    SharedModelDataset,
)
from plant_energy_modeler.ols import GuideCheckSource, GuideCheckStatus, fit_ols


def _reference_arrays() -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    x1 = np.arange(1.0, 17.0)
    x2 = np.array(
        [2.0, 7.0, 1.0, 9.0, 4.0, 6.0, 3.0, 11.0, 5.0, 8.0, 2.5, 10.0, 4.5, 7.5, 1.5, 9.5]
    )
    noise = np.array(
        [0.4, -0.3, 0.2, -0.5, 0.1, 0.5, -0.2, 0.3, -0.4, 0.2, -0.1, 0.4, -0.3, 0.1, -0.2, 0.25]
    )
    x_train = np.column_stack((x1, x2))
    y_train = 120.0 + 4.2 * x1 - 2.3 * x2 + noise

    x_validation = np.array(
        [
            [17.0, 3.0],
            [18.0, 8.0],
            [19.0, 2.0],
            [20.0, 10.0],
        ]
    )
    validation_noise = np.array([0.2, -0.4, 0.3, -0.1])
    y_validation = 120.0 + 4.2 * x_validation[:, 0] - 2.3 * x_validation[:, 1] + validation_noise
    return x_train, y_train, x_validation, y_validation


def _shared_dataset(
    x_train: NDArray[np.float64],
    y_train: NDArray[np.float64],
    x_validation: NDArray[np.float64],
    y_validation: NDArray[np.float64],
    *,
    frequency: Frequency = Frequency.DAILY,
) -> SharedModelDataset:
    terms = [f"x{position}" for position in range(1, x_train.shape[1] + 1)]
    train_timestamps = pd.date_range("2026-01-01", periods=len(y_train), freq="D", tz="UTC")
    validation_timestamps = pd.date_range(
        datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=len(y_train)),
        periods=len(y_validation),
        freq="D",
        tz="UTC",
    )
    recipe = ModelRunRecipe(
        project_name="ols-test",
        prepared_features_path=Path("prepared_features.parquet"),
        included_rows_path=Path("included_rows.parquet"),
        feature_recipe_path=Path("features.json"),
        filter_recipe_path=Path("filters.json"),
        target_column="energy_mwh",
        model_terms=terms,
        prepared_frequency=frequency,
        split=ChronologicalSplit(
            kind=SplitKind.CUTOFF,
            cutoff_utc=validation_timestamps[0].to_pydatetime(),
        ),
        pls_components=1,
    )
    lineage_terms = [
        ModelTermLineage(
            term=term,
            derived=False,
            operation=None,
            inputs=[],
            raw_source_columns=[term],
            unit_label=None,
            rationale=None,
        )
        for term in terms
    ]
    total_count = len(y_train) + len(y_validation)
    return SharedModelDataset(
        recipe=recipe,
        row_mask=pd.DataFrame(),
        selected_rows=pd.DataFrame(),
        lineage=LineageSummary(
            model_term_count=len(terms),
            distinct_raw_source_count=len(terms),
            distinct_raw_source_columns=terms,
            terms=lineage_terms,
            candidate_complexity_label="Standard variable-count candidate",
        ),
        audit=ModelDatasetAudit(
            input_row_count=total_count,
            feature_002_included_count=total_count,
            complete_case_excluded_from_included_count=0,
            shared_complete_case_count=total_count,
            outside_split_count=0,
            train_row_count=len(y_train),
            validation_row_count=len(y_validation),
            common_complete_case_columns=["energy_mwh", *terms],
        ),
        x_train=np.asarray(x_train, dtype=np.float64),
        y_train=np.asarray(y_train, dtype=np.float64),
        x_validation=np.asarray(x_validation, dtype=np.float64),
        y_validation=np.asarray(y_validation, dtype=np.float64),
        train_timestamps=train_timestamps,
        validation_timestamps=validation_timestamps,
    )


def test_ols_matches_an_independent_direct_statsmodels_fit() -> None:
    x_train, y_train, x_validation, y_validation = _reference_arrays()
    dataset = _shared_dataset(x_train, y_train, x_validation, y_validation)

    actual = fit_ols(dataset)

    design_train = np.asarray(sm.add_constant(x_train, has_constant="add"), dtype=np.float64)
    design_validation = np.asarray(
        sm.add_constant(x_validation, has_constant="add"), dtype=np.float64
    )
    reference = sm.OLS(y_train, design_train, hasconst=True).fit(use_t=True)
    reference_ci = np.asarray(reference.conf_int(alpha=0.05), dtype=np.float64)

    np.testing.assert_allclose(
        [coefficient.estimate for coefficient in actual.summary.coefficients],
        reference.params,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        [coefficient.standard_error for coefficient in actual.summary.coefficients],
        reference.bse,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        [coefficient.t_statistic for coefficient in actual.summary.coefficients],
        reference.tvalues,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        [coefficient.p_value for coefficient in actual.summary.coefficients],
        reference.pvalues,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        [coefficient.confidence_interval_lower for coefficient in actual.summary.coefficients],
        reference_ci[:, 0],
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        [coefficient.confidence_interval_upper for coefficient in actual.summary.coefficients],
        reference_ci[:, 1],
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        actual.train_predictions,
        reference.predict(design_train),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        actual.validation_predictions,
        reference.predict(design_validation),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(actual.train_residuals, reference.resid, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        actual.validation_residuals,
        y_validation - reference.predict(design_validation),
        rtol=1e-12,
        atol=1e-12,
    )

    fit = actual.summary.fit_statistics
    assert fit.residual_degrees_of_freedom == int(reference.df_resid)
    assert fit.r_squared == pytest.approx(reference.rsquared, rel=1e-12, abs=1e-12)
    assert fit.adjusted_r_squared == pytest.approx(reference.rsquared_adj, rel=1e-12, abs=1e-12)
    assert fit.confidence_level == 0.95


def test_ols_uses_distinct_regression_and_prediction_rmse_conventions() -> None:
    x_train, y_train, x_validation, y_validation = _reference_arrays()
    result = fit_ols(_shared_dataset(x_train, y_train, x_validation, y_validation))

    residual_sse = float(np.dot(result.train_residuals, result.train_residuals))
    n = len(y_train)
    residual_df = n - x_train.shape[1] - 1
    expected_regression_rmse = np.sqrt(residual_sse / residual_df)
    expected_prediction_rmse = np.sqrt(residual_sse / n)

    fit = result.summary.fit_statistics
    prediction = result.summary.train_prediction_metrics
    assert fit.regression_rmse_convention == "sqrt(SSE / (n - k - 1))"
    assert fit.rmse_regression == pytest.approx(expected_regression_rmse)
    assert prediction.rmse_prediction == pytest.approx(expected_prediction_rmse)
    assert fit.cv_rmse_regression_pct == pytest.approx(
        100.0 * expected_regression_rmse / np.mean(y_train)
    )
    assert prediction.cv_rmse_prediction_pct == pytest.approx(
        100.0 * expected_prediction_rmse / np.mean(y_train)
    )
    assert fit.rmse_regression == pytest.approx(
        prediction.rmse_prediction * np.sqrt(n / residual_df)
    )


def test_ols_vif_and_durbin_watson_match_direct_statsmodels_calculations() -> None:
    x_train, y_train, x_validation, y_validation = _reference_arrays()
    result = fit_ols(_shared_dataset(x_train, y_train, x_validation, y_validation))
    design_train = np.asarray(sm.add_constant(x_train, has_constant="add"), dtype=np.float64)

    expected_vif = [
        float(variance_inflation_factor(design_train, position))
        for position in range(1, design_train.shape[1])
    ]
    actual_vif = [diagnostic.value for diagnostic in result.summary.vif]
    assert all(diagnostic.status == "available" for diagnostic in result.summary.vif)
    np.testing.assert_allclose(actual_vif, expected_vif, rtol=1e-12, atol=1e-12)
    assert result.summary.maximum_vif == pytest.approx(max(expected_vif))
    assert result.summary.maximum_vif_is_infinite is False
    assert result.summary.train_prediction_metrics.durbin_watson == pytest.approx(
        durbin_watson(result.train_residuals), rel=1e-12, abs=1e-12
    )
    assert result.summary.validation_prediction_metrics.durbin_watson == pytest.approx(
        durbin_watson(result.validation_residuals), rel=1e-12, abs=1e-12
    )


def test_validation_target_cannot_change_ols_training_fit_or_predictions() -> None:
    x_train, y_train, x_validation, y_validation = _reference_arrays()
    ordinary = fit_ols(_shared_dataset(x_train, y_train, x_validation, y_validation))
    shifted = fit_ols(_shared_dataset(x_train, y_train, x_validation, y_validation + 1_000_000.0))

    assert ordinary.summary.coefficients == shifted.summary.coefficients
    assert ordinary.summary.fit_statistics == shifted.summary.fit_statistics
    assert ordinary.summary.train_prediction_metrics == shifted.summary.train_prediction_metrics
    np.testing.assert_array_equal(ordinary.train_predictions, shifted.train_predictions)
    np.testing.assert_array_equal(ordinary.validation_predictions, shifted.validation_predictions)
    assert (
        ordinary.summary.validation_prediction_metrics.rmse_prediction
        != shifted.summary.validation_prediction_metrics.rmse_prediction
    )


def test_daily_hydro_quebec_checks_are_provenance_labelled_and_pass() -> None:
    x_train, y_train, x_validation, y_validation = _reference_arrays()
    result = fit_ols(_shared_dataset(x_train, y_train, x_validation, y_validation))

    assessment = result.summary.hq_assessment
    checks = {check.name: check for check in assessment.checks}
    assert assessment.candidate_label == (
        "OLS candidate — P0 quantitative screening passed; "
        "complete Hydro-Québec validity not evaluated"
    )
    assert assessment.overall_status == GuideCheckStatus.PASSED
    assert checks["model_term_count"].status == GuideCheckStatus.PASSED
    assert checks["model_term_count"].source == GuideCheckSource.HQ_GUIDE_REQUIREMENT
    assert checks["distinct_raw_source_count"].status == GuideCheckStatus.NOT_EVALUATED
    assert checks["distinct_raw_source_count"].source == GuideCheckSource.OPEN_DECISION
    assert checks["r_squared"].status == GuideCheckStatus.PASSED
    assert checks["cv_rmse_regression"].status == GuideCheckStatus.PASSED
    assert checks["absolute_t_statistic:x1"].status == GuideCheckStatus.PASSED
    assert checks["absolute_t_statistic:x2"].status == GuideCheckStatus.PASSED
    assert checks["p_value:x1"].status == GuideCheckStatus.PASSED
    assert checks["p_value:x2"].status == GuideCheckStatus.PASSED
    assert checks["durbin_watson"].status == GuideCheckStatus.MANUAL_REVIEW
    assert "exact bounds depend on n, k" in checks["durbin_watson"].criterion
    assert not any("vif" in name.lower() for name in checks)
    assert "no mandatory numeric threshold" in assessment.vif_policy


def test_hourly_hydro_quebec_label_keeps_cv_threshold_not_evaluated() -> None:
    x_train, y_train, x_validation, y_validation = _reference_arrays()
    result = fit_ols(
        _shared_dataset(
            x_train,
            y_train,
            x_validation,
            y_validation,
            frequency=Frequency.HOURLY,
        )
    )

    assessment = result.summary.hq_assessment
    checks = {check.name: check for check in assessment.checks}
    assert assessment.candidate_label == (
        "Exploratory hourly model — complete Hydro-Québec validity not evaluated"
    )
    assert assessment.overall_status == GuideCheckStatus.NOT_EVALUATED
    assert checks["cv_rmse_regression"].status == GuideCheckStatus.NOT_EVALUATED
    assert checks["cv_rmse_regression"].value == pytest.approx(
        result.summary.fit_statistics.cv_rmse_regression_pct
    )
    assert checks["cv_rmse_regression"].note == (
        "The reviewed guide states no hourly CV(RMSE) threshold."
    )


def test_ols_rejects_rank_deficiency_with_exact_actionable_error() -> None:
    x_train, y_train, x_validation, y_validation = _reference_arrays()
    duplicate_train = np.column_stack((x_train[:, 0], x_train[:, 0]))
    duplicate_validation = np.column_stack((x_validation[:, 0], x_validation[:, 0]))
    dataset = _shared_dataset(
        duplicate_train,
        y_train,
        duplicate_validation,
        y_validation,
    )

    with pytest.raises(ModelingError) as caught:
        fit_ols(dataset)

    assert str(caught.value) == (
        "OLS inference requires a full-rank intercept-plus-terms design; "
        "rank=2, expected=3. Remove constant or duplicate terms."
    )
