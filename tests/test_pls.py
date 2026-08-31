from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from sklearn.cross_decomposition import PLSRegression

from plant_energy_modeler.config import Frequency
from plant_energy_modeler.errors import ModelingError
from plant_energy_modeler.features import PERIOD_START_UTC
from plant_energy_modeler.model_config import ChronologicalSplit, ModelRunRecipe, SplitKind
from plant_energy_modeler.modeling import SharedModelDataset, build_shared_model_dataset
from plant_energy_modeler.pls import (
    PLS_HQ_STATUS,
    PLS_MAX_ITER,
    PLS_TOLERANCE,
    calculate_vip,
    fit_pls,
)
from plant_energy_modeler.recipes import FeatureSetRecipe


def _shared_dataset(
    x_train: NDArray[np.float64],
    y_train: NDArray[np.float64],
    x_validation: NDArray[np.float64],
    y_validation: NDArray[np.float64],
    *,
    component_count: int,
    terms: list[str] | None = None,
) -> SharedModelDataset:
    """Build a real shared-row contract around compact in-memory numerical fixtures."""

    train_x = np.asarray(x_train, dtype=np.float64)
    validation_x = np.asarray(x_validation, dtype=np.float64)
    train_y = np.asarray(y_train, dtype=np.float64)
    validation_y = np.asarray(y_validation, dtype=np.float64)
    if train_x.ndim != 2 or validation_x.ndim != 2:
        raise ValueError("X fixtures must be two-dimensional")
    if train_x.shape[1] != validation_x.shape[1]:
        raise ValueError("training and validation fixtures must have the same terms")
    term_names = terms or [f"x_{index}" for index in range(1, train_x.shape[1] + 1)]
    if len(term_names) != train_x.shape[1]:
        raise ValueError("term names must match the fixture width")

    row_count = len(train_y) + len(validation_y)
    timestamps = pd.date_range("2025-01-01", periods=row_count, freq="D", tz="UTC")
    frame = pd.DataFrame({PERIOD_START_UTC: timestamps, "energy_mwh": [*train_y, *validation_y]})
    combined_x = np.vstack([train_x, validation_x])
    for index, term in enumerate(term_names):
        frame[term] = combined_x[:, index]
    included_rows = pd.DataFrame({PERIOD_START_UTC: timestamps, "included": True})

    feature_recipe = FeatureSetRecipe(
        project_name="pls-test",
        prepared_data_path=Path("unused-prepared.parquet"),
        prepared_frequency=Frequency.DAILY,
    )
    recipe = ModelRunRecipe(
        project_name="pls-test",
        prepared_features_path=Path("unused-features.parquet"),
        included_rows_path=Path("unused-mask.parquet"),
        feature_recipe_path=Path("unused-features.json"),
        filter_recipe_path=Path("unused-filters.json"),
        target_column="energy_mwh",
        model_terms=term_names,
        prepared_frequency=Frequency.DAILY,
        split=ChronologicalSplit(
            kind=SplitKind.CUTOFF,
            cutoff_utc=timestamps[len(train_y)].to_pydatetime(),
        ),
        pls_components=component_count,
    )
    return build_shared_model_dataset(frame, included_rows, feature_recipe, recipe)


@pytest.fixture
def pls_dataset() -> SharedModelDataset:
    index = np.arange(24, dtype=np.float64)
    x_1 = 8.0 + 0.65 * index
    x_2 = 1.85 * x_1 + np.resize(np.array([-0.8, 0.2, 0.6, -0.1]), len(index))
    x_3 = np.sin(index / 2.7) + 0.08 * index
    x = np.column_stack([x_1, x_2, x_3])
    noise = np.resize(np.array([0.20, -0.15, 0.05, -0.10, 0.00]), len(index))
    y = 12.0 + 2.4 * x_1 - 0.55 * x_2 + 3.1 * x_3 + noise
    return _shared_dataset(
        x[:18],
        y[:18],
        x[18:],
        y[18:],
        component_count=2,
        terms=["production", "correlated_flow", "temperature"],
    )


def _reference_model(dataset: SharedModelDataset) -> PLSRegression:
    return PLSRegression(
        n_components=dataset.recipe.pls_components,
        scale=True,
        max_iter=PLS_MAX_ITER,
        tol=PLS_TOLERANCE,
        copy=True,
    ).fit(dataset.x_train, dataset.y_train)


def _reference_coefficients(reference: PLSRegression) -> NDArray[np.float64]:
    return np.asarray(reference.coef_, dtype=np.float64).reshape(-1)


def test_pls_matches_independent_sklearn_reference(pls_dataset: SharedModelDataset) -> None:
    result = fit_pls(pls_dataset)
    reference = _reference_model(pls_dataset)
    coefficients = _reference_coefficients(reference)
    expected_intercept = float(
        np.mean(pls_dataset.y_train) - np.mean(pls_dataset.x_train, axis=0) @ coefficients
    )

    np.testing.assert_allclose(
        result.train_predictions,
        np.asarray(reference.predict(pls_dataset.x_train)).reshape(-1),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        result.validation_predictions,
        np.asarray(reference.predict(pls_dataset.x_validation)).reshape(-1),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        [item.estimate_original_space for item in result.summary.coefficients],
        coefficients,
        rtol=1e-12,
        atol=1e-12,
    )
    assert result.summary.conventional_intercept_original_space == pytest.approx(
        expected_intercept, rel=1e-12, abs=1e-12
    )

    train_scores = result.scores_table.query("split == 'train'").filter(like="component_")
    validation_scores = result.scores_table.query("split == 'validation'").filter(like="component_")
    np.testing.assert_allclose(train_scores, reference.x_scores_, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        validation_scores,
        reference.transform(pls_dataset.x_validation),
        rtol=1e-12,
        atol=1e-12,
    )

    for component_index in range(pls_dataset.recipe.pls_components):
        rows = result.components_table.query("component == @component_index + 1")
        np.testing.assert_allclose(
            rows["x_weight"], reference.x_weights_[:, component_index], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            rows["x_loading"], reference.x_loadings_[:, component_index], rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            rows["x_rotation"],
            reference.x_rotations_[:, component_index],
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            rows["y_loading"],
            np.repeat(
                reference.y_loadings_[0, component_index], len(pls_dataset.recipe.model_terms)
            ),
            rtol=1e-12,
            atol=1e-12,
        )


def test_vip_matches_fixed_hand_checked_fixture() -> None:
    scores = np.array([[1.0, 0.0], [0.0, 2.0], [-1.0, 0.0], [0.0, -2.0]])
    weights = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
    y_loadings = np.array([[2.0, 0.5]])

    # Component Y sums of squares are [8, 2], and X-weight squared norms are [1.36, 1.64].
    expected = np.array([1.328422328310143, 0.6048583789091339, 0.932437911665154])
    np.testing.assert_allclose(
        calculate_vip(scores, weights, y_loadings), expected, rtol=1e-12, atol=1e-12
    )


def test_scaling_is_learned_from_training_only_and_validation_cannot_leak(
    pls_dataset: SharedModelDataset,
) -> None:
    result = fit_pls(pls_dataset)
    expected_x_center = np.mean(pls_dataset.x_train, axis=0)
    expected_x_scale = np.std(pls_dataset.x_train, axis=0, ddof=1)
    expected_y_center = float(np.mean(pls_dataset.y_train))
    expected_y_scale = float(np.std(pls_dataset.y_train, ddof=1))

    np.testing.assert_allclose(result.summary.scaling.x_center, expected_x_center)
    np.testing.assert_allclose(result.summary.scaling.x_scale_sample_std, expected_x_scale)
    assert result.summary.scaling.y_center == pytest.approx(expected_y_center)
    assert result.summary.scaling.y_scale_sample_std == pytest.approx(expected_y_scale)
    assert result.summary.scaling.standard_deviation_ddof == 1
    assert result.summary.scaling.learned_from == "training_rows_only"

    shifted_validation_x = pls_dataset.x_validation * 10_000.0 + 50_000.0
    shifted_validation_y = pls_dataset.y_validation * -2_000.0 + 900_000.0
    shifted = _shared_dataset(
        pls_dataset.x_train,
        pls_dataset.y_train,
        shifted_validation_x,
        shifted_validation_y,
        component_count=pls_dataset.recipe.pls_components,
        terms=pls_dataset.recipe.model_terms,
    )
    shifted_result = fit_pls(shifted)

    assert shifted_result.summary.scaling == result.summary.scaling
    np.testing.assert_allclose(
        [item.estimate_original_space for item in shifted_result.summary.coefficients],
        [item.estimate_original_space for item in result.summary.coefficients],
        rtol=0,
        atol=0,
    )
    np.testing.assert_allclose(shifted_result.train_predictions, result.train_predictions)
    pd.testing.assert_frame_equal(shifted_result.components_table, result.components_table)


def test_original_space_equation_reproduces_both_periods(
    pls_dataset: SharedModelDataset,
) -> None:
    result = fit_pls(pls_dataset)
    coefficients = np.asarray(
        [item.estimate_original_space for item in result.summary.coefficients], dtype=np.float64
    )
    intercept = result.summary.conventional_intercept_original_space

    np.testing.assert_allclose(
        intercept + pls_dataset.x_train @ coefficients,
        result.train_predictions,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        intercept + pls_dataset.x_validation @ coefficients,
        result.validation_predictions,
        rtol=1e-12,
        atol=1e-12,
    )


def test_original_space_equation_uses_scale_aware_forward_error_for_cancellation() -> None:
    index = np.arange(16, dtype=np.float64)
    x_1 = 1_000.0 + 1e-4 * np.sin(0.7 * index)
    x_2 = 1e4 * np.cos(0.41 * index)
    target = 100.0 + 8e5 * (x_1 - 1_000.0) + 0.002 * x_2 + 0.1 * np.sin(1.9 * index)
    predictors = np.column_stack([x_1, x_2])
    dataset = _shared_dataset(
        predictors[:12],
        target[:12],
        predictors[12:],
        target[12:],
        component_count=2,
        terms=["large_offset_small_variation", "wide_range_predictor"],
    )

    result = fit_pls(dataset)
    reference = _reference_model(dataset)
    coefficients = np.asarray(
        [item.estimate_original_space for item in result.summary.coefficients],
        dtype=np.float64,
    )
    raw_predictions = np.concatenate(
        [
            result.summary.conventional_intercept_original_space + dataset.x_train @ coefficients,
            result.summary.conventional_intercept_original_space
            + dataset.x_validation @ coefficients,
        ]
    )
    sklearn_predictions = np.concatenate(
        [
            np.asarray(reference.predict(dataset.x_train), dtype=np.float64).reshape(-1),
            np.asarray(reference.predict(dataset.x_validation), dtype=np.float64).reshape(-1),
        ]
    )
    discrepancy = np.abs(raw_predictions - sklearn_predictions)
    old_fixed_tolerance = 1e-12 + 1e-10 * np.abs(sklearn_predictions)
    parity = result.summary.raw_space_prediction_parity

    assert float(np.max(discrepancy)) > float(np.max(old_fixed_tolerance))
    assert parity.max_absolute_discrepancy == pytest.approx(float(np.max(discrepancy)))
    assert parity.max_absolute_discrepancy <= parity.max_allowed_forward_error
    np.testing.assert_allclose(
        raw_predictions,
        sklearn_predictions,
        rtol=0.0,
        atol=parity.max_allowed_forward_error,
    )


def test_component_limit_error_is_actionable() -> None:
    x_train = np.column_stack(
        [
            np.arange(1.0, 9.0),
            np.array([2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0]),
        ]
    )
    dataset = _shared_dataset(
        x_train,
        4.0 + x_train[:, 0] + 0.5 * x_train[:, 1],
        np.array([[9.0, 23.0], [10.0, 29.0], [11.0, 31.0]]),
        np.array([24.5, 28.5, 30.5]),
        component_count=3,
        terms=["throughput", "flow"],
    )

    with pytest.raises(ModelingError) as caught:
        fit_pls(dataset)
    message = str(caught.value)
    assert "Requested 3 PLS components, but the maximum is 2" in message
    assert "reduce components or remove duplicate/constant terms" in message


@pytest.mark.parametrize("constant_kind", ["term", "target"])
def test_constant_training_values_are_rejected_with_named_guidance(constant_kind: str) -> None:
    x_train = np.column_stack([np.arange(1.0, 9.0), np.arange(11.0, 19.0)])
    y_train = 3.0 + 2.0 * x_train[:, 0] - x_train[:, 1]
    if constant_kind == "term":
        x_train[:, 1] = 7.0
    else:
        y_train[:] = 42.0
    dataset = _shared_dataset(
        x_train,
        y_train,
        np.array([[9.0, 19.0], [10.0, 20.0], [11.0, 21.0]]),
        np.array([2.0, 3.0, 4.0]),
        component_count=1,
        terms=["varying_term", "constant_term"],
    )

    if constant_kind == "term":
        expected = "PLS training terms must vary; constant terms=['constant_term']"
    else:
        expected = "PLS training target must vary; all shared training Y values are equal"
    with pytest.raises(ModelingError, match=expected.replace("[", r"\[").replace("]", r"\]")):
        fit_pls(dataset)


def _mapping_keys(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _mapping_keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _mapping_keys(item)


def test_pls_tables_and_honest_inference_contract(pls_dataset: SharedModelDataset) -> None:
    result = fit_pls(pls_dataset)
    term_count = len(pls_dataset.recipe.model_terms)
    component_count = pls_dataset.recipe.pls_components

    assert result.terms_table.columns.tolist() == [
        "term",
        "coefficient_original_space",
        "coefficient_sign",
        "vip",
        "x_center_training",
        "x_scale_sample_std_training",
    ]
    assert result.terms_table["term"].tolist() == pls_dataset.recipe.model_terms
    assert result.scores_table.columns.tolist() == [
        PERIOD_START_UTC,
        "split",
        *[f"component_{index:03d}" for index in range(1, component_count + 1)],
    ]
    assert result.scores_table[PERIOD_START_UTC].tolist() == [
        *pls_dataset.train_timestamps,
        *pls_dataset.validation_timestamps,
    ]
    assert result.components_table.columns.tolist() == [
        "component",
        "term",
        "x_weight",
        "x_loading",
        "x_rotation",
        "y_loading",
    ]
    assert result.components_table.shape == (term_count * component_count, 6)

    assert result.summary.method_acceptance_status == (
        "PLS candidate — Hydro-Québec method review required"
    )
    assert result.summary.method_acceptance_status == PLS_HQ_STATUS
    assert (
        "VIP is an importance diagnostic, not a substitute" in result.summary.inference_limitation
    )

    prohibited_inference_fields = {
        "standard_error",
        "t_statistic",
        "p_value",
        "confidence_interval_lower",
        "confidence_interval_upper",
    }
    summary_fields = set(_mapping_keys(result.summary.model_dump(mode="json")))
    assert prohibited_inference_fields.isdisjoint(summary_fields)
    assert prohibited_inference_fields.isdisjoint(result.terms_table.columns)
    assert prohibited_inference_fields.isdisjoint(result.components_table.columns)
