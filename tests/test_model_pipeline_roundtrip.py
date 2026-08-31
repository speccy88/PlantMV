from __future__ import annotations

import ast
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal

from plant_energy_modeler.errors import PersistenceError
from plant_energy_modeler.model_config import ModelRunRecipe, ReplayTolerance
from plant_energy_modeler.project import (
    MODEL_ROWS_FILENAME,
    MODEL_RUN_FILENAME,
    PLS_COMPONENTS_FILENAME,
    PLS_SCORES_FILENAME,
    PLS_TERMS_FILENAME,
    PREDICTIONS_FILENAME,
    RESIDUALS_FILENAME,
    replay_model_run,
    run_feature_pipeline,
    run_model_pipeline,
)
from plant_energy_modeler.recipes import (
    FeatureSetRecipe,
    FilterSetRecipe,
    load_feature_recipe,
)

MODEL_ARTIFACT_FILENAMES = {
    MODEL_RUN_FILENAME,
    MODEL_ROWS_FILENAME,
    PREDICTIONS_FILENAME,
    RESIDUALS_FILENAME,
    PLS_TERMS_FILENAME,
    PLS_SCORES_FILENAME,
    PLS_COMPONENTS_FILENAME,
}


def _sanitized_feature_002_artifacts(tmp_path: Path) -> ModelRunRecipe:
    """Create a small, deterministic Feature 002 handoff with no plant data."""

    row_count = 32
    row = np.arange(row_count, dtype=np.float64)
    starts = pd.date_range("2026-01-01T00:00:00Z", periods=row_count, freq="h")
    production = 45.0 + 1.8 * row + 7.0 * np.sin(0.7 * row)
    ambient = 12.0 + 8.0 * np.cos(0.33 * row) + 0.15 * row
    noise = 2.1 * np.sin(1.91 * row) + 0.5 * np.cos(0.23 * row)
    target = 120.0 + 1.4 * production - 0.035 * production * ambient + noise
    ambient[5] = np.nan

    prepared = pd.DataFrame(
        {
            "period_start_utc": starts,
            "period_end_utc": starts + pd.Timedelta(1, unit="h"),
            "period_start_local": starts.tz_convert("America/Toronto"),
            "target_energy_mwh": target,
            "production": production,
            "ambient_temperature": ambient,
            "valid_duration_hours": np.ones(row_count),
            "expected_duration_hours": np.ones(row_count),
            "coverage_fraction": np.ones(row_count),
            "source_row_count": np.ones(row_count, dtype=np.int64),
            "is_complete": np.ones(row_count, dtype=bool),
        }
    )
    prepared_path = tmp_path / "sanitized_prepared_data.parquet"
    prepared.to_parquet(prepared_path, index=False, engine="pyarrow")

    feature_recipe = FeatureSetRecipe.model_validate(
        {
            "project_name": "sanitized-model-roundtrip",
            "created_at": "2026-08-31T00:00:00Z",
            "application_version": "test",
            "prepared_data_path": str(prepared_path),
            "prepared_frequency": "hourly",
            "features": [
                {
                    "name": "production_x_ambient",
                    "operation": "multiply",
                    "inputs": ["production", "ambient_temperature"],
                    "unit_label": "production-unit*degC",
                    "rationale": "Sanitized nonlinear process-state proxy used as a linear term",
                    "order": 0,
                }
            ],
        }
    )
    filter_recipe = FilterSetRecipe.model_validate(
        {
            "project_name": "sanitized-model-roundtrip",
            "created_at": "2026-08-31T00:00:00Z",
            "application_version": "test",
            "flags": [],
            "filters": [
                {
                    "name": "sanitized_known_events",
                    "operation": "manual_exclusion",
                    "timestamps": [starts[2].isoformat(), starts[27].isoformat()],
                    "reason": "Synthetic maintenance events for row-mask verification",
                    "order": 0,
                }
            ],
        }
    )
    feature_directory = tmp_path / "feature-002"
    feature_run = run_feature_pipeline(feature_recipe, filter_recipe, feature_directory)
    assert feature_run.artifacts is not None

    return ModelRunRecipe.model_validate(
        {
            "project_name": "sanitized-model-roundtrip",
            "created_at": "2026-08-31T00:00:00Z",
            "application_version": "test",
            "prepared_features_path": str(feature_run.artifacts.prepared_features),
            "included_rows_path": str(feature_run.artifacts.included_rows),
            "feature_recipe_path": str(feature_run.artifacts.feature_recipe),
            "filter_recipe_path": str(feature_run.artifacts.filter_recipe),
            "target_column": "target_energy_mwh",
            "model_terms": ["production", "production_x_ambient"],
            "prepared_frequency": "hourly",
            "split": {"kind": "cutoff", "cutoff_utc": starts[22].isoformat()},
            "pls_components": 2,
            "validation_used_iteratively": True,
            "replay_tolerance": {"relative": 1e-9, "absolute": 1e-12},
        }
    )


def _strict_json(path: Path) -> dict[str, Any]:
    def reject_nonfinite(token: str) -> None:
        raise AssertionError(f"Non-finite JSON token {token!r} in {path}")

    payload = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_nonfinite)
    assert isinstance(payload, dict)
    return payload


def _nested_keys(value: object) -> Iterator[str]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _nested_keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _nested_keys(item)


def _assert_numeric_frames_allclose(
    actual: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    relative: float,
    absolute: float,
) -> None:
    assert list(actual.columns) == list(expected.columns)
    numeric = list(actual.select_dtypes(include=["number"]).columns)
    identity = [column for column in actual.columns if column not in numeric]
    assert_frame_equal(actual[identity], expected[identity], check_exact=True)
    assert_allclose(
        actual[numeric].to_numpy(dtype=np.float64),
        expected[numeric].to_numpy(dtype=np.float64),
        rtol=relative,
        atol=absolute,
    )


def test_model_pipeline_persists_seven_inspectable_shared_row_artifacts(tmp_path: Path) -> None:
    recipe = _sanitized_feature_002_artifacts(tmp_path)
    output = tmp_path / "model-run"
    run = run_model_pipeline(recipe, output)

    assert run.artifacts is not None
    assert {path.name for path in output.iterdir()} == MODEL_ARTIFACT_FILENAMES
    assert run.artifacts.model_run.name == MODEL_RUN_FILENAME

    model_rows = pd.read_parquet(output / MODEL_ROWS_FILENAME, engine="pyarrow")
    predictions = pd.read_parquet(output / PREDICTIONS_FILENAME, engine="pyarrow")
    residuals = pd.read_parquet(output / RESIDUALS_FILENAME, engine="pyarrow")
    pls_terms = pd.read_parquet(output / PLS_TERMS_FILENAME, engine="pyarrow")
    pls_scores = pd.read_parquet(output / PLS_SCORES_FILENAME, engine="pyarrow")
    pls_components = pd.read_parquet(output / PLS_COMPONENTS_FILENAME, engine="pyarrow")

    assert list(model_rows.columns) == [
        "period_start_utc",
        "feature_002_included",
        "complete_case",
        "shared_complete_case",
        "selected_for_model",
        "split",
    ]
    assert list(predictions.columns) == [
        "observation_index",
        "period_start_utc",
        "split",
        "actual",
        "ols_predicted",
        "pls_predicted",
    ]
    assert list(residuals.columns) == [
        "observation_index",
        "period_start_utc",
        "split",
        "ols_residual_actual_minus_predicted",
        "pls_residual_actual_minus_predicted",
    ]
    assert list(pls_terms.columns) == [
        "term",
        "coefficient_original_space",
        "coefficient_sign",
        "vip",
        "x_center_training",
        "x_scale_sample_std_training",
    ]
    assert list(pls_scores.columns) == [
        "period_start_utc",
        "split",
        "component_001",
        "component_002",
    ]
    assert list(pls_components.columns) == [
        "component",
        "term",
        "x_weight",
        "x_loading",
        "x_rotation",
        "y_loading",
    ]

    selected_identity = model_rows.loc[
        model_rows["selected_for_model"], ["period_start_utc", "split"]
    ].reset_index(drop=True)
    assert_frame_equal(
        predictions[["period_start_utc", "split"]], selected_identity, check_exact=True
    )
    assert_frame_equal(
        residuals[["period_start_utc", "split"]], selected_identity, check_exact=True
    )
    assert_frame_equal(
        pls_scores[["period_start_utc", "split"]],
        selected_identity,
        check_exact=True,
        check_dtype=False,
    )
    assert_frame_equal(
        predictions[["observation_index", "period_start_utc", "split"]],
        residuals[["observation_index", "period_start_utc", "split"]],
        check_exact=True,
    )
    assert_allclose(
        predictions["actual"] - predictions["ols_predicted"],
        residuals["ols_residual_actual_minus_predicted"],
    )
    assert_allclose(
        predictions["actual"] - predictions["pls_predicted"],
        residuals["pls_residual_actual_minus_predicted"],
    )

    comparison_identity = [(item.method.value, item.period.value) for item in run.comparison]
    assert comparison_identity == [
        ("ols", "train"),
        ("ols", "validation"),
        ("pls", "train"),
        ("pls", "validation"),
    ]
    audit = run.dataset.audit
    assert [item.row_count for item in run.comparison] == [
        audit.train_row_count,
        audit.validation_row_count,
        audit.train_row_count,
        audit.validation_row_count,
    ]
    assert run.ols.summary.train_prediction_metrics.row_count == audit.train_row_count
    assert run.pls.summary.train_prediction_metrics.row_count == audit.train_row_count
    assert run.ols.summary.validation_prediction_metrics.row_count == audit.validation_row_count
    assert run.pls.summary.validation_prediction_metrics.row_count == audit.validation_row_count

    manifest = _strict_json(output / MODEL_RUN_FILENAME)
    assert manifest["schema_version"] == "0.1"
    assert manifest["artifact_kind"] == "model_run"
    assert manifest["dataset"]["audit"]["common_complete_case"] is True
    assert manifest["dataset"]["audit"]["complete_case_excluded_from_included_count"] == 1
    assert manifest["dataset"]["lineage"]["model_term_count"] == 2
    assert manifest["dataset"]["lineage"]["distinct_raw_source_count"] == 2
    assert manifest["validation_context"] == {
        "label": "Development validation used for tuning",
        "used_iteratively_for_selection": True,
    }
    assert set(manifest["artifacts"]) == {
        "model_rows",
        "predictions",
        "residuals",
        "pls_terms",
        "pls_scores",
        "pls_components",
    }
    for artifact in manifest["artifacts"].values():
        artifact_path = output / artifact["file"]
        assert artifact_path.is_file()
        assert len(pd.read_parquet(artifact_path, engine="pyarrow")) == artifact["row_count"]

    assert len(manifest["results"]["comparison"]) == 4
    context = manifest["results"]["method_specific_context"]
    assert set(context) == {
        "ols_maximum_vif",
        "ols_maximum_vif_is_infinite",
        "ols_coefficient_signs",
        "pls_component_count",
        "pls_vip",
        "pls_coefficient_signs",
    }
    assert context["pls_component_count"] == 2
    assert set(context["pls_vip"]) == set(recipe.model_terms)
    assert manifest["library_versions"]["statsmodels"] != "not-installed"
    assert manifest["library_versions"]["scikit-learn"] != "not-installed"

    pls_result = manifest["results"]["pls"]
    assert pls_result["method_acceptance_status"] == (
        "PLS candidate — Hydro-Québec method review required"
    )
    pls_keys = set(_nested_keys(pls_result))
    assert pls_keys.isdisjoint(
        {
            "standard_error",
            "t_statistic",
            "p_value",
            "confidence_interval_lower",
            "confidence_interval_upper",
        }
    )


def test_saved_model_wrapper_replays_all_declared_numeric_artifacts(tmp_path: Path) -> None:
    recipe = _sanitized_feature_002_artifacts(tmp_path)
    first_directory = tmp_path / "first-model-run"
    first = run_model_pipeline(recipe, first_directory)
    replay_directory = tmp_path / "replayed-model-run"
    replayed = replay_model_run(first_directory / MODEL_RUN_FILENAME, replay_directory)

    relative = recipe.replay_tolerance.relative
    absolute = recipe.replay_tolerance.absolute
    assert first.dataset.train_timestamps.equals(replayed.dataset.train_timestamps)
    assert first.dataset.validation_timestamps.equals(replayed.dataset.validation_timestamps)
    assert_frame_equal(first.dataset.row_mask, replayed.dataset.row_mask, check_exact=True)

    first_ols = np.asarray(
        [coefficient.estimate for coefficient in first.ols.summary.coefficients], dtype=np.float64
    )
    replay_ols = np.asarray(
        [coefficient.estimate for coefficient in replayed.ols.summary.coefficients],
        dtype=np.float64,
    )
    first_pls = np.asarray(
        [item.estimate_original_space for item in first.pls.summary.coefficients],
        dtype=np.float64,
    )
    replay_pls = np.asarray(
        [item.estimate_original_space for item in replayed.pls.summary.coefficients],
        dtype=np.float64,
    )
    assert_allclose(first_ols, replay_ols, rtol=relative, atol=absolute)
    assert_allclose(first_pls, replay_pls, rtol=relative, atol=absolute)
    assert_allclose(
        first.pls.summary.conventional_intercept_original_space,
        replayed.pls.summary.conventional_intercept_original_space,
        rtol=relative,
        atol=absolute,
    )

    _assert_numeric_frames_allclose(
        first.predictions,
        replayed.predictions,
        relative=relative,
        absolute=absolute,
    )
    _assert_numeric_frames_allclose(
        first.residuals,
        replayed.residuals,
        relative=relative,
        absolute=absolute,
    )
    _assert_numeric_frames_allclose(
        first.pls.terms_table,
        replayed.pls.terms_table,
        relative=relative,
        absolute=absolute,
    )
    _assert_numeric_frames_allclose(
        first.pls.scores_table,
        replayed.pls.scores_table,
        relative=relative,
        absolute=absolute,
    )
    _assert_numeric_frames_allclose(
        first.pls.components_table,
        replayed.pls.components_table,
        relative=relative,
        absolute=absolute,
    )

    first_comparison = [item.model_dump(mode="json") for item in first.comparison]
    replay_comparison = [item.model_dump(mode="json") for item in replayed.comparison]
    assert first_comparison == replay_comparison
    assert _strict_json(first_directory / MODEL_RUN_FILENAME) == _strict_json(
        replay_directory / MODEL_RUN_FILENAME
    )


def test_replay_rejects_training_data_drift_before_writing_output(tmp_path: Path) -> None:
    recipe = _sanitized_feature_002_artifacts(tmp_path)
    reference_directory = tmp_path / "reference-model-run"
    reference = run_model_pipeline(recipe, reference_directory)
    training_timestamp = reference.dataset.train_timestamps[0]

    feature_recipe = load_feature_recipe(recipe.feature_recipe_path)
    for data_path in (feature_recipe.prepared_data_path, recipe.prepared_features_path):
        changed_data = pd.read_parquet(data_path, engine="pyarrow")
        changed_row = changed_data["period_start_utc"].eq(training_timestamp)
        assert int(changed_row.sum()) == 1
        changed_data.loc[changed_row, "target_energy_mwh"] += 5_000.0
        changed_data.to_parquet(data_path, index=False, engine="pyarrow")

    failed_output = tmp_path / "failed-replay-output"
    with pytest.raises(PersistenceError, match=r"Model replay parity failed at model_run\.json"):
        replay_model_run(reference_directory / MODEL_RUN_FILENAME, failed_output)
    assert not failed_output.exists()


def test_replay_rejects_tampered_prediction_artifact(tmp_path: Path) -> None:
    recipe = _sanitized_feature_002_artifacts(tmp_path)
    reference_directory = tmp_path / "reference-model-run"
    run_model_pipeline(recipe, reference_directory)

    predictions_path = reference_directory / PREDICTIONS_FILENAME
    changed_predictions = pd.read_parquet(predictions_path, engine="pyarrow")
    changed_predictions.loc[0, "ols_predicted"] += 1.0
    changed_predictions.to_parquet(predictions_path, index=False, engine="pyarrow")

    with pytest.raises(
        PersistenceError,
        match=r"Model replay parity failed at predictions\.parquet\.ols_predicted",
    ):
        replay_model_run(reference_directory / MODEL_RUN_FILENAME)


@pytest.mark.parametrize(
    ("artifact_filename", "column_name", "corruption"),
    [
        (MODEL_ROWS_FILENAME, "feature_002_included", "bool_to_int"),
        (PREDICTIONS_FILENAME, "observation_index", "int_to_float"),
        (PREDICTIONS_FILENAME, "period_start_utc", "utc_to_toronto"),
    ],
)
def test_replay_rejects_artifact_schema_corruption(
    tmp_path: Path,
    artifact_filename: str,
    column_name: str,
    corruption: str,
) -> None:
    recipe = _sanitized_feature_002_artifacts(tmp_path)
    reference_directory = tmp_path / "reference-model-run"
    run_model_pipeline(recipe, reference_directory)

    artifact_path = reference_directory / artifact_filename
    artifact = pd.read_parquet(artifact_path, engine="pyarrow")
    if corruption == "bool_to_int":
        artifact[column_name] = artifact[column_name].astype("int64")
    elif corruption == "int_to_float":
        artifact[column_name] = artifact[column_name].astype("float64")
    else:
        assert corruption == "utc_to_toronto"
        artifact[column_name] = artifact[column_name].dt.tz_convert("America/Toronto")
    artifact.to_parquet(artifact_path, index=False, engine="pyarrow")

    with pytest.raises(
        PersistenceError,
        match=rf"Model replay parity failed at {artifact_filename}\.{column_name}",
    ):
        replay_model_run(reference_directory / MODEL_RUN_FILENAME)


def test_replay_json_requires_exact_integer_and_float_types(tmp_path: Path) -> None:
    recipe = _sanitized_feature_002_artifacts(tmp_path)
    reference_directory = tmp_path / "reference-model-run"
    run_model_pipeline(recipe, reference_directory)

    manifest_path = reference_directory / MODEL_RUN_FILENAME
    manifest = _strict_json(manifest_path)
    row_count = manifest["results"]["comparison"][0]["row_count"]
    assert type(row_count) is int
    manifest["results"]["comparison"][0]["row_count"] = float(row_count)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(
        PersistenceError,
        match=r"Model replay parity failed at model_run\.json\.results\.comparison\[0\]\.row_count",
    ):
        replay_model_run(manifest_path)


def test_replay_uses_declared_asymmetric_expected_value_tolerance(tmp_path: Path) -> None:
    recipe = _sanitized_feature_002_artifacts(tmp_path).model_copy(
        update={
            "replay_tolerance": ReplayTolerance(relative=0.1, absolute=0.0),
        }
    )
    reference_directory = tmp_path / "reference-model-run"
    run_model_pipeline(recipe, reference_directory)

    manifest_path = reference_directory / MODEL_RUN_FILENAME
    manifest = _strict_json(manifest_path)
    actual = float(manifest["results"]["pls"]["conventional_intercept_original_space"])
    expected = actual * 0.905
    difference = abs(actual - expected)
    assert difference > recipe.replay_tolerance.relative * abs(expected)
    assert difference < recipe.replay_tolerance.relative * abs(actual)
    manifest["results"]["pls"]["conventional_intercept_original_space"] = expected
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(
        PersistenceError,
        match=(
            r"Model replay parity failed at model_run\.json\.results\.pls\."
            r"conventional_intercept_original_space"
        ),
    ):
        replay_model_run(manifest_path)


def test_model_pipeline_rejects_feature_recipe_drift_from_saved_audits(tmp_path: Path) -> None:
    recipe = _sanitized_feature_002_artifacts(tmp_path)
    wrapper = _strict_json(recipe.feature_recipe_path)
    wrapper["recipe"]["features"][0]["operation"] = "add"
    recipe.feature_recipe_path.write_text(json.dumps(wrapper), encoding="utf-8")

    with pytest.raises(
        PersistenceError,
        match="Saved Feature 002 feature audits do not reproduce",
    ):
        run_model_pipeline(recipe)


def test_model_pipeline_rejects_filter_recipe_drift_from_saved_audits(tmp_path: Path) -> None:
    recipe = _sanitized_feature_002_artifacts(tmp_path)
    wrapper = _strict_json(recipe.filter_recipe_path)
    timestamps = wrapper["recipe"]["filters"][0]["timestamps"]
    assert len(timestamps) == 2
    wrapper["recipe"]["filters"][0]["timestamps"] = timestamps[:1]
    recipe.filter_recipe_path.write_text(json.dumps(wrapper), encoding="utf-8")

    with pytest.raises(
        PersistenceError,
        match="Saved Feature 002 filter audits do not reproduce",
    ):
        run_model_pipeline(recipe)


@pytest.mark.parametrize("wrapper_kind", ["feature", "filter"])
def test_model_pipeline_rejects_feature_002_wrapper_schema_drift(
    tmp_path: Path, wrapper_kind: str
) -> None:
    recipe = _sanitized_feature_002_artifacts(tmp_path)
    wrapper_path = (
        recipe.feature_recipe_path if wrapper_kind == "feature" else recipe.filter_recipe_path
    )
    wrapper = _strict_json(wrapper_path)
    wrapper["schema_version"] = "999.0"
    wrapper_path.write_text(json.dumps(wrapper), encoding="utf-8")

    with pytest.raises(
        PersistenceError,
        match=rf"{wrapper_kind.capitalize()} recipe wrapper schema_version disagrees",
    ):
        run_model_pipeline(recipe)


def test_mask_alignment_uses_utc_identity_and_rejects_mismatched_keys(tmp_path: Path) -> None:
    recipe = _sanitized_feature_002_artifacts(tmp_path)
    baseline = run_model_pipeline(recipe)
    mask = pd.read_parquet(recipe.included_rows_path, engine="pyarrow")
    mask.sample(frac=1.0, random_state=718).reset_index(drop=True).to_parquet(
        recipe.included_rows_path,
        index=False,
        engine="pyarrow",
    )
    shuffled = run_model_pipeline(recipe)

    assert_frame_equal(baseline.dataset.row_mask, shuffled.dataset.row_mask, check_exact=True)
    assert_frame_equal(baseline.predictions, shuffled.predictions, check_exact=True)
    assert_frame_equal(baseline.residuals, shuffled.residuals, check_exact=True)

    mismatched = pd.read_parquet(recipe.included_rows_path, engine="pyarrow")
    mismatched.loc[0, "period_start_utc"] = mismatched.loc[0, "period_start_utc"] + pd.Timedelta(
        365, unit="D"
    )
    mismatched.to_parquet(recipe.included_rows_path, index=False, engine="pyarrow")
    with pytest.raises(
        PersistenceError,
        match="Saved Feature 002 Parquet artifacts do not reproduce",
    ):
        run_model_pipeline(recipe)


def test_feature_003_scope_ast_has_no_ui_or_deferred_modeling_implementation() -> None:
    package_root = Path(__file__).parents[1] / "src" / "plant_energy_modeler"
    feature_003_modules = [
        package_root / "model_config.py",
        package_root / "modeling.py",
        package_root / "metrics.py",
        package_root / "ols.py",
        package_root / "pls.py",
        package_root / "project.py",
    ]
    forbidden_import_roots = {"streamlit"}
    forbidden_symbols = {
        "pca",
        "cusum",
        "fsu",
        "q_squared",
        "bootstrap_inference",
        "rolling_origin",
        "automatic_model_search",
    }
    violations: list[tuple[str, str]] = []

    for path in feature_003_modules:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".", maxsplit=1)[0] in forbidden_import_roots:
                        violations.append((path.name, f"import:{alias.name}"))
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module.split(".", maxsplit=1)[0] in forbidden_import_roots:
                    violations.append((path.name, f"import:{module}"))
                if module == "sklearn.decomposition" and any(
                    alias.name.casefold() == "pca" for alias in node.names
                ):
                    violations.append((path.name, "import:sklearn.decomposition.PCA"))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name.casefold() in forbidden_symbols:
                    violations.append((path.name, f"definition:{node.name}"))
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id.casefold() in forbidden_symbols:
                    violations.append((path.name, f"call:{node.func.id}"))
                elif (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr.casefold() in forbidden_symbols
                ):
                    violations.append((path.name, f"call:{node.func.attr}"))

    assert violations == []
