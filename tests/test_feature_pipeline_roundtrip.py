import ast
import json
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

from plant_energy_modeler.project import (
    FEATURE_RECIPE_FILENAME,
    FILTER_RECIPE_FILENAME,
    INCLUDED_ROWS_FILENAME,
    PREPARED_FEATURES_FILENAME,
    run_feature_pipeline,
)
from plant_energy_modeler.recipes import (
    FeatureSetRecipe,
    FilterSetRecipe,
    load_feature_recipe,
    load_filter_recipe,
)


def test_saved_recipes_reproduce_features_flags_mask_and_audits(
    prepared_frame_factory, tmp_path: Path
) -> None:
    prepared = prepared_frame_factory(
        periods=6,
        production=[0.0, 10.0, 20.0, 30.0, 40.0, 50.0],
        flow=[2.0, 2.0, 0.0, 5.0, 5.0, 5.0],
    )
    prepared_path = tmp_path / "prepared_data.parquet"
    prepared.to_parquet(prepared_path, index=False)
    feature_recipe = FeatureSetRecipe.model_validate(
        {
            "project_name": "roundtrip",
            "created_at": "2026-08-31T00:00:00Z",
            "application_version": "test",
            "prepared_data_path": str(prepared_path),
            "prepared_frequency": "hourly",
            "features": [
                {
                    "name": "production_per_flow",
                    "operation": "divide",
                    "inputs": ["production", "flow"],
                    "unit_label": "unit/unit",
                    "rationale": "Normalized process intensity",
                    "order": 0,
                },
                {
                    "name": "production_lag",
                    "operation": "lag",
                    "inputs": ["production"],
                    "unit_label": "unit",
                    "rationale": "Previous-period production response",
                    "order": 1,
                    "periods": 1,
                },
                {
                    "name": "production_mean",
                    "operation": "rolling_mean",
                    "inputs": ["production"],
                    "unit_label": "unit",
                    "rationale": "Three-period production level",
                    "order": 2,
                    "window": 3,
                    "min_periods": 1,
                    "include_current": True,
                },
            ],
        }
    )
    filter_recipe = FilterSetRecipe.model_validate(
        {
            "project_name": "roundtrip",
            "created_at": "2026-08-31T00:00:00Z",
            "application_version": "test",
            "flags": [
                {
                    "name": "production_iqr",
                    "column": "production",
                    "method": "iqr",
                    "multiplier": 1.0,
                    "rationale": "Preview exceptional production",
                    "order": 0,
                }
            ],
            "filters": [
                {
                    "name": "production_stops",
                    "operation": "production_stop",
                    "column": "production",
                    "threshold": 10.0,
                    "reason": "Exclude confirmed production stops",
                    "order": 0,
                },
                {
                    "name": "known_event",
                    "operation": "manual_exclusion",
                    "timestamps": [prepared.loc[4, "period_start_utc"].isoformat()],
                    "reason": "Known maintenance event",
                    "order": 1,
                },
            ],
        }
    )
    first_output = tmp_path / "first"
    first = run_feature_pipeline(feature_recipe, filter_recipe, first_output)

    assert {path.name for path in first_output.iterdir()} == {
        FEATURE_RECIPE_FILENAME,
        FILTER_RECIPE_FILENAME,
        PREPARED_FEATURES_FILENAME,
        INCLUDED_ROWS_FILENAME,
    }
    loaded_feature = load_feature_recipe(first_output / FEATURE_RECIPE_FILENAME)
    loaded_filter = load_filter_recipe(first_output / FILTER_RECIPE_FILENAME)
    second_output = tmp_path / "second"
    second = run_feature_pipeline(loaded_feature, loaded_filter, second_output)

    assert_frame_equal(first.prepared_features, second.prepared_features, check_exact=True)
    assert_frame_equal(first.included_rows, second.included_rows, check_exact=True)
    assert first.feature_manifest == second.feature_manifest
    assert first.filter_manifest == second.filter_manifest
    assert (first_output / FEATURE_RECIPE_FILENAME).read_bytes() == (
        second_output / FEATURE_RECIPE_FILENAME
    ).read_bytes()
    assert (first_output / FILTER_RECIPE_FILENAME).read_bytes() == (
        second_output / FILTER_RECIPE_FILENAME
    ).read_bytes()
    assert first.prepared_features.loc[2, "production_per_flow"] != float("inf")
    assert pd.isna(first.prepared_features.loc[2, "production_per_flow"])
    assert first.included_rows["included"].tolist() == [False, True, True, True, False, True]

    feature_payload = json.loads((first_output / FEATURE_RECIPE_FILENAME).read_text())
    filter_payload = json.loads((first_output / FILTER_RECIPE_FILENAME).read_text())
    assert feature_payload["result"]["feature_audits"][1]["direction_statement"]
    assert feature_payload["result"]["warnings"][0]["count"] == 1
    assert filter_payload["result"]["filter_audits"][0]["rows_before"] == 6
    assert filter_payload["result"]["filter_audits"][0]["rows_after"] == 5


def test_feature_implementation_has_no_dynamic_eval_or_exec() -> None:
    source_root = Path(__file__).parents[1] / "src" / "plant_energy_modeler"
    forbidden_calls: list[tuple[str, str]] = []
    for path in source_root.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in {"eval", "exec"}:
                    forbidden_calls.append((path.name, node.func.id))
    assert forbidden_calls == []
