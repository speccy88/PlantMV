from datetime import datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from plant_energy_modeler.recipes import (
    FeatureDefinition,
    FeatureSetRecipe,
    FilterDefinition,
    FilterSetRecipe,
    OutlierFlagDefinition,
)


def feature(
    name: str,
    operation: str,
    inputs: list[str],
    order: int,
    **settings: object,
) -> dict[str, object]:
    return {
        "name": name,
        "operation": operation,
        "inputs": inputs,
        "unit_label": "unit",
        "rationale": "Engineering rationale",
        "order": order,
        **settings,
    }


def feature_set(definitions: list[dict[str, object]]) -> FeatureSetRecipe:
    return FeatureSetRecipe.model_validate(
        {
            "project_name": "test",
            "prepared_data_path": "prepared.parquet",
            "prepared_frequency": "hourly",
            "features": definitions,
        }
    )


def test_all_six_operations_have_closed_explicit_contracts() -> None:
    recipe = feature_set(
        [
            feature("sum", "add", ["a", "b"], 0),
            feature("difference", "subtract", ["a", "b"], 1),
            feature("interaction", "multiply", ["a", "b"], 2),
            feature("ratio", "divide", ["a", "b"], 3),
            feature("a_lag", "lag", ["a"], 4, periods=1),
            feature("a_mean", "rolling_mean", ["a"], 5, window=3),
        ]
    )

    assert [item.operation.value for item in recipe.ordered_features()] == [
        "add",
        "subtract",
        "multiply",
        "divide",
        "lag",
        "rolling_mean",
    ]
    assert recipe.features[3].zero_denominator_policy == "missing_with_warning"
    assert recipe.features[4].lag_direction == "earlier_source_to_current"
    assert recipe.features[5].min_periods == 3
    assert recipe.features[5].include_current is True


@pytest.mark.parametrize(
    ("definition", "message"),
    [
        (feature("bad", "add", ["a"], 0), "exactly two"),
        (feature("bad", "lag", ["a"], 0), "positive periods"),
        (
            feature("bad", "rolling_mean", ["a"], 0, window=2, min_periods=3),
            "cannot exceed",
        ),
        (feature("bad", "unknown", ["a"], 0), "Input should be"),
    ],
)
def test_invalid_feature_shapes_are_rejected(definition: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        FeatureDefinition.model_validate(definition)


def test_duplicate_forward_self_and_cycles_are_rejected() -> None:
    with pytest.raises(ValidationError, match="names must be unique"):
        feature_set([feature("same", "add", ["a", "b"], 0), feature("same", "add", ["a", "b"], 1)])
    with pytest.raises(ValidationError, match="earlier order"):
        feature_set(
            [
                feature("uses_later", "add", ["later", "a"], 0),
                feature("later", "add", ["a", "b"], 1),
            ]
        )
    with pytest.raises(ValidationError, match="cyclic"):
        feature_set([feature("self", "add", ["self", "a"], 0)])
    with pytest.raises(ValidationError, match="cyclic"):
        feature_set(
            [
                feature("first", "add", ["second", "a"], 0),
                feature("second", "add", ["first", "b"], 1),
            ]
        )


def test_extra_fields_and_duplicate_order_are_rejected() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        FeatureDefinition.model_validate(
            {**feature("sum", "add", ["a", "b"], 0), "python_expression": "a+b"}
        )
    with pytest.raises(ValidationError, match="order values must be unique"):
        feature_set([feature("one", "add", ["a", "b"], 0), feature("two", "add", ["a", "b"], 0)])


def test_outlier_and_filter_contract_validation() -> None:
    flag = OutlierFlagDefinition.model_validate(
        {
            "name": "high_x",
            "column": "x",
            "method": "iqr",
            "rationale": "Investigate exceptional values",
            "order": 0,
        }
    )
    assert flag.multiplier == 1.5
    with pytest.raises(ValidationError, match="must include a UTC offset"):
        FilterDefinition.model_validate(
            {
                "name": "manual",
                "operation": "manual_exclusion",
                "order": 0,
                "reason": "Known maintenance",
                "timestamps": [datetime(2026, 1, 1)],
            }
        )
    with pytest.raises(ValidationError, match="must not be blank"):
        FilterDefinition.model_validate(
            {
                "name": "manual",
                "operation": "manual_exclusion",
                "order": 0,
                "reason": "  ",
                "timestamps": ["2026-01-01T00:00:00Z"],
            }
        )
    with pytest.raises(ValidationError, match="unknown flag"):
        FilterSetRecipe.model_validate(
            {
                "project_name": "test",
                "filters": [
                    {
                        "name": "remove",
                        "operation": "exclude_flagged",
                        "order": 0,
                        "reason": "Reviewed flag",
                        "flag_name": "missing_flag",
                    }
                ],
            }
        )


def test_feature_recipe_resolves_relative_prepared_path(tmp_path: Path) -> None:
    recipe = feature_set([])
    resolved = recipe.resolved(tmp_path)
    assert resolved.prepared_data_path == (tmp_path / "prepared.parquet").resolve()
