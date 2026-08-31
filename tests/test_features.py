from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from plant_energy_modeler.errors import FeatureEngineeringError
from plant_energy_modeler.features import apply_feature_recipe
from plant_energy_modeler.recipes import FeatureSetRecipe


def definition(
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
        "rationale": "Process-based test rationale",
        "order": order,
        **settings,
    }


def recipe(features: list[dict[str, object]], frequency: str = "hourly") -> FeatureSetRecipe:
    return FeatureSetRecipe.model_validate(
        {
            "project_name": "test",
            "prepared_data_path": Path("unused.parquet"),
            "prepared_frequency": frequency,
            "features": features,
        }
    )


def test_all_feature_operations_match_hand_calculations(prepared_frame_factory) -> None:
    frame = prepared_frame_factory(
        periods=4,
        a=[1.0, 2.0, np.nan, 4.0],
        b=[2.0, 0.0, 3.0, np.nan],
        x=[10.0, 20.0, 30.0, 40.0],
    )
    configured = recipe(
        [
            definition("sum", "add", ["a", "b"], 0),
            definition("difference", "subtract", ["a", "b"], 1),
            definition("interaction", "multiply", ["a", "b"], 2),
            definition("ratio", "divide", ["a", "b"], 3),
            definition("x_lag", "lag", ["x"], 4, periods=1),
            definition(
                "x_mean",
                "rolling_mean",
                ["x"],
                5,
                window=3,
                min_periods=1,
                include_current=True,
            ),
        ]
    )

    result = apply_feature_recipe(frame, configured)

    assert_series_equal(result.frame["sum"], pd.Series([3.0, 2.0, np.nan, np.nan], name="sum"))
    assert_series_equal(
        result.frame["difference"],
        pd.Series([-1.0, 2.0, np.nan, np.nan], name="difference"),
    )
    assert_series_equal(
        result.frame["interaction"],
        pd.Series([2.0, 0.0, np.nan, np.nan], name="interaction"),
    )
    assert_series_equal(
        result.frame["ratio"], pd.Series([0.5, np.nan, np.nan, np.nan], name="ratio")
    )
    assert_series_equal(result.frame["x_lag"], pd.Series([np.nan, 10.0, 20.0, 30.0], name="x_lag"))
    assert_series_equal(result.frame["x_mean"], pd.Series([10.0, 15.0, 20.0, 30.0], name="x_mean"))
    assert len(result.warnings) == 1
    assert result.warnings[0].code == "division_by_zero_missing"
    assert result.warnings[0].count == 1
    assert result.warnings[0].affected_timestamps == [frame.loc[1, "period_start_utc"].isoformat()]
    assert not np.isinf(result.frame.select_dtypes(include="number")).any().any()
    assert "earlier prepared period" in (result.audits[4].direction_statement or "")


def test_strict_division_policy_raises(prepared_frame_factory) -> None:
    frame = prepared_frame_factory(periods=2, a=[1.0, 2.0], b=[1.0, -0.0])
    configured = recipe(
        [
            definition(
                "ratio",
                "divide",
                ["a", "b"],
                0,
                zero_denominator_policy="error",
            )
        ]
    )
    with pytest.raises(FeatureEngineeringError, match="zero denominators"):
        apply_feature_recipe(frame, configured)


def test_rolling_current_exclusion_and_minimum_periods(prepared_frame_factory) -> None:
    frame = prepared_frame_factory(periods=4, x=[10.0, 20.0, 30.0, 40.0])
    configured = recipe(
        [
            definition(
                "mean",
                "rolling_mean",
                ["x"],
                0,
                window=3,
                min_periods=2,
                include_current=False,
            )
        ]
    )
    result = apply_feature_recipe(frame, configured)
    assert_series_equal(result.frame["mean"], pd.Series([np.nan, np.nan, 15.0, 20.0], name="mean"))


def _daily_frame(local_start: str, periods: int, values: list[float]) -> pd.DataFrame:
    boundaries = pd.date_range(local_start, periods=periods + 1, freq="D", tz="America/Toronto")
    local = boundaries[:-1]
    local_end = boundaries[1:]
    start_utc = local.tz_convert("UTC")
    end_utc = local_end.tz_convert("UTC")
    return pd.DataFrame(
        {
            "period_start_utc": start_utc,
            "period_end_utc": end_utc,
            "period_start_local": local,
            "target_energy_mwh": [100.0] * periods,
            "x": values,
        }
    )


def test_daily_lag_is_dst_safe_and_does_not_bridge_a_missing_day() -> None:
    full = _daily_frame("2026-03-06", 5, [1.0, 2.0, 3.0, 4.0, 5.0])
    configured = recipe([definition("lag", "lag", ["x"], 0, periods=1)], "daily")

    complete = apply_feature_recipe(full, configured).frame
    assert complete.loc[3, "lag"] == 3.0
    assert (
        complete.loc[3, "period_start_utc"] - complete.loc[2, "period_start_utc"]
    ).total_seconds() == 23 * 3600

    gapped = full.drop(index=2).reset_index(drop=True)
    gapped_result = apply_feature_recipe(gapped, configured).frame
    assert pd.isna(gapped_result.loc[2, "lag"])


def test_chained_feature_lineage_is_preserved(prepared_frame_factory) -> None:
    frame = prepared_frame_factory(periods=2, a=[2.0, 3.0], b=[4.0, 5.0])
    configured = recipe(
        [
            definition("sum", "add", ["a", "b"], 0),
            definition("scaled", "multiply", ["sum", "a"], 1),
        ]
    )
    result = apply_feature_recipe(frame, configured)
    assert result.frame["scaled"].tolist() == [12.0, 24.0]
    assert result.audits[1].raw_source_columns == ["a", "b"]


@pytest.mark.parametrize(
    ("features", "message"),
    [
        ([definition("period_start_utc", "add", ["a", "b"], 0)], "collides"),
        ([definition("new", "add", ["a", "missing"], 0)], "missing column"),
        ([definition("new", "add", ["a", "label"], 0)], "requires numeric"),
    ],
)
def test_runtime_column_errors_are_actionable(
    prepared_frame_factory, features: list[dict[str, object]], message: str
) -> None:
    frame = prepared_frame_factory(periods=2, a=[1.0, 2.0], b=[2.0, 3.0], label=["x", "y"])
    with pytest.raises(FeatureEngineeringError, match=message):
        apply_feature_recipe(frame, recipe(features))


def test_input_is_not_mutated(prepared_frame_factory) -> None:
    frame = prepared_frame_factory(periods=2, a=[1.0, 2.0], b=[2.0, 3.0])
    original = frame.copy(deep=True)
    apply_feature_recipe(frame, recipe([definition("sum", "add", ["a", "b"], 0)]))
    pd.testing.assert_frame_equal(frame, original)
