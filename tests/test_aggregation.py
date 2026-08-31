from datetime import timedelta

import pandas as pd
import pytest

from plant_energy_modeler.project import prepare


def test_uncovered_period_remains_visible(recipe_factory, write_csv) -> None:
    path = write_csv(
        pd.DataFrame(
            {
                "timestamp": ["2024-01-01T00:00:00Z", "2024-01-01T02:00:00Z"],
                "end": ["2024-01-01T01:00:00Z", "2024-01-01T03:00:00Z"],
                "target": [5.0, 5.0],
            }
        )
    )
    recipe = recipe_factory(
        path,
        interval_end_column="end",
        nominal_interval_minutes=None,
        last_interval_policy="use_explicit_end",
    )
    prepared = prepare(recipe).prepared
    assert len(prepared) == 3
    assert prepared["coverage_fraction"].tolist() == [1.0, 0.0, 1.0]
    assert pd.isna(prepared.iloc[1]["target_energy_mwh"])
    assert not bool(prepared.iloc[1]["is_complete"])


def test_drop_incomplete_periods_is_explicit(recipe_factory, write_csv) -> None:
    path = write_csv(
        pd.DataFrame(
            {
                "timestamp": ["2024-01-01T00:00:00Z", "2024-01-01T02:00:00Z"],
                "end": ["2024-01-01T01:00:00Z", "2024-01-01T03:00:00Z"],
                "target": [5.0, 5.0],
            }
        )
    )
    recipe = recipe_factory(
        path,
        interval_end_column="end",
        nominal_interval_minutes=None,
        last_interval_policy="use_explicit_end",
        drop_incomplete_periods=True,
    )
    result = prepare(recipe)
    assert len(result.prepared) == 2
    assert result.quality.dropped_incomplete_periods == 1


def test_completeness_threshold_is_inclusive(recipe_factory, write_csv) -> None:
    path = write_csv(
        pd.DataFrame(
            {
                "timestamp": ["2024-01-01T00:00:00Z"],
                "end": ["2024-01-01T00:30:00Z"],
                "target": [1.0],
            }
        )
    )
    recipe = recipe_factory(
        path,
        interval_end_column="end",
        nominal_interval_minutes=None,
        last_interval_policy="use_explicit_end",
        completeness_threshold=0.5,
    )
    assert bool(prepare(recipe).prepared.iloc[0]["is_complete"])


def test_time_weighted_process_mean_ignores_missing_duration(recipe_factory, write_csv) -> None:
    path = write_csv(
        pd.DataFrame(
            {
                "timestamp": ["2024-01-01T00:00:00Z", "2024-01-01T00:30:00Z"],
                "target": [1.0, 1.0],
                "process": [10.0, None],
            }
        )
    )
    recipe = recipe_factory(
        path,
        nominal_interval_minutes=30,
        process_columns=["process"],
        process_operations={"process": "time_weighted_mean"},
    )
    assert prepare(recipe).prepared.iloc[0]["process"] == 10.0


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        ("mean", 2.0),
        ("sum", 4.0),
        ("min", 1.0),
        ("max", 3.0),
        ("first", 1.0),
        ("last", 3.0),
    ],
)
def test_explicit_process_operations(
    operation: str, expected: float, recipe_factory, write_csv
) -> None:
    path = write_csv(
        pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=3, freq="20min", tz="UTC"),
                "target": [1, 1, 1],
                "process": [1.0, None, 3.0],
            }
        )
    )
    recipe = recipe_factory(
        path,
        nominal_interval_minutes=20,
        process_columns=["process"],
        process_operations={"process": operation},
    )
    assert prepare(recipe).prepared.iloc[0]["process"] == expected


def test_all_missing_process_sum_stays_missing(recipe_factory, write_csv) -> None:
    path = write_csv(
        pd.DataFrame(
            {
                "timestamp": ["2024-01-01T00:00:00Z"],
                "target": [1.0],
                "process": [None],
            }
        )
    )
    recipe = recipe_factory(
        path,
        process_columns=["process"],
        process_operations={"process": "sum"},
    )
    assert pd.isna(prepare(recipe).prepared.iloc[0]["process"])


def test_non_midnight_plant_day_boundary(recipe_factory, write_csv) -> None:
    timestamps = pd.date_range(
        "2024-01-15T11:00:00Z", "2024-01-16T11:00:00Z", freq="h", inclusive="left"
    )
    path = write_csv(pd.DataFrame({"timestamp": timestamps, "target": 10.0}))
    recipe = recipe_factory(
        path,
        frequency="daily",
        plant_day_start="06:00",
        nominal_interval_minutes=60,
    )
    row = prepare(recipe).prepared.iloc[0]
    assert row["expected_duration_hours"] == 24.0
    assert row["target_energy_mwh"] == 240.0


def test_fall_hour_has_two_offset_distinguished_local_labels(recipe_factory, write_csv) -> None:
    path = write_csv(
        pd.DataFrame(
            {
                "timestamp": ["2024-11-03T05:00:00Z"],
                "end": ["2024-11-03T07:00:00Z"],
                "target": [1.0],
            }
        )
    )
    recipe = recipe_factory(
        path,
        interval_end_column="end",
        nominal_interval_minutes=None,
        last_interval_policy="use_explicit_end",
    )
    local = prepare(recipe).prepared["period_start_local"]
    assert [timestamp.hour for timestamp in local] == [1, 1]
    assert [timestamp.utcoffset() for timestamp in local] == [
        timedelta(hours=-4),
        timedelta(hours=-5),
    ]
