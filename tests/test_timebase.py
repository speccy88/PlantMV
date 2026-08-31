from datetime import timedelta

import pandas as pd
import pytest

from plant_energy_modeler.errors import TimeNormalizationError
from plant_energy_modeler.ingestion import load_source
from plant_energy_modeler.timebase import normalize_source


def test_fall_fold_aware_instants_remain_distinct(recipe_factory, write_csv) -> None:
    path = write_csv(
        pd.DataFrame(
            {
                "timestamp": ["2024-11-03T01:30:00-04:00", "2024-11-03T01:30:00-05:00"],
                "target": [1, 1],
            }
        )
    )
    recipe = recipe_factory(path, source_timezone=None)
    loaded = load_source(recipe.data, recipe.target)
    normalized = normalize_source(loaded.frame, recipe)
    assert normalized.frame["__timestamp_utc"].nunique() == 2
    assert normalized.frame["__timestamp_utc"].diff().iloc[1] == timedelta(hours=1)


def test_naive_timestamps_require_source_zone(recipe_factory, write_csv) -> None:
    path = write_csv(pd.DataFrame({"timestamp": ["2024-01-01 00:00"], "target": [1]}))
    recipe = recipe_factory(path, source_timezone=None)
    loaded = load_source(recipe.data, recipe.target)
    with pytest.raises(TimeNormalizationError, match="source_timezone"):
        normalize_source(loaded.frame, recipe)


@pytest.mark.parametrize(
    ("policy", "expected_hour"),
    [("shift_forward", 3), ("shift_backward", 1)],
)
def test_nonexistent_local_time_policy(
    policy: str, expected_hour: int, recipe_factory, write_csv
) -> None:
    path = write_csv(pd.DataFrame({"timestamp": ["2024-03-10 02:30"], "target": [1]}))
    recipe = recipe_factory(
        path,
        source_timezone="America/Toronto",
        nonexistent_time_policy=policy,
    )
    normalized = normalize_source(load_source(recipe.data, recipe.target).frame, recipe)
    local = normalized.frame.loc[0, "__timestamp_utc"].tz_convert("America/Toronto")
    assert local.hour == expected_hour


def test_ambiguous_first_and_second_are_one_hour_apart(recipe_factory, write_csv) -> None:
    path = write_csv(pd.DataFrame({"timestamp": ["2024-11-03 01:30"], "target": [1]}))
    first = recipe_factory(path, source_timezone="America/Toronto", ambiguous_time_policy="first")
    second = recipe_factory(path, source_timezone="America/Toronto", ambiguous_time_policy="second")
    first_ts = normalize_source(load_source(first.data, first.target).frame, first).frame.loc[
        0, "__timestamp_utc"
    ]
    second_ts = normalize_source(load_source(second.data, second.target).frame, second).frame.loc[
        0, "__timestamp_utc"
    ]
    assert second_ts - first_ts == timedelta(hours=1)


def test_duplicate_policy_and_nonmonotonic_reporting(recipe_factory, write_csv) -> None:
    path = write_csv(
        pd.DataFrame(
            {
                "timestamp": [
                    "2024-01-01T01:00:00Z",
                    "2024-01-01T00:00:00Z",
                    "2024-01-01T00:00:00Z",
                ],
                "target": [3, 1, 2],
            }
        )
    )
    recipe = recipe_factory(path, duplicate_policy="keep_last")
    normalized = normalize_source(load_source(recipe.data, recipe.target).frame, recipe)
    assert normalized.stats.duplicate_timestamp_count == 2
    assert normalized.stats.non_monotonic_row_count == 1
    assert normalized.frame["__target_numeric"].tolist() == [2.0, 3.0]
