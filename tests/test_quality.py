import pandas as pd

from plant_energy_modeler.project import prepare


def test_quality_reports_invalid_gap_negative_and_incomplete(recipe_factory, write_csv) -> None:
    path = write_csv(
        pd.DataFrame(
            {
                "timestamp": [
                    "2024-01-01T00:00:00Z",
                    "2024-01-01T00:30:00Z",
                    "2024-01-01T02:00:00Z",
                ],
                "target": [-1.0, "bad", 2.0],
            }
        )
    )
    recipe = recipe_factory(
        path,
        quantity_kind="instantaneous_power",
        timestamp_role="sample_time",
        nominal_interval_minutes=None,
        last_interval_policy="exclude",
        maximum_gap_minutes=60,
    )
    quality = prepare(recipe).quality
    assert quality.invalid_target_rows == 1
    assert quality.negative_target_count == 1
    assert quality.gap_count == 1
    assert quality.excluded_gap_intervals == 1
    assert quality.incomplete_periods_before_drop >= 1
    assert quality.warnings


def test_duplicate_aggregate_is_explicit(recipe_factory, write_csv) -> None:
    path = write_csv(
        pd.DataFrame(
            {
                "timestamp": ["2024-01-01T00:00:00Z", "2024-01-01T00:00:00Z"],
                "target": [2.0, 4.0],
            }
        )
    )
    recipe = recipe_factory(
        path,
        duplicate_policy="aggregate",
        duplicate_aggregation="mean",
    )
    result = prepare(recipe)
    assert result.prepared.iloc[0]["target_energy_mwh"] == 3.0
    assert result.quality.duplicate_timestamp_count == 2
