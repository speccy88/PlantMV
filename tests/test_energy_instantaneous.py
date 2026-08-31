import pandas as pd
import pytest

from plant_energy_modeler.project import prepare


def test_irregular_trapezoid_rejects_large_gap(recipe_factory, write_csv) -> None:
    path = write_csv(
        pd.DataFrame(
            {
                "timestamp": [
                    "2024-01-01T00:00:00Z",
                    "2024-01-01T00:30:00Z",
                    "2024-01-01T01:30:00Z",
                ],
                "target": [0.0, 2.0, 4.0],
            }
        )
    )
    recipe = recipe_factory(
        path,
        quantity_kind="instantaneous_power",
        timestamp_role="sample_time",
        nominal_interval_minutes=None,
        last_interval_policy="exclude",
        maximum_gap_minutes=45,
    )
    result = prepare(recipe)
    assert result.prepared.iloc[0]["target_energy_mwh"] == pytest.approx(0.5)
    assert pd.isna(result.prepared.iloc[1]["target_energy_mwh"])
    assert result.quality.excluded_gap_intervals == 1


def test_gap_exactly_at_threshold_is_integrated(recipe_factory, write_csv) -> None:
    path = write_csv(
        pd.DataFrame(
            {
                "timestamp": ["2024-01-01T00:00:00Z", "2024-01-01T01:00:00Z"],
                "target": [2.0, 4.0],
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
    result = prepare(recipe)
    assert result.prepared.iloc[0]["target_energy_mwh"] == pytest.approx(3.0)


def test_linear_ramp_split_uses_partial_trapezoids(recipe_factory, write_csv) -> None:
    path = write_csv(
        pd.DataFrame(
            {
                "timestamp": ["2024-01-01T00:30:00Z", "2024-01-01T01:30:00Z"],
                "target": [0.0, 4.0],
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
    result = prepare(recipe)
    assert result.prepared["target_energy_mwh"].tolist() == pytest.approx([0.5, 1.5])
