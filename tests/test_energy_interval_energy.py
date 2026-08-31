import pandas as pd
import pytest

from plant_energy_modeler.project import prepare


def test_interval_energy_is_not_multiplied_by_duration(recipe_factory, write_csv) -> None:
    path = write_csv(
        pd.DataFrame(
            {
                "timestamp": ["2024-01-01T00:00:00Z"],
                "end": ["2024-01-01T02:00:00Z"],
                "target": [2.0],
            }
        )
    )
    recipe = recipe_factory(
        path,
        quantity_kind="interval_energy",
        source_unit="MWh",
        interval_end_column="end",
        nominal_interval_minutes=None,
        last_interval_policy="use_explicit_end",
    )
    result = prepare(recipe)
    assert result.prepared["target_energy_mwh"].tolist() == pytest.approx([1.0, 1.0])
    assert result.prepared["target_energy_mwh"].sum() == pytest.approx(2.0)


def test_kwh_converts_to_mwh(recipe_factory, write_csv) -> None:
    path = write_csv(
        pd.DataFrame(
            {
                "timestamp": ["2024-01-01T00:00:00Z"],
                "end": ["2024-01-01T01:00:00Z"],
                "target": [1500.0],
            }
        )
    )
    recipe = recipe_factory(
        path,
        quantity_kind="interval_energy",
        source_unit="kWh",
        interval_end_column="end",
        nominal_interval_minutes=None,
        last_interval_policy="use_explicit_end",
    )
    assert prepare(recipe).prepared.iloc[0]["target_energy_mwh"] == pytest.approx(1.5)
