from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from plant_energy_modeler.aggregation import aggregate_intervals
from plant_energy_modeler.energy import EnergyIntervalStats, TargetIntervals
from plant_energy_modeler.project import prepare


def _constant_power_frame(start_utc: str, end_utc: str, power_mw: float) -> pd.DataFrame:
    timestamps = pd.date_range(start_utc, end_utc, freq="h", inclusive="left")
    return pd.DataFrame({"timestamp": timestamps, "target": power_mw})


@pytest.mark.parametrize(
    ("start", "end", "expected_hours", "expected_mwh"),
    [
        ("2024-01-15T05:00:00Z", "2024-01-16T05:00:00Z", 24.0, 240.0),
        ("2024-03-10T05:00:00Z", "2024-03-11T04:00:00Z", 23.0, 230.0),
        ("2024-11-03T04:00:00Z", "2024-11-04T05:00:00Z", 25.0, 250.0),
    ],
)
def test_daily_constant_power_handles_dst(
    start: str,
    end: str,
    expected_hours: float,
    expected_mwh: float,
    recipe_factory,
    write_csv,
) -> None:
    path = write_csv(_constant_power_frame(start, end, 10.0))
    recipe = recipe_factory(path, frequency="daily", nominal_interval_minutes=60)
    result = prepare(recipe)
    assert len(result.prepared) == 1
    row = result.prepared.iloc[0]
    assert row["expected_duration_hours"] == expected_hours
    assert row["valid_duration_hours"] == expected_hours
    assert row["coverage_fraction"] == 1.0
    assert row["target_energy_mwh"] == expected_mwh


def test_quarter_hour_average_golden_result(recipe_factory, write_csv) -> None:
    path = write_csv(
        pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=4, freq="15min", tz="UTC"),
                "target": [4, 4, 4, 4],
            }
        )
    )
    recipe = recipe_factory(path, nominal_interval_minutes=15)
    result = prepare(recipe)
    assert result.prepared["target_energy_mwh"].tolist() == [4.0]


def test_rectangular_interval_split_is_exact(recipe_factory, write_csv) -> None:
    path = write_csv(
        pd.DataFrame(
            {
                "timestamp": ["2024-01-01T00:50:00Z"],
                "end": ["2024-01-01T01:20:00Z"],
                "target": [12.0],
            }
        )
    )
    recipe = recipe_factory(
        path,
        interval_end_column="end",
        nominal_interval_minutes=None,
        last_interval_policy="use_explicit_end",
    )
    result = prepare(recipe)
    assert result.prepared["target_energy_mwh"].tolist() == pytest.approx([2.0, 4.0])
    assert result.prepared["target_energy_mwh"].sum() == pytest.approx(6.0)


def _target_intervals(rows: list[dict[str, object]]) -> TargetIntervals:
    return TargetIntervals(
        frame=pd.DataFrame(rows),
        stats=EnergyIntervalStats(
            constructed_intervals=len(rows),
            invalid_boundary_intervals=0,
            excluded_edge_intervals=0,
            excluded_gap_intervals=0,
            overlapping_valid_intervals=0,
            negative_target_count=0,
        ),
    )


def test_coverage_uses_union_not_sum(recipe_factory, tmp_path: Path) -> None:
    recipe = recipe_factory(tmp_path / "unused.csv", nominal_interval_minutes=10)
    rows = []
    for source_id, (start, end) in enumerate([("00:00", "00:40"), ("00:20", "00:50")]):
        start_ts = pd.Timestamp(f"2024-01-01 {start}", tz="UTC")
        end_ts = pd.Timestamp(f"2024-01-01 {end}", tz="UTC")
        duration = (end_ts - start_ts).total_seconds() / 3600
        rows.append(
            {
                "interval_start_utc": start_ts,
                "interval_end_utc": end_ts,
                "source_row_id": source_id,
                "process_values": {},
                "integration_kind": "rectangular_interval_average",
                "target_valid": True,
                "interval_energy_mwh": duration,
                "power_start_mw": 1.0,
                "power_end_mw": 1.0,
            }
        )
    aggregated = aggregate_intervals(_target_intervals(rows), recipe)
    row = aggregated.frame.iloc[0]
    assert row["valid_duration_hours"] == pytest.approx(50 / 60)
    assert row["coverage_fraction"] == pytest.approx(5 / 6)
    assert 0 <= row["coverage_fraction"] <= 1


@given(
    power=st.floats(min_value=0, max_value=1000, allow_nan=False, allow_infinity=False),
    minutes=st.integers(min_value=1, max_value=180),
)
@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_constant_power_split_conserves_energy(
    power: float, minutes: int, recipe_factory, tmp_path: Path
) -> None:
    recipe = recipe_factory(tmp_path / "unused.csv", nominal_interval_minutes=15)
    start = pd.Timestamp("2024-01-01T00:37:00Z")
    end = start + timedelta(minutes=minutes)
    expected = power * minutes / 60
    intervals = _target_intervals(
        [
            {
                "interval_start_utc": start,
                "interval_end_utc": end,
                "source_row_id": 0,
                "process_values": {},
                "integration_kind": "rectangular_interval_average",
                "target_valid": True,
                "interval_energy_mwh": expected,
                "power_start_mw": power,
                "power_end_mw": power,
            }
        ]
    )
    aggregated = aggregate_intervals(intervals, recipe)
    assert aggregated.frame["target_energy_mwh"].sum() == pytest.approx(expected)
