"""Explicit construction and integration of target power/energy intervals."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import pandas as pd

from plant_energy_modeler.config import (
    LastIntervalPolicy,
    NegativeEnergyPolicy,
    PreparationRecipe,
    QuantityKind,
    SourceUnit,
    TimestampRole,
)
from plant_energy_modeler.errors import EnergyIntegrationError


@dataclass(frozen=True)
class EnergyIntervalStats:
    constructed_intervals: int
    invalid_boundary_intervals: int
    excluded_edge_intervals: int
    excluded_gap_intervals: int
    overlapping_valid_intervals: int
    negative_target_count: int


@dataclass(frozen=True)
class TargetIntervals:
    frame: pd.DataFrame
    stats: EnergyIntervalStats


def power_to_mw(value: float, unit: SourceUnit) -> float:
    """Convert a supported power value to MW."""

    if unit == SourceUnit.MW:
        return value
    if unit == SourceUnit.KW:
        return value / 1000
    raise EnergyIntegrationError(f"Power integration does not support unit {unit.value!r}")


def energy_to_mwh(value: float, unit: SourceUnit) -> float:
    """Convert a supported energy value to MWh."""

    if unit == SourceUnit.MWH:
        return value
    if unit == SourceUnit.KWH:
        return value / 1000
    raise EnergyIntegrationError(f"Energy aggregation does not support unit {unit.value!r}")


def _process_values(row: pd.Series, recipe: PreparationRecipe) -> dict[str, float]:
    return {
        column: float(row[f"__process_numeric__{column}"]) for column in recipe.data.process_columns
    }


def _interval_row(
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    source_row_id: int,
    process_values: dict[str, float],
    integration_kind: str,
    target_valid: bool,
    interval_energy_mwh: float,
    power_start_mw: float,
    power_end_mw: float,
) -> dict[str, Any]:
    return {
        "interval_start_utc": start,
        "interval_end_utc": end,
        "source_row_id": source_row_id,
        "process_values": process_values,
        "integration_kind": integration_kind,
        "target_valid": target_valid,
        "interval_energy_mwh": interval_energy_mwh,
        "power_start_mw": power_start_mw,
        "power_end_mw": power_end_mw,
    }


def _validate_negative_targets(frame: pd.DataFrame, recipe: PreparationRecipe) -> int:
    negative_count = int((frame["__target_numeric"] < 0).sum())
    if negative_count and recipe.quality.negative_energy_policy == NegativeEnergyPolicy.ERROR:
        raise EnergyIntegrationError(
            f"Found {negative_count} negative target value(s); "
            "quality.negative_energy_policy='error'."
        )
    return negative_count


def _edge_boundary(
    timestamp: pd.Timestamp,
    recipe: PreparationRecipe,
    *,
    direction: int,
) -> pd.Timestamp | None:
    policy = recipe.target.last_interval_policy
    if policy == LastIntervalPolicy.EXCLUDE:
        return None
    if policy == LastIntervalPolicy.USE_NOMINAL_IF_CONFIGURED:
        minutes = recipe.target.nominal_interval_minutes
        if minutes is None:  # guarded by configuration validation
            raise EnergyIntegrationError("Nominal interval duration was not configured")
        duration = timedelta(minutes=float(minutes))
        return timestamp + duration if direction > 0 else timestamp - duration
    return None


def _interval_boundaries(
    frame: pd.DataFrame,
    recipe: PreparationRecipe,
    index: int,
) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    timestamp = frame.iloc[index]["__timestamp_utc"]
    role = recipe.target.timestamp_role
    if role == TimestampRole.INTERVAL_START:
        start = timestamp
        if recipe.target.interval_end_column is not None:
            end = frame.iloc[index]["__interval_end_utc"]
        elif index + 1 < len(frame):
            end = frame.iloc[index + 1]["__timestamp_utc"]
        else:
            end = _edge_boundary(timestamp, recipe, direction=1)
        return start, end
    if role == TimestampRole.INTERVAL_END:
        end = timestamp
        if index > 0:
            start = frame.iloc[index - 1]["__timestamp_utc"]
        else:
            start = _edge_boundary(timestamp, recipe, direction=-1)
        return start, end
    raise EnergyIntegrationError(f"Unsupported interval timestamp role: {role.value}")


def _count_overlaps(intervals: pd.DataFrame) -> int:
    valid = intervals.loc[intervals["target_valid"]].sort_values("interval_start_utc")
    overlap_count = 0
    furthest_end: pd.Timestamp | None = None
    for row in valid.itertuples(index=False):
        if furthest_end is not None and row.interval_start_utc < furthest_end:
            overlap_count += 1
        if furthest_end is None or row.interval_end_utc > furthest_end:
            furthest_end = row.interval_end_utc
    return overlap_count


def build_target_intervals(frame: pd.DataFrame, recipe: PreparationRecipe) -> TargetIntervals:
    """Interpret target rows under exactly one declared source semantic."""

    if frame.empty:
        raise EnergyIntegrationError("No rows remain after timestamp normalization")
    negative_count = _validate_negative_targets(frame, recipe)
    rows: list[dict[str, Any]] = []
    invalid_boundaries = 0
    excluded_edges = 0
    excluded_gaps = 0
    target = recipe.target

    if target.quantity_kind == QuantityKind.INSTANTANEOUS_POWER:
        maximum_gap = recipe.quality.maximum_gap_minutes
        if maximum_gap is None:  # guarded by configuration validation
            raise EnergyIntegrationError("Instantaneous integration requires maximum_gap_minutes")
        for index in range(len(frame) - 1):
            current = frame.iloc[index]
            following = frame.iloc[index + 1]
            start = current["__timestamp_utc"]
            end = following["__timestamp_utc"]
            duration_hours = (end - start).total_seconds() / 3600
            if duration_hours <= 0:
                raise EnergyIntegrationError(
                    f"Instantaneous sample pair at source row {current['__source_row_id']} "
                    "does not have a positive UTC duration"
                )
            start_value = current["__target_numeric"]
            end_value = following["__target_numeric"]
            values_valid = pd.notna(start_value) and pd.notna(end_value)
            within_gap = duration_hours * 60 <= maximum_gap
            if not within_gap:
                excluded_gaps += 1
            valid = bool(values_valid and within_gap)
            power_start = (
                power_to_mw(float(start_value), target.source_unit)
                if pd.notna(start_value)
                else float("nan")
            )
            power_end = (
                power_to_mw(float(end_value), target.source_unit)
                if pd.notna(end_value)
                else float("nan")
            )
            energy = (power_start + power_end) / 2 * duration_hours if valid else float("nan")
            rows.append(
                _interval_row(
                    start=start,
                    end=end,
                    source_row_id=int(current["__source_row_id"]),
                    process_values=_process_values(current, recipe),
                    integration_kind="trapezoidal_linear_interpolation",
                    target_valid=valid,
                    interval_energy_mwh=energy,
                    power_start_mw=power_start,
                    power_end_mw=power_end,
                )
            )
        excluded_edges = 2 if len(frame) else 0
    else:
        for index in range(len(frame)):
            row = frame.iloc[index]
            start, end = _interval_boundaries(frame, recipe, index)
            if start is None or end is None:
                excluded_edges += 1
                continue
            if pd.isna(start) or pd.isna(end):
                invalid_boundaries += 1
                continue
            duration_hours = (end - start).total_seconds() / 3600
            if duration_hours <= 0:
                raise EnergyIntegrationError(
                    f"Interval at source row {row['__source_row_id']} has non-positive duration: "
                    f"{start} to {end}"
                )
            raw_value = row["__target_numeric"]
            valid = bool(pd.notna(raw_value))
            if target.quantity_kind == QuantityKind.INTERVAL_AVERAGE_POWER:
                power = power_to_mw(float(raw_value), target.source_unit) if valid else float("nan")
                energy = power * duration_hours if valid else float("nan")
                integration_kind = "rectangular_interval_average"
                power_start = power
                power_end = power
            else:
                energy = (
                    energy_to_mwh(float(raw_value), target.source_unit) if valid else float("nan")
                )
                integration_kind = "interval_energy_uniform_allocation"
                power_start = float("nan")
                power_end = float("nan")
            rows.append(
                _interval_row(
                    start=start,
                    end=end,
                    source_row_id=int(row["__source_row_id"]),
                    process_values=_process_values(row, recipe),
                    integration_kind=integration_kind,
                    target_valid=valid,
                    interval_energy_mwh=energy,
                    power_start_mw=power_start,
                    power_end_mw=power_end,
                )
            )

    intervals = pd.DataFrame(rows)
    if intervals.empty:
        raise EnergyIntegrationError(
            "No target intervals could be constructed. Configure an explicit or nominal edge "
            "boundary, or provide at least two timestamped rows."
        )
    overlap_count = _count_overlaps(intervals)
    return TargetIntervals(
        frame=intervals,
        stats=EnergyIntervalStats(
            constructed_intervals=len(intervals),
            invalid_boundary_intervals=invalid_boundaries,
            excluded_edge_intervals=excluded_edges,
            excluded_gap_intervals=excluded_gaps,
            overlapping_valid_intervals=overlap_count,
            negative_target_count=negative_count,
        ),
    )
