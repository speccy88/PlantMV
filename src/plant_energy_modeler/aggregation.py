"""Split target intervals across local periods and build the prepared table."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from plant_energy_modeler.config import PreparationRecipe, ProcessOperation
from plant_energy_modeler.energy import TargetIntervals
from plant_energy_modeler.timebase import build_periods


@dataclass(frozen=True)
class AggregationStats:
    output_periods_before_drop: int
    output_periods: int
    incomplete_periods_before_drop: int
    dropped_incomplete_periods: int
    total_target_energy_mwh: float
    total_valid_duration_hours: float
    total_expected_duration_hours: float


@dataclass(frozen=True)
class AggregatedDataset:
    frame: pd.DataFrame
    stats: AggregationStats


def _segment_energy(row: Any, overlap_start: pd.Timestamp, overlap_end: pd.Timestamp) -> float:
    if not row.target_valid:
        return float("nan")
    overlap_hours = float((overlap_end - overlap_start).total_seconds() / 3600)
    interval_hours = float((row.interval_end_utc - row.interval_start_utc).total_seconds() / 3600)
    if row.integration_kind == "rectangular_interval_average":
        return float(row.power_start_mw) * overlap_hours
    if row.integration_kind == "interval_energy_uniform_allocation":
        return float(row.interval_energy_mwh) * overlap_hours / interval_hours
    if row.integration_kind == "trapezoidal_linear_interpolation":
        start_fraction = (
            (overlap_start - row.interval_start_utc).total_seconds() / 3600 / interval_hours
        )
        end_fraction = (
            (overlap_end - row.interval_start_utc).total_seconds() / 3600 / interval_hours
        )
        start_power = row.power_start_mw + (row.power_end_mw - row.power_start_mw) * start_fraction
        end_power = row.power_start_mw + (row.power_end_mw - row.power_start_mw) * end_fraction
        return float((start_power + end_power) / 2 * overlap_hours)
    raise ValueError(f"Unknown integration kind: {row.integration_kind}")


def split_intervals(
    intervals: pd.DataFrame,
    periods: pd.DataFrame,
) -> pd.DataFrame:
    """Create half-open interval/period overlaps while conserving target energy."""

    segments: list[dict[str, Any]] = []
    period_ends = periods["period_end_utc"].tolist()
    period_starts = periods["period_start_utc"].tolist()
    for interval in intervals.itertuples(index=False):
        first_period = 0
        while (
            first_period < len(period_ends)
            and period_ends[first_period] <= interval.interval_start_utc
        ):
            first_period += 1
        for period_index in range(first_period, len(periods)):
            period_start = period_starts[period_index]
            period_end = period_ends[period_index]
            if period_start >= interval.interval_end_utc:
                break
            overlap_start = max(interval.interval_start_utc, period_start)
            overlap_end = min(interval.interval_end_utc, period_end)
            if overlap_end <= overlap_start:
                continue
            segments.append(
                {
                    "period_index": period_index,
                    "overlap_start_utc": overlap_start,
                    "overlap_end_utc": overlap_end,
                    "overlap_duration_hours": (overlap_end - overlap_start).total_seconds() / 3600,
                    "source_row_id": interval.source_row_id,
                    "process_values": interval.process_values,
                    "target_valid": bool(interval.target_valid),
                    "target_energy_mwh": _segment_energy(interval, overlap_start, overlap_end),
                }
            )
    return pd.DataFrame(segments)


def _union_duration_hours(group: pd.DataFrame) -> float:
    valid = group.loc[group["target_valid"]].sort_values("overlap_start_utc")
    if valid.empty:
        return 0.0
    total_seconds = 0.0
    current_start: pd.Timestamp | None = None
    current_end: pd.Timestamp | None = None
    for segment in valid.itertuples(index=False):
        if current_start is None:
            current_start = segment.overlap_start_utc
            current_end = segment.overlap_end_utc
            continue
        if current_end is not None and segment.overlap_start_utc <= current_end:
            current_end = max(current_end, segment.overlap_end_utc)
        else:
            if current_end is None:
                raise AssertionError("current_end cannot be None after initialization")
            total_seconds += (current_end - current_start).total_seconds()
            current_start = segment.overlap_start_utc
            current_end = segment.overlap_end_utc
    if current_start is not None and current_end is not None:
        total_seconds += (current_end - current_start).total_seconds()
    return total_seconds / 3600


def _aggregate_process(
    group: pd.DataFrame,
    column: str,
    operation: ProcessOperation,
) -> float:
    ordered = group.sort_values(["overlap_start_utc", "source_row_id"], kind="stable")
    values = pd.Series(
        [item.get(column, float("nan")) for item in ordered["process_values"]],
        dtype="float64",
    )
    if operation == ProcessOperation.TIME_WEIGHTED_MEAN:
        weights = ordered["overlap_duration_hours"].reset_index(drop=True)
        valid = values.notna() & weights.notna() & (weights > 0)
        if not valid.any():
            return float("nan")
        return float(np.average(values[valid], weights=weights[valid]))
    valid_values = values.dropna()
    if valid_values.empty:
        return float("nan")
    if operation == ProcessOperation.MEAN:
        return float(valid_values.mean())
    if operation == ProcessOperation.SUM:
        return float(valid_values.sum(min_count=1))
    if operation == ProcessOperation.MINIMUM:
        return float(valid_values.min())
    if operation == ProcessOperation.MAXIMUM:
        return float(valid_values.max())
    if operation == ProcessOperation.FIRST:
        return float(valid_values.iloc[0])
    if operation == ProcessOperation.LAST:
        return float(valid_values.iloc[-1])
    raise ValueError(f"Unsupported process aggregation: {operation}")


def aggregate_intervals(
    target_intervals: TargetIntervals,
    recipe: PreparationRecipe,
) -> AggregatedDataset:
    """Build hourly/daily MWh and explicit process summaries."""

    intervals = target_intervals.frame
    periods = build_periods(
        intervals["interval_start_utc"].min(),
        intervals["interval_end_utc"].max(),
        recipe.aggregation.frequency,
        recipe.time,
    )
    segments = split_intervals(intervals, periods)
    grouped = (
        {int(index): group for index, group in segments.groupby("period_index", sort=True)}
        if not segments.empty
        else {}
    )
    output_rows: list[dict[str, Any]] = []
    for period_index, period in periods.iterrows():
        group = grouped.get(int(period_index), pd.DataFrame())
        if group.empty:
            energy = float("nan")
            valid_duration = 0.0
            source_row_count = 0
        else:
            energy = float(group["target_energy_mwh"].sum(min_count=1))
            valid_duration = _union_duration_hours(group)
            source_row_count = int(group["source_row_id"].nunique())
        expected_duration = float(period["expected_duration_hours"])
        coverage = min(max(valid_duration / expected_duration, 0.0), 1.0)
        output: dict[str, Any] = {
            "period_start_utc": period["period_start_utc"],
            "period_end_utc": period["period_end_utc"],
            "period_start_local": period["period_start_local"],
            "period_end_local": period["period_end_local"],
            "target_energy_mwh": energy,
            "valid_duration_hours": valid_duration,
            "expected_duration_hours": expected_duration,
            "coverage_fraction": coverage,
            "source_row_count": source_row_count,
            "is_complete": coverage >= recipe.aggregation.completeness_threshold,
        }
        for process in recipe.aggregation.process_aggregations:
            output[process.column] = (
                float("nan")
                if group.empty
                else _aggregate_process(group, process.column, process.operation)
            )
        output_rows.append(output)

    prepared = pd.DataFrame(output_rows)
    before_drop = len(prepared)
    incomplete_before = int((~prepared["is_complete"]).sum())
    if recipe.quality.drop_incomplete_periods:
        prepared = prepared.loc[prepared["is_complete"]].reset_index(drop=True)
    dropped = before_drop - len(prepared)
    return AggregatedDataset(
        frame=prepared,
        stats=AggregationStats(
            output_periods_before_drop=before_drop,
            output_periods=len(prepared),
            incomplete_periods_before_drop=incomplete_before,
            dropped_incomplete_periods=dropped,
            total_target_energy_mwh=float(prepared["target_energy_mwh"].sum(min_count=1)),
            total_valid_duration_hours=float(prepared["valid_duration_hours"].sum()),
            total_expected_duration_hours=float(prepared["expected_duration_hours"].sum()),
        ),
    )
