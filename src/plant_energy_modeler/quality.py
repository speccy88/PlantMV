"""Visible quality evidence for a Feature 001 preparation run."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from plant_energy_modeler.aggregation import AggregationStats
from plant_energy_modeler.config import PreparationRecipe
from plant_energy_modeler.energy import EnergyIntervalStats
from plant_energy_modeler.ingestion import IngestionStats
from plant_energy_modeler.timebase import TimeNormalizationStats


class CoverageDistribution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    minimum: float | None
    median: float | None
    mean: float | None
    maximum: float | None


class QualitySummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str
    source_rows: int
    parsed_rows: int
    invalid_timestamp_rows: int
    invalid_interval_end_rows: int
    invalid_target_rows: int
    invalid_process_values: dict[str, int]
    duplicate_timestamp_count: int
    non_monotonic_row_count: int
    gap_count: int
    largest_gap_minutes: float | None
    excluded_gap_intervals: int
    invalid_boundary_intervals: int
    overlapping_valid_intervals: int
    negative_target_count: int
    output_periods_before_drop: int
    output_periods: int
    incomplete_periods_before_drop: int
    dropped_incomplete_periods: int
    coverage: CoverageDistribution
    applied_policies: dict[str, str | float | bool | None]
    warnings: list[str]


def build_quality_summary(
    recipe: PreparationRecipe,
    ingestion: IngestionStats,
    time: TimeNormalizationStats,
    energy: EnergyIntervalStats,
    aggregation: AggregationStats,
    coverage_values: list[float],
) -> QualitySummary:
    """Combine all preparation-stage counters and actionable warnings."""

    warnings: list[str] = []
    if time.invalid_timestamp_rows:
        warnings.append(
            f"{time.invalid_timestamp_rows} row(s) had invalid/localized-NaT timestamps"
        )
    if time.invalid_interval_end_rows:
        warnings.append(
            f"{time.invalid_interval_end_rows} row(s) had invalid interval-end timestamps"
        )
    if ingestion.invalid_target_rows:
        warnings.append(f"{ingestion.invalid_target_rows} target value(s) could not be parsed")
    invalid_process_total = sum(ingestion.invalid_process_values.values())
    if invalid_process_total:
        warnings.append(f"{invalid_process_total} process value(s) could not be parsed")
    if time.duplicate_timestamp_count:
        warnings.append(
            f"{time.duplicate_timestamp_count} duplicate-timestamp row(s) were handled using "
            f"{recipe.quality.duplicate_policy.value}"
        )
    if time.non_monotonic_row_count:
        warnings.append(
            f"{time.non_monotonic_row_count} timestamp reversal(s) were found "
            "before stable UTC sorting"
        )
    if time.gap_count:
        warnings.append(f"{time.gap_count} configured-gap threshold exceedance(s) were found")
    if energy.excluded_gap_intervals:
        warnings.append(
            f"{energy.excluded_gap_intervals} instantaneous interval(s) exceeded maximum gap and "
            "contributed no target energy or valid coverage"
        )
    if energy.invalid_boundary_intervals:
        warnings.append(
            f"{energy.invalid_boundary_intervals} interval(s) had an invalid explicit boundary"
        )
    if energy.overlapping_valid_intervals:
        warnings.append(
            f"{energy.overlapping_valid_intervals} valid target interval overlap(s) were found; "
            "coverage uses the interval union, while energy remains the sum of "
            "declared source intervals"
        )
    if energy.negative_target_count:
        warnings.append(
            f"{energy.negative_target_count} negative target value(s) were retained and flagged"
        )
    if aggregation.incomplete_periods_before_drop:
        warnings.append(
            f"{aggregation.incomplete_periods_before_drop} period(s) were below the configured "
            "completeness threshold"
        )
    if aggregation.dropped_incomplete_periods:
        warnings.append(
            f"{aggregation.dropped_incomplete_periods} incomplete period(s) were explicitly dropped"
        )

    if coverage_values:
        ordered = sorted(coverage_values)
        midpoint = len(ordered) // 2
        median = (
            ordered[midpoint]
            if len(ordered) % 2
            else (ordered[midpoint - 1] + ordered[midpoint]) / 2
        )
        coverage = CoverageDistribution(
            minimum=min(ordered),
            median=median,
            mean=sum(ordered) / len(ordered),
            maximum=max(ordered),
        )
    else:
        coverage = CoverageDistribution(minimum=None, median=None, mean=None, maximum=None)

    return QualitySummary(
        schema_version=recipe.schema_version,
        source_rows=ingestion.source_rows,
        parsed_rows=time.parsed_rows,
        invalid_timestamp_rows=time.invalid_timestamp_rows,
        invalid_interval_end_rows=time.invalid_interval_end_rows,
        invalid_target_rows=ingestion.invalid_target_rows,
        invalid_process_values=ingestion.invalid_process_values,
        duplicate_timestamp_count=time.duplicate_timestamp_count,
        non_monotonic_row_count=time.non_monotonic_row_count,
        gap_count=time.gap_count,
        largest_gap_minutes=time.largest_gap_minutes,
        excluded_gap_intervals=energy.excluded_gap_intervals,
        invalid_boundary_intervals=energy.invalid_boundary_intervals,
        overlapping_valid_intervals=energy.overlapping_valid_intervals,
        negative_target_count=energy.negative_target_count,
        output_periods_before_drop=aggregation.output_periods_before_drop,
        output_periods=aggregation.output_periods,
        incomplete_periods_before_drop=aggregation.incomplete_periods_before_drop,
        dropped_incomplete_periods=aggregation.dropped_incomplete_periods,
        coverage=coverage,
        applied_policies={
            "duplicate_policy": recipe.quality.duplicate_policy.value,
            "duplicate_aggregation": (
                recipe.quality.duplicate_aggregation.value
                if recipe.quality.duplicate_aggregation is not None
                else None
            ),
            "negative_energy_policy": recipe.quality.negative_energy_policy.value,
            "maximum_gap_minutes": recipe.quality.maximum_gap_minutes,
            "drop_incomplete_periods": recipe.quality.drop_incomplete_periods,
            "completeness_threshold": recipe.aggregation.completeness_threshold,
            "ambiguous_time_policy": recipe.time.ambiguous_time_policy.value,
            "nonexistent_time_policy": recipe.time.nonexistent_time_policy.value,
        },
        warnings=warnings,
    )
