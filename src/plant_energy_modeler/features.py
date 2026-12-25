"""Safe structured features and separate outlier-flag previews for Feature 002."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from pydantic import Field

from plant_energy_modeler.config import Frequency, StrictModel
from plant_energy_modeler.errors import FeatureEngineeringError
from plant_energy_modeler.recipes import (
    DivisionZeroPolicy,
    FeatureDefinition,
    FeatureOperation,
    FeatureSetRecipe,
    FilterSetRecipe,
    OutlierFlagDefinition,
    OutlierMethod,
    OutlierTail,
    ReferencePopulationKind,
)

PERIOD_START_UTC = "period_start_utc"
PERIOD_END_UTC = "period_end_utc"
PERIOD_START_LOCAL = "period_start_local"


class EngineeringWarning(StrictModel):
    code: str
    definition_name: str
    message: str
    count: int = Field(ge=0)
    affected_timestamps: list[str] = Field(default_factory=list)


class FeatureAudit(StrictModel):
    name: str
    order: int
    operation: FeatureOperation
    inputs: list[str]
    raw_source_columns: list[str]
    unit_label: str
    rationale: str
    direction_statement: str | None = None
    settings: dict[str, Any]
    output_nonmissing_count: int
    output_missing_count: int


class OutlierFlagAudit(StrictModel):
    name: str
    order: int
    active: bool
    column: str
    method: OutlierMethod
    multiplier: float
    tail: OutlierTail
    rationale: str
    reference_population: dict[str, Any]
    reference_row_count: int
    reference_nonmissing_count: int
    thresholds: dict[str, float]
    comparison: str
    flagged_row_count: int
    flagged_timestamps: list[str]


@dataclass(frozen=True)
class FeatureExecutionResult:
    frame: pd.DataFrame
    audits: list[FeatureAudit]
    warnings: list[EngineeringWarning]


@dataclass(frozen=True)
class OutlierFlagResult:
    frame: pd.DataFrame
    audits: list[OutlierFlagAudit]
    warnings: list[EngineeringWarning]


def _timestamps(frame: pd.DataFrame, mask: pd.Series) -> list[str]:
    return [value.isoformat() for value in frame.loc[mask, PERIOD_START_UTC].tolist()]


def validate_prepared_frame(frame: pd.DataFrame, frequency: Frequency) -> pd.DataFrame:
    """Validate and normalize the canonical identity columns without reordering rows."""

    missing = [
        column
        for column in (PERIOD_START_UTC, PERIOD_END_UTC, PERIOD_START_LOCAL)
        if column not in frame.columns
    ]
    if missing:
        raise FeatureEngineeringError(
            f"Prepared data is missing canonical period columns: {missing}"
        )
    if frame.empty:
        raise FeatureEngineeringError("Prepared data contains no periods")

    result = frame.copy(deep=True)
    try:
        starts = pd.to_datetime(result[PERIOD_START_UTC], utc=True, errors="raise")
        ends = pd.to_datetime(result[PERIOD_END_UTC], utc=True, errors="raise")
    except (TypeError, ValueError) as exc:
        raise FeatureEngineeringError(f"Prepared UTC period timestamps are invalid: {exc}") from exc
    local = result[PERIOD_START_LOCAL]
    if not isinstance(local.dtype, pd.DatetimeTZDtype):
        raise FeatureEngineeringError("period_start_local must be timezone-aware")
    if starts.isna().any() or ends.isna().any() or local.isna().any():
        raise FeatureEngineeringError("Canonical prepared period timestamps cannot be missing")
    if starts.duplicated().any():
        raise FeatureEngineeringError("period_start_utc must uniquely identify prepared rows")
    if not starts.is_monotonic_increasing:
        raise FeatureEngineeringError("Prepared rows must already be ordered by period_start_utc")
    if (ends <= starts).any():
        raise FeatureEngineeringError("Every prepared period must end after it starts")

    durations = (ends - starts).dt.total_seconds() / 3600.0
    if frequency == Frequency.HOURLY:
        if not np.allclose(durations.to_numpy(dtype=float), 1.0, rtol=0, atol=1e-9):
            raise FeatureEngineeringError(
                "prepared_frequency='hourly' requires one-hour canonical period boundaries"
            )
    else:
        local_start_naive = local.dt.tz_localize(None)
        local_end_naive = ends.dt.tz_convert(local.dt.tz).dt.tz_localize(None)
        local_days = (local_end_naive - local_start_naive).dt.total_seconds() / 86400.0
        if not np.allclose(local_days.to_numpy(dtype=float), 1.0, rtol=0, atol=1e-9):
            raise FeatureEngineeringError(
                "prepared_frequency='daily' requires one plant-local-day period boundaries"
            )

    result[PERIOD_START_UTC] = starts
    result[PERIOD_END_UTC] = ends
    return result


def _numeric_series(frame: pd.DataFrame, column: str, definition_name: str) -> pd.Series:
    if column not in frame.columns:
        raise FeatureEngineeringError(
            f"Definition {definition_name!r} references missing column {column!r}"
        )
    series = frame[column]
    if not pd.api.types.is_numeric_dtype(series.dtype) or pd.api.types.is_bool_dtype(series.dtype):
        raise FeatureEngineeringError(
            f"Definition {definition_name!r} requires numeric column {column!r}"
        )
    numeric = series.astype(float)
    infinite = numeric.notna() & ~np.isfinite(numeric)
    if infinite.any():
        raise FeatureEngineeringError(
            f"Definition {definition_name!r} found non-finite values in {column!r}"
        )
    return numeric


def _period_axis(frame: pd.DataFrame, frequency: Frequency) -> tuple[pd.Index, pd.Index]:
    if frequency == Frequency.HOURLY:
        keys = pd.DatetimeIndex(frame[PERIOD_START_UTC])
        full = pd.date_range(keys.min(), keys.max(), freq="h", tz="UTC")
    else:
        local = frame[PERIOD_START_LOCAL]
        keys = pd.DatetimeIndex(local.dt.tz_localize(None))
        full = pd.date_range(keys.min(), keys.max(), freq="D")
    return keys, full


def _lag_or_rolling(
    source: pd.Series,
    frame: pd.DataFrame,
    frequency: Frequency,
    definition: FeatureDefinition,
) -> pd.Series:
    keys, full_axis = _period_axis(frame, frequency)
    indexed = pd.Series(source.to_numpy(dtype=float), index=keys).reindex(full_axis)
    if definition.operation == FeatureOperation.LAG:
        assert definition.periods is not None
        calculated = indexed.shift(definition.periods)
    else:
        assert definition.window is not None
        assert definition.min_periods is not None
        rolling_source = indexed if definition.include_current else indexed.shift(1)
        calculated = rolling_source.rolling(
            window=definition.window,
            min_periods=definition.min_periods,
        ).mean()
    return pd.Series(calculated.reindex(keys).to_numpy(dtype=float), index=frame.index)


def _raw_lineage(inputs: list[str], lineage: dict[str, list[str]]) -> list[str]:
    raw: list[str] = []
    for input_name in inputs:
        sources = lineage.get(input_name, [input_name])
        for source in sources:
            if source not in raw:
                raw.append(source)
    return raw


def apply_feature_recipe(
    prepared: pd.DataFrame, recipe: FeatureSetRecipe
) -> FeatureExecutionResult:
    """Apply only the whitelisted ordered definitions and return a new frame."""

    frame = validate_prepared_frame(prepared, recipe.prepared_frequency)
    audits: list[FeatureAudit] = []
    warnings: list[EngineeringWarning] = []
    lineage: dict[str, list[str]] = {}
    original_columns = set(frame.columns)

    for definition in recipe.ordered_features():
        if definition.name in original_columns or definition.name in frame.columns:
            raise FeatureEngineeringError(
                f"Feature output name {definition.name!r} collides with an existing column"
            )
        inputs = [_numeric_series(frame, column, definition.name) for column in definition.inputs]
        with np.errstate(all="ignore"):
            if definition.operation == FeatureOperation.ADD:
                output = inputs[0] + inputs[1]
            elif definition.operation == FeatureOperation.SUBTRACT:
                output = inputs[0] - inputs[1]
            elif definition.operation == FeatureOperation.MULTIPLY:
                output = inputs[0] * inputs[1]
            elif definition.operation == FeatureOperation.DIVIDE:
                denominator = inputs[1]
                zero = denominator.notna() & denominator.eq(0.0)
                if zero.any() and definition.zero_denominator_policy == DivisionZeroPolicy.ERROR:
                    raise FeatureEngineeringError(
                        f"Feature {definition.name!r} has {int(zero.sum())} zero denominators"
                    )
                output = inputs[0] / denominator.mask(zero)
                if zero.any():
                    warnings.append(
                        EngineeringWarning(
                            code="division_by_zero_missing",
                            definition_name=definition.name,
                            message=(
                                "Zero denominators were converted to missing values; no infinity "
                                "was produced."
                            ),
                            count=int(zero.sum()),
                            affected_timestamps=_timestamps(frame, zero),
                        )
                    )
            else:
                output = _lag_or_rolling(inputs[0], frame, recipe.prepared_frequency, definition)
        nonfinite = output.notna() & ~np.isfinite(output.astype(float))
        if nonfinite.any():
            raise FeatureEngineeringError(f"Feature {definition.name!r} produced non-finite values")
        frame[definition.name] = output.astype(float)
        raw_sources = _raw_lineage(definition.inputs, lineage)
        lineage[definition.name] = raw_sources
        settings = definition.model_dump(
            mode="json",
            include={
                "zero_denominator_policy",
                "periods",
                "lag_direction",
                "window",
                "min_periods",
                "include_current",
            },
            exclude_none=True,
        )
        direction = None
        if definition.operation == FeatureOperation.LAG:
            direction = (
                f"{definition.inputs[0]} from {definition.periods} earlier prepared period(s) "
                "is aligned to the current result/target period"
            )
        elif definition.operation == FeatureOperation.ROLLING_MEAN:
            position = "including" if definition.include_current else "excluding"
            direction = f"Trailing window {position} the current prepared period"
        audits.append(
            FeatureAudit(
                name=definition.name,
                order=definition.order,
                operation=definition.operation,
                inputs=definition.inputs,
                raw_source_columns=raw_sources,
                unit_label=definition.unit_label,
                rationale=definition.rationale,
                direction_statement=direction,
                settings=settings,
                output_nonmissing_count=int(frame[definition.name].notna().sum()),
                output_missing_count=int(frame[definition.name].isna().sum()),
            )
        )
    return FeatureExecutionResult(frame=frame, audits=audits, warnings=warnings)


def _reference_masks(
    frame: pd.DataFrame, definition: OutlierFlagDefinition, values: pd.Series
) -> tuple[pd.Series, pd.Series]:
    population = pd.Series(True, index=frame.index, dtype=bool)
    if definition.reference.kind == ReferencePopulationKind.DATE_RANGE:
        timestamps = frame[PERIOD_START_UTC]
        if definition.reference.start_utc is not None:
            start = pd.Timestamp(definition.reference.start_utc).tz_convert("UTC")
            population &= timestamps >= start
        if definition.reference.end_utc is not None:
            end = pd.Timestamp(definition.reference.end_utc).tz_convert("UTC")
            population &= timestamps < end
    return population, population & values.notna()


def flag_reference_rows(frame: pd.DataFrame, definition: OutlierFlagDefinition) -> pd.Series:
    """Recover which saved readings contributed to the limits, without refitting."""
    _, used = _reference_masks(frame, definition, frame[definition.column])
    return used & definition.active


def _tail_mask(values: pd.Series, lower: float, upper: float, tail: OutlierTail) -> pd.Series:
    if tail == OutlierTail.LOWER:
        return values.notna() & values.lt(lower)
    if tail == OutlierTail.UPPER:
        return values.notna() & values.gt(upper)
    return values.notna() & (values.lt(lower) | values.gt(upper))


def apply_outlier_flags(feature_frame: pd.DataFrame, recipe: FilterSetRecipe) -> OutlierFlagResult:
    """Calculate flags as previews; this function has no included-row mask."""

    frame = feature_frame.copy(deep=True)
    audits: list[OutlierFlagAudit] = []
    warnings: list[EngineeringWarning] = []
    for definition in recipe.ordered_flags():
        if definition.name in frame.columns:
            raise FeatureEngineeringError(
                f"Outlier flag name {definition.name!r} collides with an existing column"
            )
        values = _numeric_series(frame, definition.column, definition.name)
        population, reference_mask = _reference_masks(frame, definition, values)
        reference_values = values[reference_mask]
        thresholds: dict[str, float] = {}
        comparison = "inactive; no rows evaluated"
        flagged = pd.Series(False, index=frame.index, dtype=bool)
        assert definition.multiplier is not None
        if definition.active:
            if reference_values.empty:
                raise FeatureEngineeringError(
                    f"Outlier flag {definition.name!r} has no nonmissing reference observations"
                )
            if definition.method == OutlierMethod.IQR:
                q1 = float(reference_values.quantile(0.25, interpolation="linear"))
                q3 = float(reference_values.quantile(0.75, interpolation="linear"))
                spread = q3 - q1
                lower = q1 - definition.multiplier * spread
                upper = q3 + definition.multiplier * spread
                thresholds = {
                    "q1": q1,
                    "q3": q3,
                    "iqr": spread,
                    "lower": lower,
                    "upper": upper,
                }
                comparison = "strictly outside linear-interpolation IQR fences"
            else:
                if len(reference_values) < 2:
                    raise FeatureEngineeringError(
                        f"Outlier flag {definition.name!r} requires at least two nonmissing "
                        "reference observations for sample standard deviation"
                    )
                mean = float(reference_values.mean())
                spread = float(reference_values.std(ddof=1))
                lower = mean - definition.multiplier * spread
                upper = mean + definition.multiplier * spread
                thresholds = {
                    "mean": mean,
                    "sample_standard_deviation": spread,
                    "lower": lower,
                    "upper": upper,
                }
                comparison = "strictly outside sample-standard-deviation bounds (ddof=1)"
            if spread == 0:
                warnings.append(
                    EngineeringWarning(
                        code="zero_reference_spread",
                        definition_name=definition.name,
                        message="Reference spread is zero; the lower and upper bounds collapse.",
                        count=len(reference_values),
                    )
                )
            flagged = _tail_mask(values, lower, upper, definition.tail)
        frame[definition.name] = flagged.astype(bool)
        audits.append(
            OutlierFlagAudit(
                name=definition.name,
                order=definition.order,
                active=definition.active,
                column=definition.column,
                method=definition.method,
                multiplier=float(definition.multiplier),
                tail=definition.tail,
                rationale=definition.rationale,
                reference_population=definition.reference.model_dump(mode="json"),
                reference_row_count=int(population.sum()),
                reference_nonmissing_count=int(reference_mask.sum()),
                thresholds=thresholds,
                comparison=comparison,
                flagged_row_count=int(flagged.sum()),
                flagged_timestamps=_timestamps(frame, flagged),
            )
        )
    return OutlierFlagResult(frame=frame, audits=audits, warnings=warnings)
