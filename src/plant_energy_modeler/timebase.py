"""Timestamp normalization and DST-safe output-period construction."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd

from plant_energy_modeler.config import (
    AmbiguousTimePolicy,
    DuplicateAggregation,
    DuplicatePolicy,
    Frequency,
    PreparationRecipe,
    TimeConfig,
)
from plant_energy_modeler.errors import TimeNormalizationError

UTC = "UTC"
_FULL_YEAR = re.compile(r"(?<![\d.])\d{4}(?!\d)")


@dataclass(frozen=True)
class TimeNormalizationStats:
    parsed_rows: int
    invalid_timestamp_rows: int
    invalid_interval_end_rows: int
    duplicate_timestamp_count: int
    non_monotonic_row_count: int
    gap_count: int
    largest_gap_minutes: float | None


@dataclass(frozen=True)
class NormalizedSource:
    frame: pd.DataFrame
    stats: TimeNormalizationStats


def _ambiguous_argument(policy: AmbiguousTimePolicy) -> str | bool:
    arguments: dict[AmbiguousTimePolicy, str | bool] = {
        AmbiguousTimePolicy.RAISE: "raise",
        AmbiguousTimePolicy.INFER: "infer",
        AmbiguousTimePolicy.FIRST: True,
        AmbiguousTimePolicy.SECOND: False,
        AmbiguousTimePolicy.NAT: "NaT",
    }
    return arguments[policy]


def _nonexistent_argument(policy: str) -> str:
    return {
        "raise": "raise",
        "shift_forward": "shift_forward",
        "shift_backward": "shift_backward",
        "nat": "NaT",
    }[policy]


def _parse_scalar(value: object) -> pd.Timestamp | None:
    if pd.isna(value):
        return None
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if pd.isna(parsed):
        return None
    return parsed


def _timestamps_are_aware(parsed: list[pd.Timestamp | None], column_name: str) -> bool:
    awareness = {
        item.tzinfo is not None and item.utcoffset() is not None
        for item in parsed
        if item is not None
    }
    if len(awareness) > 1:
        raise TimeNormalizationError(
            f"Column {column_name!r} mixes aware and naive timestamps; normalize the export "
            "or use one explicit source time convention."
        )
    return awareness == {True}


def display_timestamps(values: pd.Series) -> tuple[pd.DatetimeIndex, bool]:
    """Keep clock readings for naive dates and display offset-aware dates in UTC."""

    if pd.api.types.is_datetime64_any_dtype(values):
        index = pd.DatetimeIndex(values)
        if index.tz is None:
            return index, False
        return index.tz_convert(UTC).tz_localize(None), True

    def dated(value: object) -> pd.Timestamp | None:
        if isinstance(value, date):
            return _parse_scalar(value)
        if not isinstance(value, str):
            return None
        text = value.strip()
        # Partial dates and time-only cells must not inherit today's date.
        try:
            return _parse_scalar(datetime.fromisoformat(text))
        except ValueError:
            return _parse_scalar(text) if _FULL_YEAR.search(text.split(":", 1)[0]) else None

    parsed = [dated(value) for value in values]
    utc = _timestamps_are_aware(parsed, str(values.name))
    index = pd.DatetimeIndex(pd.to_datetime(parsed, utc=utc))
    return index.tz_localize(None), utc


def normalize_timestamp_values(
    values: pd.Series,
    config: TimeConfig,
    *,
    column_name: str,
) -> pd.Series:
    """Parse a wholly aware or wholly naive timestamp column to canonical UTC."""

    parsed = [_parse_scalar(value) for value in values]
    if _timestamps_are_aware(parsed, column_name):
        result = pd.to_datetime(values, errors="coerce", utc=True)
        return pd.Series(result, index=values.index, dtype="datetime64[ns, UTC]")
    if config.source_timezone is None:
        raise TimeNormalizationError(
            f"Column {column_name!r} contains naive timestamps; time.source_timezone is required."
        )

    naive = pd.DatetimeIndex([pd.NaT if item is None else item.to_datetime64() for item in parsed])
    try:
        localized = naive.tz_localize(
            config.source_timezone,
            ambiguous=_ambiguous_argument(config.ambiguous_time_policy),
            nonexistent=_nonexistent_argument(config.nonexistent_time_policy.value),
        )
    except (ValueError, TypeError) as exc:
        raise TimeNormalizationError(
            f"Could not localize {column_name!r} in {config.source_timezone} with "
            f"ambiguous={config.ambiguous_time_policy.value} and "
            f"nonexistent={config.nonexistent_time_policy.value}: {exc}"
        ) from exc
    return pd.Series(localized.tz_convert(UTC), index=values.index, dtype="datetime64[ns, UTC]")


def _aggregate_duplicates(frame: pd.DataFrame, recipe: PreparationRecipe) -> pd.DataFrame:
    operation = recipe.quality.duplicate_aggregation
    if operation is None:
        raise TimeNormalizationError("duplicate aggregation operation was not configured")
    numeric_columns = [
        "__target_numeric",
        *(f"__process_numeric__{column}" for column in recipe.data.process_columns),
    ]

    def aggregate_series(series: pd.Series) -> Any:
        if operation == DuplicateAggregation.MEAN:
            return series.mean()
        if operation == DuplicateAggregation.SUM:
            return series.sum(min_count=1)
        if operation == DuplicateAggregation.MINIMUM:
            return series.min()
        if operation == DuplicateAggregation.MAXIMUM:
            return series.max()
        raise TimeNormalizationError(f"Unsupported duplicate aggregation: {operation}")

    rows: list[dict[str, Any]] = []
    for timestamp, group in frame.groupby("__timestamp_utc", sort=True, dropna=False):
        row = group.iloc[0].to_dict()
        row["__timestamp_utc"] = timestamp
        row["__source_row_id"] = int(group["__source_row_id"].min())
        for column in numeric_columns:
            row[column] = aggregate_series(group[column])
        rows.append(row)
    return pd.DataFrame(rows)


def normalize_source(frame: pd.DataFrame, recipe: PreparationRecipe) -> NormalizedSource:
    """Normalize timestamps, report original ordering, and apply duplicate policy."""

    normalized = frame.copy()
    timestamp_column = recipe.data.timestamp_column
    normalized["__timestamp_utc"] = normalize_timestamp_values(
        normalized[timestamp_column], recipe.time, column_name=timestamp_column
    )
    invalid_timestamp_rows = int(normalized["__timestamp_utc"].isna().sum())

    invalid_interval_end_rows = 0
    if recipe.target.interval_end_column is not None:
        end_column = recipe.target.interval_end_column
        normalized["__interval_end_utc"] = normalize_timestamp_values(
            normalized[end_column], recipe.time, column_name=end_column
        )
        invalid_interval_end_rows = int(normalized["__interval_end_utc"].isna().sum())

    valid_timestamps_in_source_order = normalized["__timestamp_utc"].dropna()
    non_monotonic = int((valid_timestamps_in_source_order.diff() < pd.Timedelta(0)).sum())
    normalized = normalized.loc[normalized["__timestamp_utc"].notna()].copy()

    duplicate_mask = normalized["__timestamp_utc"].duplicated(keep=False)
    duplicate_count = int(duplicate_mask.sum())
    if duplicate_count:
        policy = recipe.quality.duplicate_policy
        if policy == DuplicatePolicy.ERROR:
            examples = (
                normalized.loc[duplicate_mask, "__timestamp_utc"].head(3).astype(str).tolist()
            )
            raise TimeNormalizationError(
                f"Found {duplicate_count} rows participating in duplicate timestamps, for example "
                f"{examples}. Select keep_first, keep_last, or an explicit aggregate policy."
            )
        if policy == DuplicatePolicy.KEEP_FIRST:
            normalized = normalized.drop_duplicates("__timestamp_utc", keep="first")
        elif policy == DuplicatePolicy.KEEP_LAST:
            normalized = normalized.drop_duplicates("__timestamp_utc", keep="last")
        elif policy == DuplicatePolicy.AGGREGATE:
            normalized = _aggregate_duplicates(normalized, recipe)

    normalized = normalized.sort_values("__timestamp_utc", kind="stable").reset_index(drop=True)
    gaps = normalized["__timestamp_utc"].diff().dropna().dt.total_seconds().div(60)
    largest_gap = float(gaps.max()) if not gaps.empty else None
    threshold = recipe.quality.maximum_gap_minutes or recipe.target.nominal_interval_minutes
    gap_count = int((gaps > threshold).sum()) if threshold is not None else 0

    return NormalizedSource(
        frame=normalized,
        stats=TimeNormalizationStats(
            parsed_rows=len(normalized),
            invalid_timestamp_rows=invalid_timestamp_rows,
            invalid_interval_end_rows=invalid_interval_end_rows,
            duplicate_timestamp_count=duplicate_count,
            non_monotonic_row_count=non_monotonic,
            gap_count=gap_count,
            largest_gap_minutes=largest_gap,
        ),
    )


def _localize_daily_boundaries(dates: list[date], config: TimeConfig) -> pd.DatetimeIndex:
    naive = pd.DatetimeIndex([datetime.combine(day, config.plant_day_start) for day in dates])
    ambiguous: str | bool = _ambiguous_argument(config.ambiguous_time_policy)
    try:
        return naive.tz_localize(
            config.plant_timezone,
            ambiguous=ambiguous,
            nonexistent=_nonexistent_argument(config.nonexistent_time_policy.value),
        )
    except (ValueError, TypeError) as exc:
        raise TimeNormalizationError(
            "Plant-day boundaries could not be localized. If the configured day start falls "
            "inside a DST transition, select explicit first/second and nonexistent-time policies: "
            f"{exc}"
        ) from exc


def build_periods(
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    frequency: Frequency,
    config: TimeConfig,
) -> pd.DataFrame:
    """Create UTC boundaries with local labels and actual expected durations."""

    if start_utc.tzinfo is None or end_utc.tzinfo is None:
        raise TimeNormalizationError("Internal period bounds must be timezone-aware")
    start_utc = start_utc.tz_convert(UTC)
    end_utc = end_utc.tz_convert(UTC)
    if end_utc <= start_utc:
        raise TimeNormalizationError("Output period range must have positive duration")

    if frequency == Frequency.HOURLY:
        first = start_utc.floor("h")
        last = end_utc.ceil("h")
        boundaries_utc = pd.date_range(first, last, freq="h", tz=UTC)
        boundaries_local = boundaries_utc.tz_convert(config.plant_timezone)
    else:
        local_start = start_utc.tz_convert(config.plant_timezone)
        local_end = end_utc.tz_convert(config.plant_timezone)
        first_date = local_start.date() - timedelta(days=2)
        last_date = local_end.date() + timedelta(days=2)
        count = (last_date - first_date).days + 1
        dates = [first_date + timedelta(days=offset) for offset in range(count)]
        all_local = _localize_daily_boundaries(dates, config)
        all_utc = all_local.tz_convert(UTC)
        before = all_utc[all_utc <= start_utc]
        after = all_utc[all_utc >= end_utc]
        if before.empty or after.empty:
            raise TimeNormalizationError("Could not bracket source range with plant-day boundaries")
        first_position = all_utc.get_loc(before[-1])
        last_position = all_utc.get_loc(after[0])
        boundaries_utc = all_utc[first_position : last_position + 1]
        boundaries_local = all_local[first_position : last_position + 1]

    rows: list[dict[str, object]] = []
    for index in range(len(boundaries_utc) - 1):
        period_start = boundaries_utc[index]
        period_end = boundaries_utc[index + 1]
        rows.append(
            {
                "period_start_utc": period_start,
                "period_end_utc": period_end,
                "period_start_local": boundaries_local[index],
                "period_end_local": boundaries_local[index + 1],
                "expected_duration_hours": (period_end - period_start).total_seconds() / 3600,
            }
        )
    return pd.DataFrame(rows)
