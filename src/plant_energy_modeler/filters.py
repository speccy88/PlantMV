"""Ordered, reversible included-row filters and audit artifacts for Feature 002."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import FilterError
from plant_energy_modeler.features import PERIOD_START_UTC
from plant_energy_modeler.recipes import (
    FilterDefinition,
    FilterOperation,
    FilterSetRecipe,
)


class FilterAudit(StrictModel):
    name: str
    order: int
    operation: FilterOperation
    active: bool
    reason: str
    reference_population: str
    rows_before: int
    condition_match_count: int
    rows_after: int
    affected_row_count: int
    affected_timestamps: list[str]
    audit_column: str
    rule: dict[str, Any]


@dataclass(frozen=True)
class FilterExecutionResult:
    included_rows: pd.DataFrame
    audits: list[FilterAudit]


def _timestamps(frame: pd.DataFrame, mask: pd.Series) -> list[str]:
    return [value.isoformat() for value in frame.loc[mask, PERIOD_START_UTC].tolist()]


def _column(frame: pd.DataFrame, name: str, filter_name: str) -> pd.Series:
    if name not in frame.columns:
        raise FilterError(f"Filter {filter_name!r} references missing column {name!r}")
    return frame[name]


def _numeric_column(frame: pd.DataFrame, name: str, filter_name: str) -> pd.Series:
    values = _column(frame, name, filter_name)
    if not pd.api.types.is_numeric_dtype(values.dtype) or pd.api.types.is_bool_dtype(values.dtype):
        raise FilterError(f"Filter {filter_name!r} requires numeric column {name!r}")
    numeric = values.astype(float)
    infinite = numeric.notna() & ~np.isfinite(numeric)
    if infinite.any():
        raise FilterError(f"Filter {filter_name!r} found non-finite values in {name!r}")
    return numeric


def _keep_condition(
    frame: pd.DataFrame, definition: FilterDefinition, known_periods: set[pd.Timestamp]
) -> pd.Series:
    keep = pd.Series(True, index=frame.index, dtype=bool)
    timestamps = frame[PERIOD_START_UTC]
    if definition.operation == FilterOperation.DATE_RANGE:
        if definition.start_utc is not None:
            keep &= timestamps >= pd.Timestamp(definition.start_utc).tz_convert("UTC")
        if definition.end_utc is not None:
            keep &= timestamps < pd.Timestamp(definition.end_utc).tz_convert("UTC")
        return keep
    if definition.operation == FilterOperation.REQUIRE_NONMISSING:
        assert definition.column is not None
        return _column(frame, definition.column, definition.name).notna()
    if definition.operation in {
        FilterOperation.MINIMUM,
        FilterOperation.MAXIMUM,
        FilterOperation.PRODUCTION_STOP,
    }:
        assert definition.column is not None
        assert definition.threshold is not None
        values = _numeric_column(frame, definition.column, definition.name)
        if definition.operation == FilterOperation.MAXIMUM:
            return values.isna() | values.le(definition.threshold)
        return values.isna() | values.ge(definition.threshold)
    if definition.operation == FilterOperation.EXCLUDE_FLAGGED:
        assert definition.flag_name is not None
        flag = _column(frame, definition.flag_name, definition.name)
        if not pd.api.types.is_bool_dtype(flag.dtype) or flag.isna().any():
            raise FilterError(
                f"Filter {definition.name!r} requires a complete Boolean flag column "
                f"{definition.flag_name!r}"
            )
        return ~flag.astype(bool)
    assert definition.operation == FilterOperation.MANUAL_EXCLUSION
    assert definition.timestamps is not None
    requested = {pd.Timestamp(value).tz_convert("UTC") for value in definition.timestamps}
    missing = sorted(requested - known_periods)
    if missing:
        rendered = [value.isoformat() for value in missing]
        raise FilterError(
            f"Manual filter {definition.name!r} references timestamps absent from prepared data: "
            f"{rendered}"
        )
    return ~timestamps.isin(requested)


def apply_filter_recipe(
    feature_frame: pd.DataFrame, recipe: FilterSetRecipe
) -> FilterExecutionResult:
    """Evaluate filters from a fresh all-true mask and retain each ordered audit step."""

    if PERIOD_START_UTC not in feature_frame.columns:
        raise FilterError(f"Filter input is missing {PERIOD_START_UTC!r}")
    frame = feature_frame
    timestamps = frame[PERIOD_START_UTC]
    if not isinstance(timestamps.dtype, pd.DatetimeTZDtype):
        raise FilterError("period_start_utc must be timezone-aware")
    if timestamps.isna().any() or timestamps.duplicated().any():
        raise FilterError("period_start_utc must be complete and unique")

    flags = {definition.name: definition for definition in recipe.flags}
    for definition in recipe.filters:
        if (
            definition.active
            and definition.operation == FilterOperation.EXCLUDE_FLAGGED
            and definition.flag_name is not None
            and not flags[definition.flag_name].active
        ):
            raise FilterError(
                f"Active filter {definition.name!r} cannot exclude inactive flag "
                f"{definition.flag_name!r}"
            )

    included = pd.Series(True, index=frame.index, dtype=bool)
    first_exclusion = pd.Series(pd.NA, index=frame.index, dtype="string")
    mask_table = pd.DataFrame({PERIOD_START_UTC: timestamps.copy()})
    audits: list[FilterAudit] = []
    known_periods = set(pd.DatetimeIndex(timestamps))

    for definition in recipe.ordered_filters():
        before = int(included.sum())
        keep = _keep_condition(frame, definition, known_periods)
        condition_match = included & ~keep
        if definition.active:
            newly_excluded = condition_match
            included &= keep
        else:
            newly_excluded = pd.Series(False, index=frame.index, dtype=bool)
        first_exclusion.loc[newly_excluded] = definition.name
        audit_column = f"filter_{definition.order:03d}_newly_excluded"
        mask_table[audit_column] = newly_excluded.astype(bool)
        audits.append(
            FilterAudit(
                name=definition.name,
                order=definition.order,
                operation=definition.operation,
                active=definition.active,
                reason=definition.reason,
                reference_population="included_rows_before_filter",
                rows_before=before,
                condition_match_count=int(condition_match.sum()),
                rows_after=int(included.sum()),
                affected_row_count=int(newly_excluded.sum()),
                affected_timestamps=_timestamps(frame, newly_excluded),
                audit_column=audit_column,
                rule=definition.model_dump(mode="json", exclude_none=True),
            )
        )

    mask_table.insert(1, "included", included.astype(bool))
    mask_table.insert(2, "first_exclusion_filter", first_exclusion)
    return FilterExecutionResult(included_rows=mask_table, audits=audits)
