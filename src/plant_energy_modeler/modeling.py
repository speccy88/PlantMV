"""Shared complete-case rows, chronology, and lineage for paired OLS/PLS fits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import Field

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ModelingError
from plant_energy_modeler.features import PERIOD_START_UTC
from plant_energy_modeler.metrics import ModelPeriod
from plant_energy_modeler.model_config import ChronologicalSplit, ModelRunRecipe, SplitKind
from plant_energy_modeler.recipes import FeatureSetRecipe, FilterOperation, FilterSetRecipe

OUTSIDE_SPLIT = "outside_split"
NOT_ELIGIBLE = "not_eligible"


def split_reference_issues(filters: FilterSetRecipe, split: ChronologicalSplit) -> list[str]:
    """Check learned exclusion limits against declared boundaries, before inspecting outcomes.

    References use prepared, nonmissing readings before exclusion. Use the declared
    training end even if every observation near the cutoff happens to be excluded.
    A descriptive flag on its own does not change the common sample.
    """
    excluded = {
        rule.flag_name
        for rule in filters.filters
        if rule.active and rule.operation == FilterOperation.EXCLUDE_FLAGGED
    }
    end = split.cutoff_utc or split.train_end_utc
    assert end is not None
    issues = []
    for flag in filters.ordered_flags():
        if not flag.active or flag.name not in excluded:
            continue
        ref = flag.reference
        if ref.end_utc is None or pd.Timestamp(ref.end_utc) > pd.Timestamp(end):
            issues.append(
                f"« {flag.name} » doit avoir une fin de référence exclusive au plus tard "
                f"le {end.isoformat()} (fin de l'entraînement)."
            )
        if split.train_start_utc is not None and (
            ref.start_utc is None
            or pd.Timestamp(ref.start_utc) < pd.Timestamp(split.train_start_utc)
        ):
            issues.append(
                f"« {flag.name} » doit commencer au plus tôt le "
                f"{split.train_start_utc.isoformat()} (début de l'entraînement)."
            )
    return issues


class ModelTermLineage(StrictModel):
    """Visible raw-source expansion for one selected model term."""

    term: str
    derived: bool
    operation: str | None
    inputs: list[str]
    raw_source_columns: list[str]
    unit_label: str | None
    rationale: str | None


class LineageSummary(StrictModel):
    model_term_count: int = Field(ge=1)
    distinct_raw_source_count: int = Field(ge=1)
    distinct_raw_source_columns: list[str]
    terms: list[ModelTermLineage]
    candidate_complexity_label: str
    composite_counting_status: str = (
        "Open decision OD-003 — Hydro-Québec counting of composite features is unresolved"
    )


class ModelDatasetAudit(StrictModel):
    """Counts proving how the one shared modeling row set was formed."""

    input_row_count: int = Field(ge=1)
    feature_002_included_count: int = Field(ge=0)
    complete_case_excluded_from_included_count: int = Field(ge=0)
    shared_complete_case_count: int = Field(ge=0)
    outside_split_count: int = Field(ge=0)
    train_row_count: int = Field(ge=0)
    validation_row_count: int = Field(ge=0)
    common_complete_case_columns: list[str]
    common_complete_case: bool = True
    row_identifier: str = PERIOD_START_UTC
    split_boundary_semantics: str = "inclusive start, exclusive end; cutoff uses train < cutoff"


@dataclass(frozen=True)
class SharedModelDataset:
    """The sole arrays and row identifiers accepted by both statistical methods."""

    recipe: ModelRunRecipe
    row_mask: pd.DataFrame
    selected_rows: pd.DataFrame
    lineage: LineageSummary
    audit: ModelDatasetAudit
    x_train: NDArray[np.float64]
    y_train: NDArray[np.float64]
    x_validation: NDArray[np.float64]
    y_validation: NDArray[np.float64]
    train_timestamps: pd.DatetimeIndex
    validation_timestamps: pd.DatetimeIndex


def _timestamp_series(frame: pd.DataFrame, source_name: str) -> pd.Series:
    if PERIOD_START_UTC not in frame.columns:
        raise ModelingError(
            f"{source_name} is missing required row identifier {PERIOD_START_UTC!r}"
        )
    timestamps = frame[PERIOD_START_UTC]
    if not isinstance(timestamps.dtype, pd.DatetimeTZDtype):
        raise ModelingError(f"{source_name}.{PERIOD_START_UTC} must be timezone-aware")
    if timestamps.isna().any():
        raise ModelingError(f"{source_name}.{PERIOD_START_UTC} cannot contain missing values")
    normalized = pd.Series(
        pd.DatetimeIndex(timestamps).tz_convert("UTC"),
        index=frame.index,
        name=PERIOD_START_UTC,
    )
    if normalized.duplicated().any():
        duplicates = normalized[normalized.duplicated(keep=False)].astype(str).unique().tolist()
        raise ModelingError(
            f"{source_name}.{PERIOD_START_UTC} must be unique; duplicates={duplicates[:5]}"
        )
    return normalized


def _validate_and_align_inputs(
    prepared_features: pd.DataFrame, included_rows: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series]:
    if prepared_features.empty:
        raise ModelingError("prepared_features contains no rows")
    feature_timestamps = _timestamp_series(prepared_features, "prepared_features")
    mask_timestamps = _timestamp_series(included_rows, "included_rows")
    if not feature_timestamps.is_monotonic_increasing:
        raise ModelingError("prepared_features rows must be ordered chronologically")
    if "included" not in included_rows.columns:
        raise ModelingError("included_rows is missing the Feature 002 'included' mask")
    included = included_rows["included"]
    if not pd.api.types.is_bool_dtype(included.dtype) or included.isna().any():
        raise ModelingError("included_rows.included must be a complete Boolean mask")

    feature_keys = set(pd.DatetimeIndex(feature_timestamps))
    mask_keys = set(pd.DatetimeIndex(mask_timestamps))
    if feature_keys != mask_keys:
        missing = sorted(feature_keys - mask_keys)
        orphan = sorted(mask_keys - feature_keys)
        raise ModelingError(
            "Feature and mask row identifiers differ; "
            f"missing_from_mask={[value.isoformat() for value in missing[:5]]}, "
            f"orphan_mask_rows={[value.isoformat() for value in orphan[:5]]}"
        )

    frame = prepared_features.copy(deep=True)
    frame[PERIOD_START_UTC] = feature_timestamps
    mask_by_time = pd.Series(
        included.to_numpy(dtype=bool),
        index=pd.DatetimeIndex(mask_timestamps),
        dtype=bool,
    )
    aligned = mask_by_time.reindex(pd.DatetimeIndex(feature_timestamps))
    if aligned.isna().any():  # defensive after exact key-set equality
        raise ModelingError("Could not align included rows by canonical UTC period")
    return frame, pd.Series(aligned.to_numpy(dtype=bool), index=frame.index, dtype=bool)


def _validate_selected_columns(
    frame: pd.DataFrame, included: pd.Series, recipe: ModelRunRecipe
) -> None:
    selected = [recipe.target_column, *recipe.model_terms]
    missing = [column for column in selected if column not in frame.columns]
    if missing:
        raise ModelingError(f"Selected modeling columns are missing: {missing}")
    for column in selected:
        values = frame[column]
        if (
            not pd.api.types.is_numeric_dtype(values.dtype)
            or pd.api.types.is_bool_dtype(values.dtype)
            or pd.api.types.is_complex_dtype(values.dtype)
        ):
            raise ModelingError(
                f"Selected modeling column {column!r} must be numeric, real-valued, and non-Boolean"
            )
        numeric = values.astype(float)
        nonfinite = included & numeric.notna() & ~np.isfinite(numeric)
        if nonfinite.any():
            timestamps = frame.loc[nonfinite, PERIOD_START_UTC].astype(str).tolist()
            raise ModelingError(
                f"Selected modeling column {column!r} contains non-finite included values at "
                f"{timestamps[:5]}"
            )


def build_lineage(model_terms: list[str], feature_recipe: FeatureSetRecipe) -> LineageSummary:
    """Recursively expand Feature 002 terms to a stable raw-column union."""

    definitions = {definition.name: definition for definition in feature_recipe.features}
    cache: dict[str, list[str]] = {}

    def raw_sources(name: str) -> list[str]:
        cached = cache.get(name)
        if cached is not None:
            return cached
        definition = definitions.get(name)
        if definition is None:
            cache[name] = [name]
            return cache[name]
        raw: list[str] = []
        for input_name in definition.inputs:
            for source in raw_sources(input_name):
                if source not in raw:
                    raw.append(source)
        cache[name] = raw
        return raw

    term_records: list[ModelTermLineage] = []
    distinct: list[str] = []
    for term in model_terms:
        definition = definitions.get(term)
        raw = list(raw_sources(term))
        for source in raw:
            if source not in distinct:
                distinct.append(source)
        term_records.append(
            ModelTermLineage(
                term=term,
                derived=definition is not None,
                operation=None if definition is None else definition.operation.value,
                inputs=[] if definition is None else list(definition.inputs),
                raw_source_columns=raw,
                unit_label=None if definition is None else definition.unit_label,
                rationale=None if definition is None else definition.rationale,
            )
        )
    return LineageSummary(
        model_term_count=len(model_terms),
        distinct_raw_source_count=len(distinct),
        distinct_raw_source_columns=distinct,
        terms=term_records,
        candidate_complexity_label=(
            "Standard variable-count candidate" if len(model_terms) <= 5 else "nonstandard >5 terms"
        ),
    )


def _split_masks(
    timestamps: pd.Series, eligible: pd.Series, recipe: ModelRunRecipe
) -> tuple[pd.Series, pd.Series]:
    split = recipe.split
    if split.kind == SplitKind.CUTOFF:
        assert split.cutoff_utc is not None
        cutoff = pd.Timestamp(split.cutoff_utc).tz_convert("UTC")
        return eligible & timestamps.lt(cutoff), eligible & timestamps.ge(cutoff)

    assert split.train_start_utc is not None
    assert split.train_end_utc is not None
    assert split.validation_start_utc is not None
    assert split.validation_end_utc is not None
    train_start = pd.Timestamp(split.train_start_utc).tz_convert("UTC")
    train_end = pd.Timestamp(split.train_end_utc).tz_convert("UTC")
    validation_start = pd.Timestamp(split.validation_start_utc).tz_convert("UTC")
    validation_end = pd.Timestamp(split.validation_end_utc).tz_convert("UTC")
    train = eligible & timestamps.ge(train_start) & timestamps.lt(train_end)
    validation = eligible & timestamps.ge(validation_start) & timestamps.lt(validation_end)
    return train, validation


def _readonly_float_array(frame: pd.DataFrame | pd.Series) -> NDArray[np.float64]:
    values = np.asarray(frame.to_numpy(dtype=np.float64), dtype=np.float64)
    values.setflags(write=False)
    return values


def build_shared_model_dataset(
    prepared_features: pd.DataFrame,
    included_rows: pd.DataFrame,
    feature_recipe: FeatureSetRecipe,
    recipe: ModelRunRecipe,
) -> SharedModelDataset:
    """Build the one auditable row set and chronological split used by OLS and PLS."""

    if feature_recipe.project_name != recipe.project_name:
        raise ModelingError(
            "Model and feature recipes must share project_name; "
            f"got {recipe.project_name!r} and {feature_recipe.project_name!r}"
        )
    if feature_recipe.prepared_frequency != recipe.prepared_frequency:
        raise ModelingError(
            "Model prepared_frequency differs from the Feature 002 feature recipe; "
            f"got {recipe.prepared_frequency.value!r} and "
            f"{feature_recipe.prepared_frequency.value!r}"
        )

    frame, included = _validate_and_align_inputs(prepared_features, included_rows)
    _validate_selected_columns(frame, included, recipe)
    selected_columns = [recipe.target_column, *recipe.model_terms]
    complete = frame[selected_columns].notna().all(axis=1)
    eligible = included & complete
    train, validation = _split_masks(frame[PERIOD_START_UTC], eligible, recipe)
    selected = train | validation
    outside = eligible & ~selected

    minimum_training_rows = len(recipe.model_terms) + 2
    train_count = int(train.sum())
    validation_count = int(validation.sum())
    if train_count < minimum_training_rows:
        raise ModelingError(
            f"Training has {train_count} shared complete-case rows; at least "
            f"{minimum_training_rows} are required for {len(recipe.model_terms)} OLS terms, "
            "an intercept, and positive residual degrees of freedom"
        )
    if validation_count < 2:
        raise ModelingError(
            f"Validation has {validation_count} shared complete-case rows; at least 2 are required"
        )
    last_train = frame.loc[train, PERIOD_START_UTC].max()
    first_validation = frame.loc[validation, PERIOD_START_UTC].min()
    if last_train >= first_validation:
        raise ModelingError(
            "Validation observations must be strictly later than all training observations"
        )

    split_label = pd.Series(NOT_ELIGIBLE, index=frame.index, dtype="string")
    split_label.loc[outside] = OUTSIDE_SPLIT
    split_label.loc[train] = ModelPeriod.TRAIN.value
    split_label.loc[validation] = ModelPeriod.VALIDATION.value
    row_mask = pd.DataFrame(
        {
            PERIOD_START_UTC: frame[PERIOD_START_UTC],
            "feature_002_included": included,
            "complete_case": complete,
            "shared_complete_case": eligible,
            "selected_for_model": selected,
            "split": split_label,
        }
    )
    selected_rows = frame.loc[selected, [PERIOD_START_UTC, *selected_columns]].copy()
    selected_rows.insert(
        1,
        "split",
        split_label.loc[selected].astype("string").to_numpy(),
    )
    lineage = build_lineage(recipe.model_terms, feature_recipe)
    audit = ModelDatasetAudit(
        input_row_count=len(frame),
        feature_002_included_count=int(included.sum()),
        complete_case_excluded_from_included_count=int((included & ~complete).sum()),
        shared_complete_case_count=int(eligible.sum()),
        outside_split_count=int(outside.sum()),
        train_row_count=train_count,
        validation_row_count=validation_count,
        common_complete_case_columns=selected_columns,
    )

    x_train = _readonly_float_array(frame.loc[train, recipe.model_terms])
    y_train = _readonly_float_array(frame.loc[train, recipe.target_column])
    x_validation = _readonly_float_array(frame.loc[validation, recipe.model_terms])
    y_validation = _readonly_float_array(frame.loc[validation, recipe.target_column])
    return SharedModelDataset(
        recipe=recipe,
        row_mask=row_mask.reset_index(drop=True),
        selected_rows=selected_rows.reset_index(drop=True),
        lineage=lineage,
        audit=audit,
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        train_timestamps=pd.DatetimeIndex(frame.loc[train, PERIOD_START_UTC]),
        validation_timestamps=pd.DatetimeIndex(frame.loc[validation, PERIOD_START_UTC]),
    )


def model_dataset_manifest(dataset: SharedModelDataset) -> dict[str, Any]:
    """Return JSON-ready shared-row metadata without duplicating all row identifiers."""

    return {
        "audit": dataset.audit.model_dump(mode="json"),
        "lineage": dataset.lineage.model_dump(mode="json"),
        "train_time_range": {
            "minimum": dataset.train_timestamps.min().isoformat(),
            "maximum": dataset.train_timestamps.max().isoformat(),
        },
        "validation_time_range": {
            "minimum": dataset.validation_timestamps.min().isoformat(),
            "maximum": dataset.validation_timestamps.max().isoformat(),
        },
    }
