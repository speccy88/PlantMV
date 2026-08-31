from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest

from plant_energy_modeler.errors import ModelingError
from plant_energy_modeler.features import PERIOD_START_UTC
from plant_energy_modeler.model_config import ModelRunRecipe
from plant_energy_modeler.modeling import (
    NOT_ELIGIBLE,
    OUTSIDE_SPLIT,
    build_lineage,
    build_shared_model_dataset,
)
from plant_energy_modeler.recipes import FeatureSetRecipe


def prepared_frame(periods: int = 12) -> pd.DataFrame:
    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=periods, freq="h")
    sequence = np.arange(periods, dtype=float)
    return pd.DataFrame(
        {
            PERIOD_START_UTC: timestamps,
            "energy_mwh": 100.0 + 2.0 * sequence,
            "x_1": 10.0 + sequence,
            "x_2": 50.0 - sequence,
            "ignored": sequence,
        }
    )


def included_frame(
    timestamps: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    included: Sequence[object] | None = None,
) -> pd.DataFrame:
    values = [True] * len(timestamps) if included is None else list(included)
    return pd.DataFrame({PERIOD_START_UTC: timestamps, "included": values})


def feature_recipe(
    *,
    features: list[dict[str, object]] | None = None,
    frequency: str = "hourly",
) -> FeatureSetRecipe:
    return FeatureSetRecipe.model_validate(
        {
            "schema_version": "0.1",
            "project_name": "test-model",
            "created_at": "2026-08-31T12:00:00Z",
            "application_version": "test",
            "prepared_data_path": "prepared_data.parquet",
            "prepared_frequency": frequency,
            "features": features or [],
        }
    )


def model_recipe(
    timestamps: pd.DatetimeIndex,
    *,
    terms: list[str] | None = None,
    split: dict[str, object] | None = None,
    frequency: str = "hourly",
) -> ModelRunRecipe:
    chosen_terms = terms or ["x_1"]
    cutoff_index = len(timestamps) // 2
    return ModelRunRecipe.model_validate(
        {
            "schema_version": "0.1",
            "project_name": "test-model",
            "created_at": "2026-08-31T12:00:00Z",
            "application_version": "test",
            "prepared_features_path": "prepared_features.parquet",
            "included_rows_path": "included_rows.parquet",
            "feature_recipe_path": "features.json",
            "filter_recipe_path": "filters.json",
            "target_column": "energy_mwh",
            "model_terms": chosen_terms,
            "prepared_frequency": frequency,
            "split": split
            or {
                "kind": "cutoff",
                "cutoff_utc": timestamps[cutoff_index].isoformat(),
            },
            "pls_components": 1,
        }
    )


def test_included_mask_is_aligned_by_utc_key_not_by_row_position() -> None:
    prepared = prepared_frame(periods=8)
    timestamps = pd.DatetimeIndex(prepared[PERIOD_START_UTC])
    include_by_prepared_position = [True, False, True, True, True, False, True, True]
    local_reversed_timestamps = timestamps.tz_convert("America/Toronto")[::-1]
    mask = included_frame(local_reversed_timestamps, include_by_prepared_position[::-1])

    dataset = build_shared_model_dataset(
        prepared,
        mask,
        feature_recipe=feature_recipe(),
        recipe=model_recipe(timestamps),
    )

    assert dataset.train_timestamps.tolist() == timestamps[[0, 2, 3]].tolist()
    assert dataset.validation_timestamps.tolist() == timestamps[[4, 6, 7]].tolist()
    assert dataset.x_train[:, 0].tolist() == [10.0, 12.0, 13.0]
    assert dataset.row_mask["feature_002_included"].tolist() == include_by_prepared_position


def test_mask_key_mismatch_reports_missing_and_orphan_identifiers() -> None:
    prepared = prepared_frame(periods=8)
    timestamps = pd.DatetimeIndex(prepared[PERIOD_START_UTC])
    mismatched = timestamps.to_list()
    mismatched[-1] = pd.Timestamp("2026-02-01T00:00:00Z")
    mask = included_frame(mismatched)

    with pytest.raises(
        ModelingError,
        match=r"Feature and mask row identifiers differ;.*missing_from_mask=.*orphan_mask_rows=",
    ):
        build_shared_model_dataset(
            prepared,
            mask,
            feature_recipe=feature_recipe(),
            recipe=model_recipe(timestamps),
        )


@pytest.mark.parametrize("duplicate_source", ["prepared_features", "included_rows"])
def test_duplicate_row_identifiers_are_rejected(duplicate_source: str) -> None:
    prepared = prepared_frame(periods=8)
    timestamps = pd.DatetimeIndex(prepared[PERIOD_START_UTC])
    mask = included_frame(timestamps)
    if duplicate_source == "prepared_features":
        prepared.loc[7, PERIOD_START_UTC] = timestamps[0]
    else:
        mask.loc[7, PERIOD_START_UTC] = timestamps[0]

    with pytest.raises(ModelingError, match=rf"{duplicate_source}.*must be unique"):
        build_shared_model_dataset(
            prepared,
            mask,
            feature_recipe=feature_recipe(),
            recipe=model_recipe(timestamps),
        )


@pytest.mark.parametrize("naive_source", ["prepared_features", "included_rows"])
def test_row_identifier_must_be_timezone_aware(naive_source: str) -> None:
    prepared = prepared_frame(periods=8)
    timestamps = pd.DatetimeIndex(prepared[PERIOD_START_UTC])
    mask = included_frame(timestamps)
    if naive_source == "prepared_features":
        prepared[PERIOD_START_UTC] = timestamps.tz_localize(None)
    else:
        mask[PERIOD_START_UTC] = timestamps.tz_localize(None)

    with pytest.raises(ModelingError, match=rf"{naive_source}.*must be timezone-aware"):
        build_shared_model_dataset(
            prepared,
            mask,
            feature_recipe=feature_recipe(),
            recipe=model_recipe(timestamps),
        )


@pytest.mark.parametrize(
    "included_values",
    [
        [1] * 8,
        pd.Series([True, True, True, None, True, True, True, True], dtype="boolean"),
    ],
)
def test_included_mask_must_be_complete_and_boolean(included_values: Sequence[object]) -> None:
    prepared = prepared_frame(periods=8)
    timestamps = pd.DatetimeIndex(prepared[PERIOD_START_UTC])
    mask = included_frame(timestamps, included_values)

    with pytest.raises(ModelingError, match="must be a complete Boolean mask"):
        build_shared_model_dataset(
            prepared,
            mask,
            feature_recipe=feature_recipe(),
            recipe=model_recipe(timestamps),
        )


@pytest.mark.parametrize(
    ("column", "values"),
    [
        ("x_1", ["10"] * 8),
        ("energy_mwh", [True] * 8),
        ("x_1", [complex(index, 1.0) for index in range(8)]),
    ],
)
def test_selected_modeling_columns_must_be_numeric_non_boolean(
    column: str, values: list[object]
) -> None:
    prepared = prepared_frame(periods=8)
    timestamps = pd.DatetimeIndex(prepared[PERIOD_START_UTC])
    prepared[column] = values

    with pytest.raises(
        ModelingError,
        match=rf"column '{column}' must be numeric, real-valued, and non-Boolean",
    ):
        build_shared_model_dataset(
            prepared,
            included_frame(timestamps),
            feature_recipe=feature_recipe(),
            recipe=model_recipe(timestamps),
        )


def test_nonfinite_selected_values_are_rejected_only_when_included() -> None:
    prepared = prepared_frame(periods=8)
    timestamps = pd.DatetimeIndex(prepared[PERIOD_START_UTC])
    prepared.loc[1, "x_1"] = np.inf

    with pytest.raises(ModelingError, match="contains non-finite included values"):
        build_shared_model_dataset(
            prepared,
            included_frame(timestamps),
            feature_recipe=feature_recipe(),
            recipe=model_recipe(timestamps),
        )

    flags = [True] * 8
    flags[1] = False
    dataset = build_shared_model_dataset(
        prepared,
        included_frame(timestamps, flags),
        feature_recipe=feature_recipe(),
        recipe=model_recipe(timestamps),
    )
    assert dataset.audit.feature_002_included_count == 7


def test_common_complete_case_mask_and_row_count_audit_use_y_and_every_selected_x() -> None:
    prepared = prepared_frame(periods=12)
    timestamps = pd.DatetimeIndex(prepared[PERIOD_START_UTC])
    prepared.loc[2, "energy_mwh"] = np.nan
    prepared.loc[3, "x_1"] = np.nan
    prepared.loc[7, "x_2"] = np.nan
    prepared.loc[4, "ignored"] = np.nan
    flags = [True] * 12
    flags[1] = False
    flags[8] = False
    recipe = model_recipe(
        timestamps,
        terms=["x_1", "x_2"],
        split={"kind": "cutoff", "cutoff_utc": timestamps[7].isoformat()},
    )

    dataset = build_shared_model_dataset(
        prepared,
        included_frame(timestamps, flags),
        feature_recipe=feature_recipe(),
        recipe=recipe,
    )

    assert dataset.row_mask["complete_case"].tolist() == [
        True,
        True,
        False,
        False,
        True,
        True,
        True,
        False,
        True,
        True,
        True,
        True,
    ]
    assert dataset.train_timestamps.tolist() == timestamps[[0, 4, 5, 6]].tolist()
    assert dataset.validation_timestamps.tolist() == timestamps[[9, 10, 11]].tolist()
    assert dataset.audit.model_dump() == {
        "input_row_count": 12,
        "feature_002_included_count": 10,
        "complete_case_excluded_from_included_count": 3,
        "shared_complete_case_count": 7,
        "outside_split_count": 0,
        "train_row_count": 4,
        "validation_row_count": 3,
        "common_complete_case_columns": ["energy_mwh", "x_1", "x_2"],
        "common_complete_case": True,
        "row_identifier": PERIOD_START_UTC,
        "split_boundary_semantics": ("inclusive start, exclusive end; cutoff uses train < cutoff"),
    }
    assert dataset.row_mask.loc[4, "complete_case"]
    assert not dataset.row_mask.loc[8, "shared_complete_case"]


def test_cutoff_puts_the_boundary_and_all_later_rows_in_validation() -> None:
    prepared = prepared_frame(periods=8)
    timestamps = pd.DatetimeIndex(prepared[PERIOD_START_UTC])
    cutoff = timestamps[4]

    dataset = build_shared_model_dataset(
        prepared,
        included_frame(timestamps),
        feature_recipe=feature_recipe(),
        recipe=model_recipe(
            timestamps,
            split={"kind": "cutoff", "cutoff_utc": cutoff.isoformat()},
        ),
    )

    assert dataset.train_timestamps.tolist() == timestamps[:4].tolist()
    assert dataset.validation_timestamps.tolist() == timestamps[4:].tolist()
    assert dataset.row_mask["split"].tolist() == [
        "train",
        "train",
        "train",
        "train",
        "validation",
        "validation",
        "validation",
        "validation",
    ]


def test_explicit_ranges_keep_gap_and_boundary_rows_visible_as_outside_split() -> None:
    prepared = prepared_frame(periods=12)
    timestamps = pd.DatetimeIndex(prepared[PERIOD_START_UTC])
    split = {
        "kind": "explicit_ranges",
        "train_start_utc": timestamps[1].isoformat(),
        "train_end_utc": timestamps[5].isoformat(),
        "validation_start_utc": timestamps[7].isoformat(),
        "validation_end_utc": timestamps[11].isoformat(),
    }

    dataset = build_shared_model_dataset(
        prepared,
        included_frame(timestamps),
        feature_recipe=feature_recipe(),
        recipe=model_recipe(timestamps, split=split),
    )

    assert dataset.train_timestamps.tolist() == timestamps[1:5].tolist()
    assert dataset.validation_timestamps.tolist() == timestamps[7:11].tolist()
    assert dataset.audit.outside_split_count == 4
    assert dataset.row_mask.loc[[0, 5, 6, 11], "split"].tolist() == [OUTSIDE_SPLIT] * 4
    assert not dataset.row_mask.loc[[0, 5, 6, 11], "selected_for_model"].any()


def test_rows_excluded_by_feature_mask_remain_distinct_from_complete_case_failures() -> None:
    prepared = prepared_frame(periods=10)
    timestamps = pd.DatetimeIndex(prepared[PERIOD_START_UTC])
    prepared.loc[1, "x_1"] = np.nan
    prepared.loc[8, "x_1"] = np.nan
    flags = [True] * 10
    flags[1] = False
    flags[2] = False

    dataset = build_shared_model_dataset(
        prepared,
        included_frame(timestamps, flags),
        feature_recipe=feature_recipe(),
        recipe=model_recipe(timestamps),
    )

    assert dataset.audit.input_row_count == 10
    assert dataset.audit.feature_002_included_count == 8
    assert dataset.audit.complete_case_excluded_from_included_count == 1
    assert dataset.audit.shared_complete_case_count == 7
    assert dataset.row_mask.loc[1, "split"] == NOT_ELIGIBLE
    assert dataset.row_mask.loc[2, "complete_case"]
    assert dataset.row_mask.loc[8, "split"] == NOT_ELIGIBLE


def test_model_term_lineage_recursively_expands_to_distinct_raw_sources() -> None:
    features = [
        {
            "name": "sum_ab",
            "operation": "add",
            "inputs": ["raw_a", "raw_b"],
            "unit_label": "unit",
            "rationale": "Combine two process contributions",
            "order": 0,
        },
        {
            "name": "scaled_sum",
            "operation": "multiply",
            "inputs": ["sum_ab", "scale"],
            "unit_label": "unit",
            "rationale": "Represent the scaled process contribution",
            "order": 1,
        },
        {
            "name": "normalized",
            "operation": "divide",
            "inputs": ["scaled_sum", "raw_b"],
            "unit_label": "unit",
            "rationale": "Normalize by the second source",
            "order": 2,
        },
    ]

    lineage = build_lineage(
        ["normalized", "direct_process", "sum_ab"],
        feature_recipe(features=features),
    )

    assert lineage.model_term_count == 3
    assert lineage.distinct_raw_source_count == 4
    assert lineage.distinct_raw_source_columns == ["raw_a", "raw_b", "scale", "direct_process"]
    assert lineage.terms[0].raw_source_columns == ["raw_a", "raw_b", "scale"]
    assert lineage.terms[1].derived is False
    assert lineage.terms[1].raw_source_columns == ["direct_process"]
    assert lineage.terms[2].operation == "add"
    assert "Open decision OD-003" in lineage.composite_counting_status


def test_prepared_rows_must_be_chronological_before_split() -> None:
    prepared = prepared_frame(periods=8)
    timestamps = pd.DatetimeIndex(prepared[PERIOD_START_UTC])
    prepared = prepared.iloc[[0, 2, 1, 3, 4, 5, 6, 7]].reset_index(drop=True)

    with pytest.raises(ModelingError, match="must be ordered chronologically"):
        build_shared_model_dataset(
            prepared,
            included_frame(timestamps),
            feature_recipe=feature_recipe(),
            recipe=model_recipe(timestamps),
        )
