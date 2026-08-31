import numpy as np
import pandas as pd
import pytest

from plant_energy_modeler.errors import FilterError
from plant_energy_modeler.filters import apply_filter_recipe
from plant_energy_modeler.recipes import FilterSetRecipe


def filter_definition(
    name: str, operation: str, order: int = 0, active: bool = True, **settings: object
) -> dict[str, object]:
    return {
        "name": name,
        "operation": operation,
        "order": order,
        "active": active,
        "reason": f"Engineering reason for {name}",
        **settings,
    }


def recipe(
    filters: list[dict[str, object]], flags: list[dict[str, object]] | None = None
) -> FilterSetRecipe:
    return FilterSetRecipe.model_validate(
        {"project_name": "test", "flags": flags or [], "filters": filters}
    )


def filter_frame(prepared_frame_factory) -> pd.DataFrame:
    return prepared_frame_factory(
        periods=6,
        production=[0.0, 10.0, 20.0, 30.0, 40.0, 50.0],
        quality=[np.nan, 1.0, 2.0, 3.0, 4.0, 5.0],
        flagged=[False, False, False, False, True, False],
    )


@pytest.mark.parametrize(
    ("definition_builder", "expected"),
    [
        (
            lambda frame: filter_definition(
                "date",
                "date_range",
                start_utc=frame.loc[1, "period_start_utc"].isoformat(),
                end_utc=frame.loc[5, "period_start_utc"].isoformat(),
            ),
            [False, True, True, True, True, False],
        ),
        (
            lambda frame: filter_definition("nonmissing", "require_nonmissing", column="quality"),
            [False, True, True, True, True, True],
        ),
        (
            lambda frame: filter_definition("minimum", "minimum", column="quality", threshold=2),
            [True, False, True, True, True, True],
        ),
        (
            lambda frame: filter_definition("maximum", "maximum", column="quality", threshold=4),
            [True, True, True, True, True, False],
        ),
        (
            lambda frame: filter_definition(
                "stops", "production_stop", column="production", threshold=20
            ),
            [False, False, True, True, True, True],
        ),
        (
            lambda frame: filter_definition("flagged", "exclude_flagged", flag_name="flagged"),
            [True, True, True, True, False, True],
        ),
        (
            lambda frame: filter_definition(
                "manual",
                "manual_exclusion",
                timestamps=[
                    frame.loc[3, "period_start_utc"].tz_convert("America/Toronto").isoformat()
                ],
            ),
            [True, True, True, False, True, True],
        ),
    ],
)
def test_all_seven_filters(
    prepared_frame_factory, definition_builder, expected: list[bool]
) -> None:
    frame = filter_frame(prepared_frame_factory)
    flags = None
    if definition_builder(frame)["operation"] == "exclude_flagged":
        flags = [
            {
                "name": "flagged",
                "column": "production",
                "method": "iqr",
                "rationale": "Already-previewed flag contract",
                "order": 0,
            }
        ]
    result = apply_filter_recipe(frame, recipe([definition_builder(frame)], flags))
    assert result.included_rows["included"].tolist() == expected
    audit = result.audits[0]
    assert audit.rows_before == 6
    assert audit.rows_after == sum(expected)
    assert audit.affected_row_count == 6 - sum(expected)
    assert audit.reference_population == "included_rows_before_filter"


def test_filter_order_changes_audit_attribution_not_final_intersection(
    prepared_frame_factory,
) -> None:
    frame = filter_frame(prepared_frame_factory)
    stop = filter_definition("stops", "production_stop", order=0, column="production", threshold=20)
    missing = filter_definition("missing", "require_nonmissing", order=1, column="quality")
    first = apply_filter_recipe(frame, recipe([stop, missing]))

    stop["order"] = 1
    missing["order"] = 0
    second = apply_filter_recipe(frame, recipe([stop, missing]))

    assert first.included_rows["included"].tolist() == second.included_rows["included"].tolist()
    assert first.audits[0].affected_row_count == 2
    assert first.audits[1].affected_row_count == 0
    assert second.audits[0].affected_row_count == 1
    assert second.audits[1].affected_row_count == 1
    assert first.included_rows.loc[0, "first_exclusion_filter"] == "stops"
    assert second.included_rows.loc[0, "first_exclusion_filter"] == "missing"


def test_disabled_filter_restores_rows_and_retains_audit(prepared_frame_factory) -> None:
    frame = filter_frame(prepared_frame_factory)
    active_definition = filter_definition(
        "stops", "production_stop", column="production", threshold=20
    )
    active = apply_filter_recipe(frame, recipe([active_definition]))
    active_definition["active"] = False
    inactive = apply_filter_recipe(frame, recipe([active_definition]))

    assert active.included_rows["included"].sum() == 4
    assert inactive.included_rows["included"].all()
    assert inactive.audits[0].active is False
    assert inactive.audits[0].rows_before == inactive.audits[0].rows_after == 6
    assert inactive.audits[0].affected_timestamps == []


def test_threshold_filters_preserve_missing_and_keep_equality(prepared_frame_factory) -> None:
    frame = filter_frame(prepared_frame_factory)
    result = apply_filter_recipe(
        frame,
        recipe([filter_definition("minimum", "minimum", column="quality", threshold=2)]),
    )
    assert result.included_rows.loc[0, "included"]
    assert result.included_rows.loc[2, "included"]


def test_manual_unknown_timestamp_fails(prepared_frame_factory) -> None:
    frame = filter_frame(prepared_frame_factory)
    configured = recipe(
        [
            filter_definition(
                "manual",
                "manual_exclusion",
                timestamps=["2030-01-01T00:00:00Z"],
            )
        ]
    )
    with pytest.raises(FilterError, match="absent from prepared data"):
        apply_filter_recipe(frame, configured)


def test_active_exclusion_cannot_reference_inactive_flag(prepared_frame_factory) -> None:
    frame = filter_frame(prepared_frame_factory)
    configured = recipe(
        [filter_definition("exclude", "exclude_flagged", flag_name="flagged")],
        flags=[
            {
                "name": "flagged",
                "column": "production",
                "method": "iqr",
                "rationale": "Disabled review",
                "order": 0,
                "active": False,
            }
        ],
    )
    with pytest.raises(FilterError, match="inactive flag"):
        apply_filter_recipe(frame, configured)


def test_filter_audit_uses_exact_newly_affected_timestamps(prepared_frame_factory) -> None:
    frame = filter_frame(prepared_frame_factory)
    configured = recipe(
        [
            filter_definition(
                "stops", "production_stop", order=0, column="production", threshold=20
            ),
            filter_definition("low_quality", "minimum", order=1, column="quality", threshold=3),
        ]
    )
    result = apply_filter_recipe(frame, configured)
    assert result.audits[0].affected_timestamps == [
        frame.loc[0, "period_start_utc"].isoformat(),
        frame.loc[1, "period_start_utc"].isoformat(),
    ]
    assert result.audits[1].affected_timestamps == [frame.loc[2, "period_start_utc"].isoformat()]
    assert result.included_rows["filter_000_newly_excluded"].sum() == 2
    assert result.included_rows["filter_001_newly_excluded"].sum() == 1
