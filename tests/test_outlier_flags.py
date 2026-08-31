import math

import numpy as np
import pytest

from plant_energy_modeler.errors import FeatureEngineeringError
from plant_energy_modeler.features import apply_outlier_flags
from plant_energy_modeler.filters import apply_filter_recipe
from plant_energy_modeler.recipes import FilterSetRecipe


def filter_recipe(
    flags: list[dict[str, object]], filters: list[dict[str, object]] | None = None
) -> FilterSetRecipe:
    return FilterSetRecipe.model_validate(
        {"project_name": "test", "flags": flags, "filters": filters or []}
    )


def flag(
    name: str,
    column: str,
    method: str,
    order: int = 0,
    **settings: object,
) -> dict[str, object]:
    return {
        "name": name,
        "column": column,
        "method": method,
        "rationale": "Candidate outlier review",
        "order": order,
        **settings,
    }


def test_iqr_preview_has_hand_calculated_fences_and_does_not_filter(
    prepared_frame_factory,
) -> None:
    frame = prepared_frame_factory(periods=5, x=[1.0, 2.0, 2.0, 3.0, 100.0])
    configured = filter_recipe([flag("x_iqr", "x", "iqr")])

    result = apply_outlier_flags(frame, configured)

    assert result.frame["x_iqr"].tolist() == [False, False, False, False, True]
    assert result.audits[0].thresholds == {
        "q1": 2.0,
        "q3": 3.0,
        "iqr": 1.0,
        "lower": 0.5,
        "upper": 4.5,
    }
    assert result.audits[0].flagged_timestamps == [frame.loc[4, "period_start_utc"].isoformat()]
    mask = apply_filter_recipe(result.frame, configured).included_rows
    assert mask["included"].all()


def test_sample_standard_deviation_uses_date_reference_and_evaluates_all_rows(
    prepared_frame_factory,
) -> None:
    frame = prepared_frame_factory(periods=5, x=[0.0, 1.0, 2.0, 3.0, 20.0])
    start = frame.loc[1, "period_start_utc"]
    end = frame.loc[4, "period_start_utc"]
    configured = filter_recipe(
        [
            flag(
                "x_std",
                "x",
                "standard_deviation",
                multiplier=1.0,
                tail="upper",
                reference={
                    "kind": "date_range",
                    "start_utc": start.isoformat(),
                    "end_utc": end.isoformat(),
                },
            )
        ]
    )

    result = apply_outlier_flags(frame, configured)
    audit = result.audits[0]

    assert audit.reference_row_count == 3
    assert audit.reference_nonmissing_count == 3
    assert audit.thresholds["mean"] == 2.0
    assert audit.thresholds["sample_standard_deviation"] == 1.0
    assert audit.thresholds["upper"] == 3.0
    assert result.frame["x_std"].tolist() == [False, False, False, False, True]
    assert "ddof=1" in audit.comparison


@pytest.mark.parametrize(
    ("tail", "expected"),
    [
        ("lower", [True, False, False, False, False]),
        ("upper", [False, False, False, False, True]),
        ("both", [True, False, False, False, True]),
    ],
)
def test_outlier_tails_and_missing_values(
    prepared_frame_factory, tail: str, expected: list[bool]
) -> None:
    frame = prepared_frame_factory(periods=5, x=[-10.0, 0.0, np.nan, 0.0, 10.0])
    configured = filter_recipe(
        [
            flag(
                "tail",
                "x",
                "standard_deviation",
                multiplier=1.0,
                tail=tail,
                reference={
                    "kind": "date_range",
                    "start_utc": frame.loc[1, "period_start_utc"].isoformat(),
                    "end_utc": frame.loc[4, "period_start_utc"].isoformat(),
                },
            )
        ]
    )
    result = apply_outlier_flags(frame, configured)
    assert result.frame["tail"].tolist() == expected
    assert result.frame.loc[2, "tail"] is np.False_


def test_inactive_flag_is_saved_as_skipped_false_preview(prepared_frame_factory) -> None:
    frame = prepared_frame_factory(periods=3, x=[1.0, 2.0, 100.0])
    result = apply_outlier_flags(
        frame,
        filter_recipe([flag("inactive", "x", "iqr", active=False)]),
    )
    assert not result.frame["inactive"].any()
    assert result.audits[0].active is False
    assert result.audits[0].thresholds == {}
    assert result.audits[0].comparison.startswith("inactive")


def test_zero_spread_is_explicit_and_stable(prepared_frame_factory) -> None:
    frame = prepared_frame_factory(periods=3, x=[2.0, 2.0, 2.0])
    result = apply_outlier_flags(frame, filter_recipe([flag("same", "x", "iqr")]))
    assert not result.frame["same"].any()
    assert len(result.warnings) == 1
    assert result.warnings[0].code == "zero_reference_spread"
    assert math.isclose(result.audits[0].thresholds["lower"], 2.0)


def test_empty_and_insufficient_reference_populations_fail(prepared_frame_factory) -> None:
    frame = prepared_frame_factory(periods=2, x=[np.nan, 1.0])
    empty = filter_recipe(
        [
            flag(
                "empty",
                "x",
                "iqr",
                reference={
                    "kind": "date_range",
                    "start_utc": "2030-01-01T00:00:00Z",
                },
            )
        ]
    )
    with pytest.raises(FeatureEngineeringError, match="no nonmissing reference"):
        apply_outlier_flags(frame, empty)

    insufficient = filter_recipe([flag("std", "x", "standard_deviation")])
    with pytest.raises(FeatureEngineeringError, match="at least two"):
        apply_outlier_flags(frame, insufficient)


def test_flag_name_collision_fails(prepared_frame_factory) -> None:
    frame = prepared_frame_factory(periods=2, x=[1.0, 2.0])
    with pytest.raises(FeatureEngineeringError, match="collides"):
        apply_outlier_flags(frame, filter_recipe([flag("x", "x", "iqr")]))
