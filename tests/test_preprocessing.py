import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.exploration import ObservationGroups
from plant_energy_modeler.exploration_transforms import (
    FillMissing,
    TimeShift,
    course_calculations,
    lag_correlations,
)
from plant_energy_modeler.live_preparation import live_preparation_reader
from plant_energy_modeler.preprocessing import (
    ExponentialSmooth,
    FixedLimits,
    RollingSmooth,
    SelectionTrim,
    preparation_signature,
    prepare_exploration,
)


def test_trim_limits_and_ewma_keep_original_row_identity_and_missing_values() -> None:
    raw = pd.DataFrame(
        {
            "Time": pd.date_range("2015-06-01", periods=8, freq="h"),
            "AIC_oxygene": [1.0, 0.8, 1.2, 1.3, 1.1, np.nan, 1.1, 0.75],
            "vapeur": [10, 20, 30, 400, np.nan, 90, 110, 900],
        }
    )
    result = prepare_exploration(
        raw,
        [
            SelectionTrim(rows=[6], reason="Observation sélectionnée"),
            FixedLimits(variable="AIC_oxygene", lower=0.8, upper=1.2, reason="Plage étudiée"),
            ExponentialSmooth(variable="vapeur", time_column="Time", window=2, alpha=0.25),
        ],
    )
    assert result.rows.tolist() == [0, 1, 2, 4, 5]
    assert result.audit["Lignes après"].tolist() == [7, 5, 5]
    np.testing.assert_allclose(
        result.frame.iloc[result.rows]["vapeur"], [10, 12.5, 22.5, np.nan, 90]
    )
    np.testing.assert_allclose(raw["vapeur"], [10, 20, 30, 400, np.nan, 90, 110, 900])


def test_course_formulas_keep_source_rows_and_handle_zero_and_missing() -> None:
    raw = pd.DataFrame(
        {
            "FIC_vapeur": [10.0, 14.0, np.nan],
            "FIC_LiqueurNoire": [4, 0, 2],
            "FIC_air1": [8, 1, 0],
            "Débit HP": [21, 20, 19],
            "Débit MP": [6, 5, 4],
            "Débit BP": [10, 11, 12],
        },
        index=[11, 12, 17],
    )
    formulas = course_calculations(raw.columns)
    assert [step.name for step in formulas] == ["Efficacité", "Ratio air 1", "Écart"]
    steps = [*formulas, FixedLimits(variable="Écart", lower=4, reason="Bilan étudié")]
    prepared = prepare_exploration(raw, steps)
    np.testing.assert_allclose(prepared.frame["Efficacité"], [150, np.nan, np.nan])
    np.testing.assert_allclose(prepared.frame["Ratio air 1"], [120, np.nan, 0])
    np.testing.assert_allclose(prepared.frame["Écart"], [5, 4, 3])
    assert prepared.rows.tolist() == [0, 1]
    assert "Écart" not in raw
    with pytest.raises(ConfigurationError, match="nouveau nom"):
        prepare_exploration(raw, [formulas[0], formulas[0]])
    assert (
        ObservationGroups.model_validate_json(
            ObservationGroups(steps=steps).model_dump_json()
        ).steps
        == steps
    )


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("linear", [40.0, 20.0, 28.0, np.nan, np.nan, 99.0]),
        ("previous", [40.0, 20.0, 20.0, np.nan, 40.0, 99.0]),
    ],
)
def test_explicit_gap_fill_respects_real_time_limit_and_trimmed_rows(method, expected) -> None:
    raw = pd.DataFrame(
        {
            "Time": pd.to_datetime(
                [
                    "2020-01-01 00:20",
                    "2020-01-01 00:00",
                    "2020-01-01 00:08",
                    "2019-12-31 22:00",
                    "2020-01-01 00:25",
                    "2020-01-01 00:05",
                ]
            ),
            "v": [40, 20, np.nan, np.nan, np.nan, 99],
        }
    )
    prepared = prepare_exploration(
        raw,
        [
            SelectionTrim(rows=[5], reason="Mesure hors service"),
            FillMissing(variable="v", time_column="Time", method=method, max_gap_minutes=20),
        ],
    )
    np.testing.assert_allclose(prepared.frame["v"], expected)
    assert list(prepared.rows) == list(range(5))
    assert raw["v"].isna().sum() == 3


def test_time_shifts_and_lag_correlations_use_exact_dates() -> None:
    base = pd.Timestamp("2020-01-01")
    raw = pd.DataFrame(
        {
            "Time": [base + pd.Timedelta(n, unit="min") for n in [20, 0, 10, 30, 50, 60]],
            "réponse": [6, np.nan, 2, 9, 13, 7],
            "entrée": [9, 2, 6, 12, 7, 41],
        }
    )
    shifted = prepare_exploration(
        raw, [TimeShift(variable="entrée", time_column="Time", name="retard", minutes=10)]
    )
    np.testing.assert_allclose(shifted.frame["retard"], [6, np.nan, 2, 9, np.nan, 7])
    result = lag_correlations(raw, shifted.rows, "Time", "réponse", "entrée", [-10, 0, 10])
    assert result.iloc[-1]["Paires"] == 4
    assert result.iloc[-1]["r de Pearson"] == pytest.approx(1.0)
    with pytest.raises(ConfigurationError, match="même horodatage"):
        lag_correlations(raw, pd.Index([0, 0, 1]), "Time", "réponse", "entrée", [10])


def test_value_only_trims_keep_other_measurements_and_original_source() -> None:
    raw = pd.DataFrame({"a": [5, 2, 9, np.nan], "b": [1, 2, 3, 4]})
    prepared = prepare_exploration(
        raw,
        [
            SelectionTrim(variable="a", rows=[0], reason="Calibration"),
            FixedLimits(variable="a", upper=5, values_only=True, reason="Valeur hors gamme"),
        ],
    )
    assert prepared.rows.tolist() == [0, 1, 2, 3]
    np.testing.assert_allclose(prepared.frame["a"], [np.nan, 2, np.nan, np.nan])
    np.testing.assert_allclose(prepared.frame["b"], raw["b"])
    np.testing.assert_allclose(raw["a"], [5, 2, 9, np.nan])


@pytest.mark.parametrize(
    ("method", "label", "expected"),
    [
        ("mean", "Moyenne mobile", [1030 / 3, 10, 15, 1060 / 3, 5000, 370, np.nan]),
        ("median", "Médiane mobile", [20, 10, 15, 40, 5000, 70, np.nan]),
    ],
)
def test_rolling_smooth_uses_past_retained_rows_and_restarts_after_nonfinite(
    method, label, expected
):
    start = pd.Timestamp("2024-02-01")
    hours = [2, 0, 1, 3, 4, 5, 6, 7, 7, 8, 9, 10, 100, np.nan]
    raw = pd.DataFrame(
        {
            "Time": start + pd.to_timedelta(hours, unit="h"),
            "Débit": [1000, 10, 20, 40, 5000, 70, np.nan, 18, 24, 182, np.inf, 16, 60, 999],
        },
        index=[8, 6, 1, 6, 12, 2, 3, 4, 4, 9, 18, 19, 20, 21],
    )
    original = raw.copy()
    step = RollingSmooth(variable="Débit", time_column="Time", window=3, method=method)
    steps = [SelectionTrim(rows=[4], reason="Arrêt"), step]
    result = prepare_exploration(raw, steps)
    np.testing.assert_allclose(
        result.frame["Débit"],
        [*expected, 18, 21, 224 / 3 if method == "mean" else 24, np.nan, 16, 38, np.nan],
    )
    assert result.rows.tolist() == [i for i in range(len(raw)) if i != 4]
    assert result.audit["Opération"].iloc[-1] == f"{label} · Débit"
    assert "3 observations sur Time" in result.audit["Paramètres et motif"].iloc[-1]
    assert result.audit["Observations retirées"].tolist() == [1, 0]
    pd.testing.assert_frame_equal(raw, original)
    saved = ObservationGroups(steps=steps)
    assert ObservationGroups.model_validate_json(saved.model_dump_json()) == saved


@pytest.mark.parametrize("method", ["mean", "median"])
def test_rolling_window_one_keeps_finite_values_and_window_must_be_positive(method):
    raw = pd.DataFrame({"Time": pd.date_range("2024-01-01", periods=3), "v": [4, -np.inf, -3]})
    step = RollingSmooth(variable="v", time_column="Time", method=method, window=1)
    np.testing.assert_allclose(prepare_exploration(raw, [step]).frame["v"], [4, np.nan, -3])
    with pytest.raises(ValidationError):
        RollingSmooth(variable="v", time_column="Time", method=method, window=0)
    with pytest.raises(ConfigurationError, match="Aucune observation datée"):
        prepare_exploration(raw.assign(Time=pd.NaT), [step])


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (RollingSmooth(method="mean", variable="v", time_column="Time", window=3), [11, 12, 17]),
        (RollingSmooth(method="median", variable="v", time_column="Time", window=3), [11, 12, 13]),
        (ExponentialSmooth(variable="v", time_column="Time", window=3, alpha=0.5), [11, 12, 19.5]),
    ],
)
def test_live_smoothing_restarts_at_first_available_measure_and_skips_snapshot_exclusions(
    step, expected
):
    clock = pd.date_range("2024-03-01", periods=5, freq="h")
    source = pd.DataFrame({"Time": clock[:3], "v": [500, 11, 700]})
    fresh = pd.DataFrame({"Time": clock[1:], "v": [11, 700, 13, 27]})
    trim = SelectionTrim(rows=[2], reason="Entretien")
    actual = live_preparation_reader(lambda: fresh, source, [trim, step])()
    np.testing.assert_allclose(actual.v, expected)
    assert actual.Time.tolist() == list(clock[[1, 3, 4]])


def test_existing_ewma_recipe_keeps_its_exact_signature_and_finite_window_result():
    serialized = '{"kind":"ewma","variable":"v","time_column":"Time","window":3,"alpha":0.125}'
    settings = ObservationGroups.model_validate_json('{"steps":[' + serialized + "]}")
    assert preparation_signature(settings.steps) == (serialized,)
    frame = pd.DataFrame(
        {"Time": pd.date_range("2025-01-01", periods=7), "v": [8, 24, 16, 48, np.nan, 1, 5]}
    )
    assert preparation_signature(
        [RollingSmooth(variable="v", time_column="Time", method="mean")]
    ) != preparation_signature([RollingSmooth(variable="v", time_column="Time", method="median")])
    # At the fourth observation the recurrence starts at 24, the oldest value still in the window.
    expected = [8, 10, 10.75, 26.125, np.nan, 1, 1.5]
    np.testing.assert_array_equal(prepare_exploration(frame, settings.steps).frame["v"], expected)


def test_wide_window_uses_elapsed_time_order_across_the_repeated_fall_hour():
    values = [30.0, 40.0, 10.0]
    # Local 01:10 with the later offset occurs after local 01:50 with the earlier offset.
    source = pd.DataFrame(
        {
            "Time": [
                "2025-11-02T01:10:00-05:00",
                "2025-11-02T02:00:00-05:00",
                "2025-11-02T01:50:00-04:00",
            ],
            "x": values,
        }
    )
    total = RollingSmooth(variable="x", time_column="Time", method="mean", window=50)
    np.testing.assert_allclose(prepare_exploration(source, [total]).frame.x, [20, 80 / 3, 10])
    identity = ExponentialSmooth(variable="x", time_column="Time", window=50, alpha=1)
    np.testing.assert_array_equal(prepare_exploration(source, [identity]).frame.x, values)
