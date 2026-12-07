import numpy as np
import pandas as pd
import pytest

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.exploration import ObservationGroups
from plant_energy_modeler.exploration_transforms import (
    FillMissing,
    TimeShift,
    course_calculations,
    lag_correlations,
)
from plant_energy_modeler.preprocessing import (
    ExponentialSmooth,
    FixedLimits,
    SelectionTrim,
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
