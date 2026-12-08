import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from plant_energy_modeler.errors import ModelingError
from plant_energy_modeler.sensor_outages import OutageSettings, evaluate_outages


def fixture():
    t = np.arange(450)
    x = np.sin(t / 8)
    return pd.DataFrame(
        {
            "Heure": pd.date_range("2025-10-25", periods=len(t), freq="h", tz="America/Toronto"),
            "Charge": x,
            "Température": 4 * x + 18,
            "Alias": 4 * x + 18,
            "Ordre": t,
        }
    )


def config(**kwargs):
    return OutageSettings(
        **(
            {
                "time_column": "Heure",
                "target": "Température",
                "predictors": ["Charge"],
                "aliases": ["Alias"],
                "methods": ["ols", "ridge", "pls"],
                "durations": [1, 6, 24],
                "episodes": 4,
                "train_fraction": 0.6,
            }
            | kwargs
        )
    )


def test_outages_have_fixed_pre_failure_measurements_and_paired_dates():
    df = fixture()
    df.loc[325, "Charge"] = np.nan
    rows = pd.Index(np.delete(np.arange(len(df)), 350))
    fit = evaluate_outages(df, config(), source_rows=rows)
    obs = fit.observations
    assert obs["Méthode"].nunique() == 4
    assert obs["Horodatage"].dt.tz is not None
    assert not obs["Ligne source"].isin([325, 350]).any()
    assert fit.metrics.loc[fit.metrics["Méthode"].eq("OLS"), "RMSE"].max() < 1e-11
    hold = obs.loc[obs["Méthode"].str.startswith("Dernière")]
    for (_, first), group in hold.groupby(["Durée (pas)", "Début de panne"]):
        start = group["Ligne source"].iloc[0]
        assert first >= fit.cutoff
        assert group["Estimation"].eq(df.loc[start - 1, "Température"]).all()
        assert group["Horodatage"].diff().dropna().dt.total_seconds().eq(3600).all()
    paired = ["Durée (pas)", "Début de panne", "Ligne source"]
    assert obs.groupby(paired)["Méthode"].nunique().eq(4).all()
    for _, group in hold.groupby("Durée (pas)"):
        assert group["Ligne source"].is_unique
    assert fit.coverage["Coupures simulées"].gt(0).all()


def test_masked_truth_never_enters_a_model_or_the_hold_during_that_outage():
    data = fixture()
    cfg = config(durations=[24], episodes=1)
    original = evaluate_outages(data, cfg)
    rows = original.observations["Ligne source"].unique()
    data.loc[rows, "Température"] += 3000
    data.loc[rows, "Alias"] += 8000
    if rows[-1] + 1 < len(data):
        data.loc[rows[-1] + 1, "Température"] += 2000
    changed = evaluate_outages(data, cfg)
    pd.testing.assert_series_equal(
        changed.observations["Estimation"], original.observations["Estimation"]
    )
    assert changed.metrics.MAE.min() > 2900


def test_alias_validation_and_unavailable_outages():
    with pytest.raises(ValidationError):
        config(predictors=["Alias"])
    with pytest.raises(ModelingError, match="copies de la cible"):
        evaluate_outages(fixture(), config(aliases=[], predictors=["Alias"]))
    mixed = evaluate_outages(fixture(), config(durations=[1, 2000]))
    assert mixed.coverage["Coupures simulées"].tolist() == [4, 0]
    with pytest.raises(ModelingError, match="Aucune coupure"):
        evaluate_outages(fixture(), config(durations=[2000]))


def test_prepared_target_aliases_and_future_inputs_are_unavailable_through_derived_variables():
    from plant_energy_modeler.exploration_transforms import (
        CalculatedMeasurement,
        FillMissing,
        TimeShift,
    )
    from plant_energy_modeler.sensor_outages import unavailable_outage_inputs

    steps = [
        TimeShift(variable="Alias", time_column="date", name="retard", minutes=30),
        CalculatedMeasurement(name="ratio", operation="ratio", reference="retard", operands=["X"]),
        TimeShift(variable="X", time_column="date", name="future", minutes=-10),
        FillMissing(variable="Z", time_column="date", method="linear", max_gap_minutes=20),
        CalculatedMeasurement(
            name="somme_future", operation="difference", reference="X", operands=["Z"]
        ),
        TimeShift(variable="X", time_column="date", name="passé disponible", minutes=20),
    ]
    assert unavailable_outage_inputs(steps, ["Y", "Alias"]) == {
        "Y",
        "Alias",
        "retard",
        "ratio",
        "future",
        "Z",
        "somme_future",
    }
