"""Reference windows and validation isolation for fault alarms and logistic predictions."""

import json

import numpy as np
import pandas as pd
import pytest

from examples.essais_procede import example_frame
from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.trial_events import EventRecipe, forecast_events, validate_alarms


def alarm_recipe() -> EventRecipe:
    return EventRecipe(
        campaign="campagne",
        event="panne",
        alarm="alarme",
        cadence_minutes=15,
        horizon_steps=2,
        definition="Début de défaut confirmé en inspection",
    )


def test_twenty_alarms_one_event_and_missed_fault() -> None:
    df = example_frame().iloc[:24].copy()
    df["alarme"] = 0
    df["panne"] = 0
    df.loc[:19, "alarme"] = 1
    df.loc[[20, 23], "panne"] = 1
    result = validate_alarms(df, alarm_recipe().model_copy(update={"horizon_steps": 20}))
    counts = result.tables["Épisodes et événements"].iloc[0]
    assert len(result.tables["Épisodes"]) == 1
    assert counts["Détections"] == counts["Manqués"] == 1 and counts.Rappel == 0.5
    assert counts["Heures couvertes"] == 1.0


def test_repeated_warnings_and_unknown_windows() -> None:
    df = example_frame().iloc[:20].copy()
    df["alarme"] = 0
    df["panne"] = 0.0
    df.loc[[0, 2, 5, 12, 18], "alarme"] = 1
    df.loc[[4, 14], "panne"] = 1
    df.loc[13, "panne"] = np.nan
    result = validate_alarms(df, alarm_recipe().model_copy(update={"horizon_steps": 4}))
    assert result.tables["Épisodes"].Classe.to_list() == [
        "Détection",
        "Répétition",
        "Fausse alarme",
        "Censuré",
        "Censuré",
    ]
    assert result.tables["Événements"].Classe.to_list() == ["Détecté", "Censuré"]
    counts = result.tables["Épisodes et événements"].iloc[0]
    assert counts["Précision"] == pytest.approx(1 / 3)
    assert counts["Fausses alarmes/h"] == pytest.approx(1 / (11 * 0.25))


def test_gap_campaign_and_duplicate_timestamp() -> None:
    df = example_frame().iloc[:48].copy()
    df["alarme"] = 1
    df["panne"] = 0
    df.loc[[6, 24], "panne"] = 1
    df = df.drop(index=5)
    result = validate_alarms(df, alarm_recipe())
    assert result.tables["Événements"].Classe.eq("Censuré").all()
    assert len(result.tables["Épisodes"]) == 3
    with pytest.raises(ConfigurationError, match="uniques"):
        validate_alarms(pd.concat([df, df]), alarm_recipe())
    df.loc[3, "panne"] = 2
    with pytest.raises(ConfigurationError, match="0, 1"):
        validate_alarms(df, alarm_recipe())


def test_logistic_cutoff_horizon_and_no_validation_fit() -> None:
    df = example_frame()
    spec = alarm_recipe().model_copy(
        update={
            "alarm": None,
            "predictors": ("vibration",),
            "cutoff": df.period_start_utc.iloc[1152],
            "threshold": 0.15,
        }
    )
    result = forecast_events(df, spec)
    later = df.copy()
    later.loc[1152:, "panne"] = 0
    later.loc[1152:, "vibration"] += 3
    updated = forecast_events(later, spec)
    pd.testing.assert_frame_equal(result.tables["Coefficients"], updated.tables["Coefficients"])
    assert result.tables["Fenêtres par période"]["Fenêtres"].tolist() == [48 * 22, 16 * 22]
    assert result.tables["Fenêtres par période"]["Horizons inconnus"].tolist() == [96, 32]
    assert result.tables["Prévisions en validation"].iloc[0]["Brier"] == pytest.approx(
        0.083319, abs=1e-6
    )
    assert len(result.tables["Prévisions détaillées"]) == 352
    json.dumps(updated.export(), allow_nan=False)
    with pytest.raises(ConfigurationError, match="sépare"):
        forecast_events(df, spec.model_copy(update={"cutoff": df.period_start_utc.iloc[1153]}))
    with pytest.raises(ConfigurationError, match="distinctes"):
        forecast_events(df, spec.model_copy(update={"predictors": ("panne",)}))
    df.loc[0, "vibration"] = np.nan
    df.loc[10, "panne"] = np.nan
    miss = forecast_events(df, spec)
    assert miss.tables["Fenêtres par période"]["Fenêtres"].iloc[0] == 48 * 22 - 4
