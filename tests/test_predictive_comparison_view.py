"""Chronological and tabular comparisons in the predictive process worksheet."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.analysis_catalog import create_analysis
from plant_energy_modeler.analysis_sheets import create_sheet
from plant_energy_modeler.workbench import save_source_snapshot

_APP = Path(__file__).parents[1] / "app.py"


def _field(controls, label):
    return next(control for control in controls if control.label == label)


def _open(tmp_path, monkeypatch, *, dated=True):
    i = np.arange(100)
    frame = pd.DataFrame({"X": i, "Y": 4 * i + 50})
    if dated:
        dates = pd.date_range("2025-01-01", periods=len(i), freq="h")
        frame.insert(1, "Date texte", dates.astype(str))
    source = save_source_snapshot(tmp_path, "test.parquet", frame.to_parquet(index=False))
    analysis = create_analysis(tmp_path, "Four", source=source)
    create_sheet(analysis.workspace_root(tmp_path), "Prédictions", "predictive")
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(str(_APP), default_timeout=35).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    assert not app.exception and not app.error
    return app


def _table(app, cols):
    return next(item.value for item in app.dataframe if set(cols) <= set(item.value.columns))


def test_compare_and_forecast_on_the_same_worksheet(tmp_path, monkeypatch):
    app = _open(tmp_path, monkeypatch)
    assert _field(app.selectbox, "Colonne de temps").options == ["Date texte"]
    _field(app.radio, "Objectif").set_value("Comparer les modèles").run()
    _field(app.button, "Comparer les estimations").click().run()
    assert not app.exception and not app.error
    scores = _table(app, ["Méthode", "Sortie", "RMSE"])
    assert set(scores["Méthode"]) == {"Régression linéaire (OLS)", "Régression Ridge"}
    assert set(scores["Observations"]) == {20}
    assert scores.loc[scores["Méthode"].str.contains("OLS"), "MAE"].item() < 1e-10
    _field(app.number_input, "Pénalité Ridge (alpha)").set_value(2.0).run()
    assert not any("Méthode" in element.value for element in app.dataframe)

    _field(app.selectbox, "Variable à prévoir").set_value("Y")
    _field(app.number_input, "Longueur du contexte (pas)").set_value(12)
    _field(app.text_input, "Horizons de prévision (pas)").set_value("1, 3")
    _field(app.button, "Évaluer les prévisions").click().run()
    assert not app.exception and not app.error
    metrics = _table(app, ["Horizon", "Origines", "MAE", "RMSE"])
    assert metrics["Origines"].tolist() == [18, 18]
    assert metrics["RMSE"].tolist() == [4.0, 12.0]
    assert metrics["Biais"].tolist() == [4.0, 12.0]
    _field(app.button, "Prévoir après la dernière observation").click().run()
    assert not app.exception and not app.error
    future = next(
        element.value
        for element in app.dataframe
        if {"Ligne origine", "Date cible", "Méthode"} <= set(element.value)
        and "Ligne cible" not in element.value
    )
    assert future["Prévu"].tolist() == [446.0, 446.0]
    assert future["Ligne origine"].tolist() == [99, 99]
    assert all(future["Date origine"] < future["Date cible"])
    _field(app.text_input, "Horizons de prévision (pas)").set_value("1, 5").run()
    assert not any("Horizon" in element.value for element in app.dataframe)


def test_chronos_weights_only_download_on_explicit_click(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(_APP.parent))
    import forecast_view
    from plant_energy_modeler.chronos_forecast import ChronosUnavailableError

    calls = []

    def loader(*, cache_dir, offline, seed):
        calls.append(offline)
        if offline and False not in calls:
            raise ChronosUnavailableError("Poids absents du cache local.")
        return lambda values, horizon: np.repeat(values[:, -1:], horizon, axis=1)

    monkeypatch.setattr(forecast_view, "load_chronos", loader)
    app = _open(tmp_path, monkeypatch)
    _field(app.multiselect, "Méthodes de prévision").set_value(
        ["Persistance", "Chronos T5 Tiny"]
    ).run()
    assert calls == []
    _field(app.button, "Évaluer les prévisions").click().run()
    assert calls == [True]
    assert not app.exception
    assert any("Poids absents" in w.value for w in app.warning)
    assert _table(app, ["Méthode", "RMSE"])["Méthode"].unique().tolist() == ["Persistance"]
    _field(app.button, "Télécharger Chronos depuis Hugging Face").click().run()
    assert calls == [True, False]
    _field(app.button, "Évaluer les prévisions").click().run()
    assert not app.exception and not app.error and not app.warning
    assert calls == [True, False]
    assert set(_table(app, ["Méthode", "RMSE"])["Méthode"]) == {"Persistance", "Chronos T5 Tiny"}
    _field(app.number_input, "Graine aléatoire").set_value(77).run()
    assert calls == [True, False]
    _field(app.button, "Évaluer les prévisions").click().run()
    assert calls == [True, False, True]
    assert not app.warning and not app.error and not app.exception


def test_undated_source_keeps_both_predictive_views_available(tmp_path, monkeypatch):
    app = _open(tmp_path, monkeypatch, dated=False)
    assert len(app.tabs) == 2
    assert _field(app.button, "Ajuster le modèle").disabled
    assert any("colonne de dates" in message.value for message in app.info)
    with pytest.raises(StopIteration):
        _field(app.selectbox, "Colonne de temps")
