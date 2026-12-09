# ruff: noqa: RUF001
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from worksheet_navigation import open_view

from plant_energy_modeler.analysis_catalog import (
    analysis_observation_key,
    get_active_analysis,
    legacy_analysis,
)
from plant_energy_modeler.display_filters import load_display_filters
from plant_energy_modeler.workbench import observation_source_key, save_source_snapshot


def _widget(widgets, label):
    return next(widget for widget in widgets if widget.label == label)


def _card(app, name):
    return next(button for button in app.button if button.label.startswith(f"**{name}**"))


def _open():
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    assert not app.exception, app.exception
    return app


def test_analysis_cards_restore_columns_filters_and_selective_display(tmp_path, monkeypatch):
    data = pd.DataFrame(
        {
            "Time": pd.date_range("2024-01-01", periods=6, freq="h"),
            "Vapeur": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "Air": [7.0, 5.0, 9.0, 10.0, 12.0, 11.0],
            "Oxygène": [1.2, 0.8, 0.6, 0.55, 0.7, 0.9],
        }
    )
    source = save_source_snapshot(tmp_path, "Mesures.parquet", data.to_parquet(index=False))
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = _open()
    assert "Basée sur le temps" in _card(app, "Analyse principale").label
    assert "3 variables" in _card(app, "Analyse principale").label
    assert not (tmp_path / "analyses" / "catalog.json").exists()
    _widget(app.text_input, "Nom de l’analyse").set_value("Fours")
    next(
        rad
        for rad in app.radio
        if "_new_" in (rad.key or "") and rad.label == "Variables disponibles"
    ).set_value("Choisir les variables").run()
    next(
        w for w in app.multiselect if "_new_" in (w.key or "") and w.label == "Variables à inclure"
    ).set_value(["Air", "Oxygène"])
    _widget(app.button, "Créer l’analyse").click().run()
    active = get_active_analysis(tmp_path)
    assert active.name == "Fours"
    assert _widget(app.text_input, "Nom de l’analyse").value == "Analyse 1"
    assert active.columns == ["Time", "Air", "Oxygène"]
    assert "Active" in _card(app, "Fours").label and "2 variables" in _card(app, "Fours").label
    open_view(app, "Tableau des données")
    _widget(app.multiselect, "Variables à filtrer par valeur").set_value(["Air"]).run()
    _widget(app.number_input, "Minimum de Air").set_value(9.0)
    _widget(app.button, "Sélectionner les observations visibles").click().run()
    _widget(app.checkbox, "Afficher uniquement la sélection").set_value(True).run()
    assert not app.exception and not app.error
    identity = analysis_observation_key(active, observation_source_key(source, None, None))
    stored = load_display_filters(active.workspace_root(tmp_path), identity)
    assert stored.ranges == {"Air": (9.0, None)}
    assert stored.selection == [2, 3, 4, 5] and stored.only_selected

    _card(app, "Analyse principale").click().run()
    assert "Active" in _card(app, "Analyse principale").label
    open_view(app, "Tableau des données")
    assert _widget(app.multiselect, "Variables à filtrer par valeur").value == []
    _widget(app.multiselect, "Variables à filtrer par valeur").set_value(["Vapeur"]).run()
    _widget(app.number_input, "Maximum de Vapeur").set_value(2.0).run()
    _card(app, "Fours").click().run()
    assert _widget(app.multiselect, "Variables à filtrer par valeur").value == ["Air"]
    assert _widget(app.number_input, "Minimum de Air").value == 9.0
    reopened = _open()
    assert "Active" in _card(reopened, "Fours").label
    assert _widget(reopened.checkbox, "Afficher uniquement la sélection").value
    assert _widget(reopened.number_input, "Minimum de Air").value == 9.0
    primary = legacy_analysis(tmp_path)
    assert load_display_filters(
        primary.workspace_root(tmp_path), observation_source_key(source, None, None)
    ).ranges == {"Vapeur": (None, 2.0)}
    assert not reopened.exception and not reopened.error


@pytest.mark.parametrize(
    "clock",
    [
        ["indisponible", "illisible", "sans date"],
        pd.Series([pd.NaT, pd.NaT, pd.NaT], dtype="datetime64[ns]"),
    ],
)
def test_undated_data_uses_observation_card(tmp_path, monkeypatch, clock):
    data = pd.DataFrame({"Time": clock, "x": [10, 12, 11], "y": [4, 3, 8]})
    save_source_snapshot(tmp_path, "Lot.parquet", data.to_parquet(index=False))
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = _open()
    assert "Basée sur les observations" in _card(app, "Analyse principale").label
    assert "3 variables" in _card(app, "Analyse principale").label
