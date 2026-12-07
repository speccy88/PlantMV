# ruff: noqa: RUF001
"""User-visible group drafts in the analysis workspace."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.workbench import (
    load_observation_groups,
    observation_source_key,
    save_source_snapshot,
)


def _widget(widgets, label):
    return next(widget for widget in widgets if widget.label == label)


def _name(app):
    return _widget(app.text_input, "Nom du nouveau groupe")


def _select_points(app, rows):
    states = app._tree.get_widget_states()
    states.widgets.add(
        id=app.get("plotly_chart")[0].proto.id,
        string_value=json.dumps(
            {
                "selection": {
                    "points": [{"customdata": [row]} for row in rows],
                    "box": [{"x": [], "y": []}],
                }
            }
        ),
    )
    app._run(states)
    assert not app.exception, [error.value for error in app.exception]


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    data = pd.DataFrame(
        {
            "Time": pd.date_range("2025-02-01", periods=6, freq="h"),
            "Vapeur": [8, 12, 5, 14, 11, 2],
            "Air": [7, 3, 11, 4, 8, 6],
            "Oxygène": [1.1, 1.5, 2.0, 1.6, 1.9, 2.3],
        }
    )
    book = BytesIO()
    with pd.ExcelWriter(book, engine="openpyxl") as writer:
        data.to_excel(writer, sheet_name="Data", index=False)
        data.assign(Air=data.Air + 2).to_excel(writer, sheet_name="Four 2", index=False)
    source = save_source_snapshot(tmp_path, "Mesures.xlsx", book.getvalue())
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=40).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    assert not app.exception and not app.error
    return app, source


def test_draft_survives_selection_and_switch_to_sheet_without_group_editor(workspace):
    app, _ = workspace
    _name(app).set_value("Vapeur stable").run()
    _select_points(app, [0, 1])
    assert _name(app).value == "Vapeur stable"
    _select_points(app, [2])
    assert _name(app).value == "Vapeur stable"
    _widget(app.button, "Nouvelle feuille").click().run()
    _widget(app.text_input, "Nom de la feuille").set_value("Table des mesures")
    _widget(app.selectbox, "Type de feuille").set_value("data")
    _widget(app.button, "Créer la feuille").click().run()
    assert not app.exception
    assert all(field.label != "Nom du nouveau groupe" for field in app.text_input)
    _widget(app.selectbox, "Feuille active").set_value("main").run()
    assert _name(app).value == "Vapeur stable"


def test_drafts_are_isolated_by_analysis_and_source_sheet(workspace):
    app, _ = workspace
    _name(app).set_value("Régime principal").run()
    _widget(app.text_input, "Nom de l’analyse").set_value("Comparaison")
    _widget(app.button, "Créer l’analyse").click().run()
    assert _name(app).value == ""
    _name(app).set_value("Régime secondaire").run()
    _widget(app.selectbox, "Feuille XLSX").set_value("Four 2").run()
    assert _name(app).value == ""
    _name(app).set_value("Autre four").run()
    _widget(app.selectbox, "Feuille XLSX").set_value("Data").run()
    assert _name(app).value == "Régime secondaire"
    next(b for b in app.button if b.label.startswith("**Analyse principale**")).click().run()
    assert _name(app).value == "Régime principal"


def test_duplicate_keeps_draft_and_success_clears_it_with_current_selection(workspace, tmp_path):
    app, source = workspace
    _select_points(app, [0])
    _name(app).set_value("Débit nominal")
    _widget(app.button, "Enregistrer le groupe").click().run()
    assert not app.exception and not app.error
    assert _name(app).value == ""
    _name(app).set_value("DÉBIT NOMINAL").run()
    _select_points(app, [2, 4])
    _widget(app.button, "Enregistrer le groupe").click().run()
    assert any("nom différent" in error.value for error in app.error)
    assert _name(app).value == "DÉBIT NOMINAL"
    key = observation_source_key(source, "Data", None)
    assert [(g.name, g.rows) for g in load_observation_groups(tmp_path, key).groups] == [
        ("Débit nominal", [0])
    ]
    _name(app).set_value("Autre régime")
    _widget(app.button, "Enregistrer le groupe").click().run()
    assert not app.exception and not app.error
    assert _name(app).value == ""
    assert {g.name: g.rows for g in load_observation_groups(tmp_path, key).groups} == {
        "Débit nominal": [0],
        "Autre régime": [2, 4],
    }
    assert any("Autre régime" in message.value for message in app.success)


def test_returning_to_a_source_file_restores_its_draft(workspace, tmp_path):
    app, workbook = workspace
    _name(app).set_value("Régime du classeur").run()
    second = save_source_snapshot(tmp_path, "second.csv", b"Air,Eau\n1,3\n2,1\n3,2\n")
    app.run()
    _widget(app.selectbox, "Source du projet").set_value(str(second)).run()
    assert _name(app).value == ""
    _name(app).set_value("Régime du CSV").run()
    _widget(app.selectbox, "Source du projet").set_value(str(workbook)).run()
    assert _name(app).value == "Régime du classeur"
