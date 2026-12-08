# ruff: noqa: RUF001
"""Configure the plots of a time-series grid through the worksheet and reopen it."""

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.analysis_catalog import analysis_observation_key, create_analysis
from plant_energy_modeler.analysis_sheets import create_sheet
from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups
from plant_energy_modeler.sheet_layout import SheetBlock, SheetLayout, save_layout
from plant_energy_modeler.workbench import (
    load_observation_groups,
    observation_source_key,
    save_observation_groups,
    save_source_snapshot,
)


def _project(root, *, composed):
    frame = pd.DataFrame(
        {
            "Time": pd.date_range("2025-03-01", periods=6, freq="h").take([0, 2, 1, 4, 3, 5]),
            "Débit": [90, 100, 96, 104, 110, 115],
            "Pression": [None, 2.3, 2.4, 2.6, 2.55, 2.7],
        }
    )
    source = save_source_snapshot(root, "mesures.csv", frame.to_csv(index=False).encode())
    analysis = create_analysis(root, "Production de vapeur", source=source)
    workspace = analysis.workspace_root(root)
    source_key = analysis_observation_key(analysis, observation_source_key(source, None, None))
    groups = ObservationGroups(
        groups=[ObservationGroup(name="Charge élevée", color="#c33a33", rows=[4, 5])]
    )
    save_observation_groups(workspace, source_key, groups)
    if composed:
        sheet = create_sheet(workspace, "Conduite", "custom")
        save_layout(
            workspace, sheet.id, SheetLayout(blocks=[SheetBlock(kind="grid", title="Mesures")])
        )
    else:
        create_sheet(workspace, "Conduite", "grid")
    return workspace, source_key


def _open():
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=40).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    _clean(app)
    return app


def _clean(app):
    assert not app.exception, [error.value for error in app.exception]
    assert not app.error, [error.value for error in app.error]


def _field(widgets, label):
    return next(field for field in widgets if field.label == label)


def _figures(app):
    _clean(app)
    return [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]


def _lines(figure):
    return {t["legendgroup"]: t for t in figure["data"] if t.get("mode") == "lines"}


def _rows(trace):
    data = trace["customdata"]
    if isinstance(data, dict):
        return np.frombuffer(base64.b64decode(data["bdata"]), dtype=data["dtype"]).tolist()
    return [point[0] for point in data]


def test_configure_overlay_scales_colors_visibility_and_reopen(tmp_path, monkeypatch):
    workspace, source = _project(tmp_path, composed=True)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = _open()
    _field(app.multiselect, "Variables à tracer").set_value(["Débit"]).run()
    _field(app.radio, "Organisation de la grille").set_value("Personnalisée").run()
    _field(app.radio, "Tracé").set_value("Courbes").run()
    _field(app.text_input, "Titre du graphique").set_value("Débit et pression").run()
    curves = _field(app.multiselect, "Courbes du graphique")
    assert set(curves.options) == {"Débit", "Pression"}
    curves.set_value(["Débit", "Pression"]).run()
    _field(app.selectbox, "Courbe à régler").set_value("Pression").run()
    _field(app.color_picker, "Couleur de Pression").set_value("#7235aa").run()

    _field(app.number_input, "Minimum Y commun").set_value(0.0)
    _field(app.number_input, "Maximum Y commun").set_value(130.0).run()
    (shared,) = _figures(app)
    assert shared["layout"]["yaxis"]["range"] == [0, 130]
    assert "yaxis2" not in shared["layout"]
    assert _lines(shared)["Pression"]["line"]["color"].lower() == "#7235aa"

    _field(app.radio, "Échelle Y").set_value("Un axe Y par variable").run()
    _field(app.number_input, "Minimum Y de Pression").set_value(1.0)
    _field(app.number_input, "Maximum Y de Pression").set_value(4.0).run()
    (separate,) = _figures(app)
    assert separate["layout"]["yaxis2"]["range"] == [1, 4]
    assert separate["layout"]["yaxis2"]["side"] == "right"
    assert _lines(separate)["Pression"]["yaxis"] == "y2"
    _field(app.radio, "Côté de l’axe de Pression").set_value("Gauche").run()
    (separate,) = _figures(app)
    assert separate["layout"]["yaxis2"]["side"] == "left"
    _field(app.button, "Minimum automatique").click().run()
    (separate,) = _figures(app)
    assert separate["layout"]["yaxis2"]["range"] == [None, 4.0]
    assert separate["layout"]["yaxis2"]["autorange"] == "min"
    assert _field(app.number_input, "Minimum Y de Pression").value is None
    assert _field(app.number_input, "Maximum Y de Pression").value == 4.0
    markers = [
        t
        for t in separate["data"]
        if t.get("customdata") is not None and t["legendgroup"] == "Pression"
    ]
    assert markers and all(t["marker"]["color"].lower() == "#7235aa" for t in markers)
    # Pressure starts with a missing observation. Sorting timestamps must preserve source row IDs.
    assert sorted(row for trace in markers for row in _rows(trace)) == [1, 2, 3, 4, 5]

    _field(app.button, "Ajouter un graphique").click().run()
    _field(app.text_input, "Titre du graphique").set_value("Pression seule").run()
    _field(app.multiselect, "Courbes du graphique").set_value(["Pression"]).run()
    original, single = _figures(app)
    assert len([col for col in app.columns if col.get("plotly_chart")]) == 2
    _field(app.radio, "Graphiques par rangée").set_value(1).run()
    assert _figures(app) == [original, single]
    assert not any(col.get("plotly_chart") for col in app.columns)
    assert _lines(original).keys() == {"Débit", "Pression"}
    assert _lines(single).keys() == {"Pression"}
    assert "yaxis2" not in single["layout"]
    assert _lines(single)["Pression"]["line"]["color"].lower() != "#7235aa"
    _field(app.checkbox, "Débit et pression").uncheck().run()
    assert _figures(app) == [single]

    restored = _open()
    assert _figures(restored) == [single]
    assert _field(restored.radio, "Graphiques par rangée").value == 1
    _field(restored.checkbox, "Débit et pression").check().run()
    shows_overlay, shows_single = _figures(restored)
    assert [shows_overlay, shows_single] == [original, single]
    assert shows_overlay["layout"]["yaxis2"]["range"] == [None, 4.0]
    assert shows_overlay["layout"]["yaxis2"]["autorange"] == "min"
    # Publish a selection from the overlaid chart and check the group contains the source rows.
    states = restored._tree.get_widget_states()
    states.widgets.add(
        id=restored.get("plotly_chart")[0].proto.id,
        string_value=json.dumps(
            {"selection": {"points": [{"customdata": [1]}, {"customdata": [3]}]}}
        ),
    )
    restored._run(states)
    _field(restored.text_input, "Nom du nouveau groupe").set_value("Régime choisi")
    _field(restored.button, "Enregistrer le groupe").click().run()
    _clean(restored)
    assert {g.name: g.rows for g in load_observation_groups(workspace, source).groups} == {
        "Charge élevée": [4, 5],
        "Régime choisi": [1, 3],
    }


def test_named_grid_keeps_single_curve_and_group_colors_when_switching_modes(tmp_path, monkeypatch):
    _project(tmp_path, composed=False)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = _open()
    assert _field(app.radio, "Organisation de la grille").value == "Automatique"
    _field(app.multiselect, "Variables à tracer").set_value(["Pression"]).run()
    _field(app.radio, "Organisation de la grille").set_value("Personnalisée").run()
    _field(app.radio, "Tracé").set_value("Courbes").run()
    _field(app.radio, "Coloration des points").set_value("Par groupe").run()
    _field(app.color_picker, "Couleur de Pression").set_value("#138482").run()
    (chart,) = _figures(app)
    assert _lines(chart)["Pression"]["line"]["color"].lower() == "#138482"
    assert any(t.get("marker", {}).get("color") == "#c33a33" for t in chart["data"])

    _field(app.checkbox, "Pression").uncheck().run()
    assert not _figures(app)
    _field(app.radio, "Organisation de la grille").set_value("Automatique").run()
    assert len(_figures(app)) == 1
    restored = _open()
    assert _field(restored.radio, "Organisation de la grille").value == "Automatique"
    _field(restored.radio, "Organisation de la grille").set_value("Personnalisée").run()
    assert not _figures(restored)
    _field(restored.checkbox, "Pression").check().run()
    assert _figures(restored) == [chart]


def test_duplicating_a_grid_panel_snapshots_its_chart_settings(tmp_path, monkeypatch):
    _project(tmp_path, composed=True)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = _open()
    _field(app.multiselect, "Variables à tracer").set_value(["Débit"]).run()
    _field(app.radio, "Organisation de la grille").set_value("Personnalisée").run()
    _field(app.radio, "Tracé").set_value("Courbes").run()
    _field(app.color_picker, "Couleur de Débit").set_value("#445588").run()
    _field(app.number_input, "Maximum Y commun").set_value(180.0).run()
    _field(app.button, "Dupliquer").click().run()

    def settings(current):
        return [
            (_lines(chart)["Débit"]["line"]["color"], chart["layout"]["yaxis"]["range"])
            for chart in _figures(current)
        ]

    assert settings(app) == [("#445588", [None, 180.0])] * 2
    second_color = [field for field in app.color_picker if field.label == "Couleur de Débit"][1]
    second_color.set_value("#a13108").run()
    second_limit = [field for field in app.number_input if field.label == "Maximum Y commun"][1]
    second_limit.set_value(160.0).run()
    expected = [("#445588", [None, 180.0]), ("#a13108", [None, 160.0])]
    assert settings(app) == expected
    assert settings(_open()) == expected
