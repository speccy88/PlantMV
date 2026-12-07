# ruff: noqa: RUF001
"""Round-trip observation and group selection between time plots and PCA sheets."""

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.analysis_catalog import analysis_observation_key, create_analysis
from plant_energy_modeler.analysis_sheets import create_sheet, open_sheet
from plant_energy_modeler.display_filters import update_display_filters
from plant_energy_modeler.exploration import ObservationGroups
from plant_energy_modeler.preprocessing import SelectionTrim
from plant_energy_modeler.workbench import (
    load_observation_groups,
    observation_source_key,
    save_observation_groups,
    save_source_snapshot,
)


def _widget(widgets, label):
    return next(w for w in widgets if w.label == label)


def _markers(app):
    figure = app.get("plotly_chart")[0]
    return [
        (i, trace)
        for i, trace in enumerate(json.loads(figure.proto.spec)["data"])
        if trace.get("customdata") is not None
    ]


def _list(array):
    if isinstance(array, dict):
        return np.frombuffer(base64.b64decode(array["bdata"]), dtype=array["dtype"]).tolist()
    return np.asarray(array).ravel().tolist()


def _points(app):
    result = {}
    for curve, trace in _markers(app):
        ids = _list(trace["customdata"])
        for index, source in enumerate(ids):
            result[source] = (curve, index, trace)
    return result


def _select(app, ids, *, tool, use_customdata):
    points = _points(app)
    items = []
    for row in ids:
        curve, pos, _ = points[row]
        entry = {"curve_number": curve, "point_number": pos}
        if use_customdata:
            entry["customdata"] = [row]
        items.append(entry)
    states = app._tree.get_widget_states()
    states.widgets.add(
        id=app.get("plotly_chart")[0].proto.id,
        string_value=json.dumps({"selection": {"points": items, tool: [{"x": [], "y": []}]}}),
    )
    app._run(states)
    assert not app.exception


def _save_group(app, name, color, symbol, size):
    _widget(app.text_input, "Nom du nouveau groupe").set_value(name)
    _widget(app.color_picker, "Couleur").set_value(color)
    _widget(app.selectbox, "Symbole").set_value(symbol)
    _widget(app.slider, "Taille du marqueur").set_value(size)
    _widget(app.button, "Enregistrer le groupe").click().run()
    assert not app.error and not app.exception


def _group(app, name, rows, color, symbol, size):
    traces = [trace for _, trace in _markers(app) if trace["name"] == name]
    assert {i for trace in traces for i in _list(trace["customdata"])} == set(rows)
    for trace in traces:
        style = trace["marker"]
        assert (style["color"], style["symbol"], style["size"]) == (color, symbol, size)


def test_filtered_time_and_pca_sheets_exchange_selections_and_group_styles(tmp_path, monkeypatch):
    row = np.arange(18)
    times = pd.Series(pd.Timestamp("2025-03-14") + pd.to_timedelta(row * 5 % 19, unit="h"))
    times[5] = times[2]
    times[8] = pd.NaT
    frame = pd.DataFrame(
        {"Time": times, "Vapeur": 60.0 + row, "Pression": np.sin(row), "FIC_air3": 100.0 + 3 * row}
    )
    frame.loc[7, "Pression"] = np.nan
    frame.loc[10, "FIC_air3"] = np.nan
    source = save_source_snapshot(tmp_path, "Débits.parquet", frame.to_parquet(index=False))
    analysis = create_analysis(tmp_path, "Débits", source=source)
    workspace = analysis.workspace_root(tmp_path)
    identity = analysis_observation_key(analysis, observation_source_key(source, None, None))
    save_observation_groups(
        workspace,
        identity,
        ObservationGroups(steps=[SelectionTrim(rows=[6], reason="Maintenance")]),
    )
    update_display_filters(
        workspace, identity, lambda f: f.model_copy(update={"ranges": {"Vapeur": (62.0, 76.0)}})
    )
    pca = create_sheet(workspace, "Scores des mesures", "pca")
    series = create_sheet(workspace, "Vapeur au cours du temps", "detail")
    diagnostics = create_sheet(workspace, "Scores de référence", "diagnostics")
    open_sheet(workspace, pca.id)
    legacy_display = (
        workspace / "exploration" / f"display-{pca.presentation_identity(identity)}.json"
    )
    legacy_display.write_text(json.dumps({"pca_color": "FIC_air3"}), encoding="utf-8")
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))

    def launch():
        app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=40
        ).run()
        app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
        assert not app.exception and not app.error
        return app

    app = launch()
    assert _widget(app.radio, "Couleur des observations").value == "Par valeur de variable"
    assert _widget(app.selectbox, "Variable de coloration").value == "FIC_air3"
    _widget(app.radio, "Données à afficher").set_value("Préparées").run()
    _widget(app.multiselect, "Variables de l’ACP").set_value(["Vapeur", "Pression"]).run()
    _widget(app.radio, "Couleur des observations").set_value("Par groupe").run()
    assert set(_points(app)) == set(range(2, 17)) - {6, 7}
    _select(app, [2, 8], tool="box", use_customdata=False)
    _save_group(app, "Régime A", "#12658f", "diamond", 11)
    _group(app, "Régime A", [2, 8], "#12658f", "diamond", 11)
    _widget(app.radio, "Couleur des observations").set_value("Par valeur de variable").run()
    _widget(app.selectbox, "Variable de coloration").set_value("FIC_air3").run()
    paired = _points(app)
    color_axis = json.loads(app.get("plotly_chart")[0].proto.spec)["layout"]["coloraxis"]
    assert (color_axis["cmin"], color_axis["cmax"]) == (100, 151)
    for i in (2, 8):
        _, pos, trace = paired[i]
        assert trace["name"] == "Régime A" and trace["marker"]["symbol"] == "diamond"
        assert trace["marker"]["size"] == 11
        assert _list(trace["marker"]["color"])[pos] == frame.at[i, "FIC_air3"]
    assert isinstance(paired[10][2]["marker"]["color"], str)
    _select(app, [2, 8], tool="box", use_customdata=True)

    _widget(app.selectbox, "Feuille active").set_value(series.id).run()
    _widget(app.radio, "Données à afficher").set_value("Préparées").run()
    _widget(app.selectbox, "Variable affichée").set_value("Vapeur").run()
    pairs = _points(app)
    assert set(pairs) == set(range(2, 17)) - {6, 8}
    _group(app, "Régime A", [2], "#12658f", "diamond", 11)
    assert pairs[2][1] in pairs[2][2]["selectedpoints"]
    assert pairs[2][2]["x"][pairs[2][1]] == pairs[5][2]["x"][pairs[5][1]]
    _select(app, [5, 7], tool="lasso", use_customdata=False)
    _save_group(app, "Régime B", "#996622", "square", 9)
    _select(app, [5, 7], tool="lasso", use_customdata=True)
    _widget(app.selectbox, "Feuille active").set_value(pca.id).run()
    _widget(app.radio, "Couleur des observations").set_value("Par groupe").run()
    _group(app, "Régime A", [2, 8], "#12658f", "diamond", 11)
    _group(app, "Régime B", [5], "#996622", "square", 9)
    pairs = _points(app)
    assert pairs[5][1] in pairs[5][2]["selectedpoints"]
    saved = load_observation_groups(workspace, identity)
    assert {g.name: g.rows for g in saved.groups} == {"Régime A": [2, 8], "Régime B": [5, 7]}

    _widget(app.selectbox, "Feuille active").set_value(diagnostics.id).run()
    _widget(app.radio, "Données à afficher").set_value("Préparées").run()
    _group(app, "Régime A", [2, 8], "#12658f", "diamond", 11)
    _group(app, "Régime B", [5], "#996622", "square", 9)
    _widget(app.multiselect, "Groupes masqués").set_value(["Régime A"]).run()
    assert not {2, 8}.intersection(_points(app))
    _widget(app.radio, "Couleur des observations").set_value("Par valeur de variable").run()
    _widget(app.selectbox, "Variable de coloration").set_value("Vapeur").run()
    assert not {2, 8}.intersection(_points(app))
    _, position, trace = _points(app)[5]
    assert _list(trace["marker"]["color"])[position] == 65
    assert trace["marker"]["symbol"] == "square" and trace["marker"]["size"] == 9
    reopened = launch()
    assert _widget(reopened.selectbox, "Feuille active").value == diagnostics.id
    assert _widget(reopened.radio, "Couleur des observations").value == "Par valeur de variable"
    assert _widget(reopened.selectbox, "Variable de coloration").value == "Vapeur"
    assert not {2, 8}.intersection(_points(reopened))
    _widget(reopened.selectbox, "Feuille active").set_value(pca.id).run()
    assert _widget(reopened.radio, "Couleur des observations").value == "Par groupe"
    _group(reopened, "Régime B", [5], "#996622", "square", 9)
    _widget(reopened.radio, "Couleur des observations").set_value("Par valeur de variable").run()
    assert _widget(reopened.selectbox, "Variable de coloration").value == "FIC_air3"
    assert not {2, 8}.intersection(_points(reopened))
    _widget(reopened.selectbox, "Feuille active").set_value(series.id).run()
    _group(reopened, "Régime B", [5, 7], "#996622", "square", 9)
    assert 2 not in _points(reopened)
