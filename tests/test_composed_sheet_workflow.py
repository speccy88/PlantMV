"""Exercise chart composition, per-copy display settings, and navigation on reopening."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.analysis_catalog import analysis_observation_key, create_analysis
from plant_energy_modeler.analysis_sheets import create_sheet
from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups
from plant_energy_modeler.sheet_layout import SheetBlock, SheetLayout, load_layout, save_layout
from plant_energy_modeler.workbench import (
    load_observation_groups,
    observation_source_key,
    save_observation_groups,
    save_source_snapshot,
)


def _project(root):
    row = np.arange(30.0)
    source = save_source_snapshot(
        root,
        "mesures.csv",
        pd.DataFrame(
            {
                "Time": pd.date_range("2025-01-01", periods=len(row), freq="h"),
                "Débit": row + 0.3 * np.sin(row),
                "Pression": 100.0 + np.cos(row),
                "Puissance": 3.0 * row + np.sin(row * 0.7),
            }
        )
        .to_csv(index=False)
        .encode(),
    )
    analysis = create_analysis(root, "Fonctionnement du procédé", source=source)
    workspace = analysis.workspace_root(root)
    source_key = analysis_observation_key(analysis, observation_source_key(source, None, None))
    groups = ObservationGroups(
        groups=[
            ObservationGroup(name="Marche", rows=[0, 1, 2], color="#167059"),
            ObservationGroup(name="Arrêt", rows=[5, 6], color="#b33a3a"),
        ]
    )
    save_observation_groups(workspace, source_key, groups)
    return workspace, source_key, groups


def _launch():
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=40).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    _clean(app)
    return app


def _clean(app):
    assert not app.exception, [error.value for error in app.exception]
    assert not app.error, [error.value for error in app.error]


def _graphs(app):
    return [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]


def _widget(widgets, label):
    return next(widget for widget in widgets if widget.label == label)


def _new_blank(app):
    _widget(app.button, "Nouvelle feuille").click().run()
    _widget(app.text_input, "Nom de la feuille").set_value("Comparaison des régimes")
    _widget(app.button, "Créer la feuille").click().run()
    _clean(app)
    assert not _graphs(app)
    return _widget(app.selectbox, "Feuille active").value


def _check(app, label, value=True):
    _widget(app.checkbox, label).set_value(value)


def _click(app, label):
    _widget(app.button, label).click().run()
    _clean(app)


def _projection_traces(figure):
    return {trace["name"]: trace for trace in figure["data"] if trace.get("customdata") is not None}


def test_main_sheet_catalog_is_visible_and_only_displayed_items_can_be_edited(
    tmp_path, monkeypatch
):
    from sheet_help_content import PANEL_SECTIONS

    _project(tmp_path)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = _launch()
    assert not _graphs(app)
    assert not any(item.label in PANEL_SECTIONS for item in app.expander)
    assert all(
        any(item.value == f"**{section}**" for item in app.markdown) for section in PANEL_SECTIONS
    )
    first, second = "Tableau des données", "Statistiques de toutes les variables"
    _check(app, first)
    _check(app, second)
    _click(app, "Appliquer à la feuille")
    assert len(_widget(app.selectbox, "Élément à modifier").options) == 2
    _check(app, first, False)
    _click(app, "Appliquer à la feuille")
    assert _widget(app.selectbox, "Élément à modifier").options == [f"1. {second}"]
    _check(app, second, False)
    _click(app, "Appliquer à la feuille")
    assert not any(item.label == "Élément à modifier" for item in app.selectbox)
    _check(app, first)
    _click(app, "Appliquer à la feuille")
    assert _widget(app.selectbox, "Élément à modifier").options == [f"1. {first}"]


def test_build_hide_and_reorder_score_panels_with_independent_group_settings(tmp_path, monkeypatch):
    workspace, source_key, groups = _project(tmp_path)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = _launch()
    sheet = _new_blank(app)
    _check(app, "Tableau des données")
    _check(app, "Projection des observations (scores)")
    _check(app, "Tous les groupes de l'analyse", False)
    _widget(app.multiselect, "Groupes à afficher").set_value(["Marche"])
    _click(app, "Appliquer à la feuille")
    [figure] = _graphs(app)
    assert set(_projection_traces(figure)) == {"Marche"}
    assert _projection_traces(figure)["Marche"]["marker"]["color"] == "#167059"

    data, first = load_layout(workspace, sheet).blocks
    _widget(app.selectbox, "Élément à modifier").set_value(first.id).run()
    _widget(app.text_input, "Titre dans la feuille").set_value("Scores selon la pression")
    _widget(app.radio, "Coloration").set_value("value")
    _widget(app.selectbox, "Variable de coloration de la projection").set_value("Pression")
    _check(app, "Tous les groupes de l'analyse")
    _check(app, "Placer à côté de l'élément précédent")
    _click(app, "Dupliquer")
    original, copy = _graphs(app)
    assert original == figure
    assert "coloraxis" in copy["layout"]
    assert {"Arrêt", "Marche"} <= set(_projection_traces(copy))
    assert copy["layout"]["coloraxis"]["colorbar"]["title"]["text"] == "Pression"

    _, _, second = load_layout(workspace, sheet).blocks
    assert first.id != second.id
    assert _widget(app.selectbox, "Élément à modifier").value == second.id
    _widget(app.selectbox, "Élément à modifier").set_value(data.id).run()
    _click(app, "Descendre")
    _click(app, "Descendre")
    rows = load_layout(workspace, sheet).rows()
    assert [[block.id for block in row] for row in rows] == [[first.id, second.id], [data.id]]
    _check(app, first.title, False)
    _click(app, "Appliquer à la feuille")
    assert _graphs(app) == [copy]

    reopened = _launch()
    assert _widget(reopened.selectbox, "Feuille active").value == sheet
    assert _graphs(reopened) == [copy]
    _check(reopened, first.title)
    _click(reopened, "Appliquer à la feuille")
    assert _graphs(reopened) == [original, copy]
    paired = [
        column
        for column in reopened.columns
        if column.get("plotly_chart")
        and any(h.value in {first.title, second.title} for h in column.subheader)
    ]
    assert [column.get("plotly_chart")[0].proto.id for column in paired] == [
        chart.proto.id for chart in reopened.get("plotly_chart")
    ]
    outline = next(
        item.proto.body
        for item in reopened.sidebar.get("html")
        if "Dans cette feuille" in item.proto.body
    )
    assert outline.index(first.id) < outline.index(second.id) < outline.index(data.id)
    assert load_observation_groups(workspace, source_key) == groups

    # AppTest sends the browser's Plotly payload to the second score widget.
    states = reopened._tree.get_widget_states()
    states.widgets.add(
        id=reopened.get("plotly_chart")[1].proto.id,
        string_value=json.dumps(
            {
                "selection": {
                    "points": [{"customdata": [9]}, {"customdata": [12]}],
                    "lasso": [{"x": [], "y": []}],
                }
            }
        ),
    )
    reopened._run(states)
    _widget(reopened.text_input, "Nom du nouveau groupe").set_value("Écart de pression")
    _click(reopened, "Enregistrer le groupe")
    first_graph, second_graph = _graphs(reopened)
    assert set(_projection_traces(first_graph)) == {"Marche"}
    assert "Écart de pression" in _projection_traces(second_graph)
    table = next(table.value for table in reopened.dataframe if "Groupe" in table.value)
    assert table.index[table["Groupe"].eq("Écart de pression")].tolist() == [9, 12]
    assert load_observation_groups(workspace, source_key).groups[-1].rows == [9, 12]


def test_duplicate_loadings_keep_separate_manual_zoom_after_reopening(tmp_path, monkeypatch):
    workspace, _, _ = _project(tmp_path)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    sheet = create_sheet(workspace, "Comparaison des échelles", "custom")
    layout = SheetLayout(blocks=[SheetBlock(kind="pca_loadings", title="Vue générale")])
    save_layout(workspace, sheet.id, layout)
    app = _launch()
    _widget(app.number_input, "CP1 minimum").set_value(0.30).run()
    _widget(app.number_input, "CP1 maximum").set_value(0.35).run()
    _click(app, "Dupliquer")
    assert [g["layout"]["xaxis"]["range"] for g in _graphs(app)] == [[0.30, 0.35]] * 2
    [w for w in app.number_input if w.label == "CP1 minimum"][1].set_value(0.31).run()
    _clean(app)

    reopened = _launch()
    original, copy = _graphs(reopened)
    assert original["layout"]["xaxis"]["range"] == [0.30, 0.35]
    assert copy["layout"]["xaxis"]["range"] == [0.31, 0.35]
    assert original["layout"]["yaxis"].get("range") == copy["layout"]["yaxis"].get("range")


def test_individual_indicators_share_the_model_and_keep_their_own_scale(tmp_path, monkeypatch):
    workspace, source_key, _ = _project(tmp_path)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    sheet = create_sheet(workspace, "Diagnostic des écarts", "custom")
    layout = SheetLayout(
        blocks=[
            SheetBlock(kind="pca_t2", title="Distance T²"),
            SheetBlock(kind="pca_spe", title="Écart de reconstruction", beside_previous=True),
        ]
    )
    save_layout(workspace, sheet.id, layout)
    app = _launch()
    t2, spe = _graphs(app)
    assert [fig["layout"]["yaxis"]["title"]["text"] for fig in (t2, spe)] == ["T²", "SPE"]
    assert all(fig["layout"]["shapes"][0]["y0"] > 0 for fig in (t2, spe))
    _click(app, "Sélectionner le maximum de SPE")
    assert len(app.session_state[f"observation_selection_{source_key}"]) == 1
    [widget for widget in app.toggle if widget.label == "Diviser par le seuil"][1].set_value(
        True
    ).run()
    _clean(app)
    reopened = _launch()
    restored_t2, restored_spe = _graphs(reopened)
    assert restored_t2["layout"]["yaxis"] == t2["layout"]["yaxis"]
    assert restored_spe["layout"]["yaxis"]["title"]["text"] == "SPE / seuil"
    assert restored_spe["layout"]["shapes"][0]["y0"] == 1.0

    # Changing the model thresholds from the T² panel also updates the SPE panel.
    _widget(
        reopened.selectbox, "Seuil de comparaison avec les observations de référence"
    ).set_value("Seuil numérique manuel").run()
    _widget(reopened.number_input, "Seuil manuel de SPE").set_value(0.0)
    _click(reopened, "Appliquer les seuils")
    spe_scale = [w for w in reopened.toggle if w.label == "Diviser par le seuil"][1]
    assert spe_scale.disabled and not spe_scale.value
    after = _graphs(reopened)[1]
    assert after["layout"]["yaxis"]["title"]["text"] == "SPE"
    assert after["layout"]["shapes"][0]["y0"] == 0.0
