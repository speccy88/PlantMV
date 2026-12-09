# ruff: noqa: RUF001
"""Integration coverage of work sheets inside a named analysis and project."""

from __future__ import annotations

import base64
import json
from datetime import datetime
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest


def _widget(widgets, label):
    return next(item for item in widgets if item.label == label)


def _clean(app):
    assert not app.exception, [error.value for error in app.exception]
    assert not app.error, [error.value for error in app.error]


def _create_project(name):
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=40).run()
    app.button(key="create_project_button").click().run()
    app.text_input(key="new_project_name").set_value(name)
    app.button(key="confirm_create_project").click().run()
    _clean(app)
    return app


def _reopen_project(name):
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=40).run()
    app.button(key="open_project_button").click().run()
    app.selectbox(key="project_to_open").set_value(name)
    app.button(key="confirm_open_project").click().run()
    _clean(app)
    return app


def _new_analysis(app, name):
    _widget(app.text_input, "Nom de l’analyse").set_value(name)
    _widget(app.button, "Créer l’analyse").click().run()
    _clean(app)


def _new_sheet(app, name, kind):
    _widget(app.button, "Nouvelle feuille").click().run()
    _widget(app.text_input, "Nom de la feuille").set_value(name)
    _widget(app.selectbox, "Type de feuille").set_value(kind)
    _widget(app.button, "Créer la feuille").click().run()
    _clean(app)
    selector = _widget(app.selectbox, "Feuille active")
    assert name in selector.options
    return selector.value


def _switch_sheet(app, sheet_id):
    _widget(app.selectbox, "Feuille active").set_value(sheet_id).run()
    _clean(app)


def _stats_table(app):
    return next(item.value for item in app.dataframe if "Compte" in item.value.columns)


def _select_two_observations(app):
    # AppTest exposes the Plotly chart as a protobuf; use the browser's selection payload.
    states = app._tree.get_widget_states()
    states.widgets.add(
        id=app.get("plotly_chart")[0].proto.id,
        string_value=json.dumps(
            {
                "selection": {
                    "points": [{"customdata": [2]}, {"customdata": [3]}],
                    "box": [{"x": [], "y": []}],
                }
            }
        ),
    )
    app._run(states)
    _widget(app.text_input, "Nom du nouveau groupe").set_value("Régime haut")
    _widget(app.button, "Enregistrer le groupe").click().run()
    _clean(app)


def test_named_sheets_share_observations_and_restore_distinct_presentations(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("PLANTMV_PROJECT_PATH", raising=False)
    monkeypatch.setenv("PLANTMV_PROJECTS_DIR", str(tmp_path))
    app = _create_project("Chaudière")
    frame = pd.DataFrame(
        {
            "Time": pd.date_range("2025-03-01", periods=7, freq="h"),
            "Vapeur": [2, 6, 10, 8, 3, 5, 4],
            "Air": [12, 21, 18, 26, 19, 15, 13],
            "Oxygène": [1.1, 1.05, 0.98, 1.09, 1.2, 1.1, 1.07],
        }
    )
    app.file_uploader(key="source_upload").upload(
        "mesures.parquet", frame.to_parquet(index=False), "application/octet-stream"
    ).run()
    app.button(key="save_source_button").click().run()
    app.selectbox(key="pca_source").select_index(0).run()
    _new_analysis(app, "Opération")
    detail = _new_sheet(app, "Sonde vapeur", "detail")
    _widget(app.multiselect, "Variables à tracer").set_value(["Vapeur"]).run()
    _widget(app.datetime_input, "Début").set_value(datetime(2025, 3, 1, 1)).run()
    _widget(app.datetime_input, "Fin").set_value(datetime(2025, 3, 1, 4)).run()
    _widget(app.number_input, "Nombre de classes").set_value(19).run()
    _select_two_observations(app)

    overlay = _new_sheet(app, "Débits comparés", "overlay")
    _widget(app.multiselect, "Variables à tracer").set_value(["Air", "Oxygène"]).run()
    _widget(app.datetime_input, "Début").set_value(datetime(2025, 3, 1, 2)).run()
    _widget(app.datetime_input, "Fin").set_value(datetime(2025, 3, 1, 5)).run()
    assert _widget(app.number_input, "Nombre de classes").value == 10

    scores = _new_sheet(app, "Scores du lot", "pca")
    groups = json.loads(app.get("plotly_chart")[0].proto.spec)["data"]
    grouped_scores = next(trace for trace in groups if trace["name"] == "Régime haut")
    assert [label.split("<br>", 1)[0] for label in grouped_scores["text"]] == [
        "Observation 3",
        "Observation 4",
    ]

    total = _new_sheet(app, "Indicateurs globaux", "statistics")
    _widget(app.checkbox, "Écart-type").set_value(False).run()
    assert "Écart-type" not in _stats_table(app)
    grouped = _new_sheet(app, "Comparaison des régimes", "group_statistics")
    _widget(app.checkbox, "Variance").set_value(False).run()
    table = _stats_table(app)
    assert "Écart-type" in table and "Variance" not in table
    regime = table.loc[table["Groupe"].eq("Régime haut")].set_index("Nom")
    assert regime["Compte"].to_dict() == {"Vapeur": 2, "Air": 2, "Oxygène": 2}
    assert regime.loc["Vapeur", "Moyenne"] == 9
    assert regime.loc["Air", "Moyenne"] == 22

    _new_analysis(app, "Témoin")
    assert _widget(app.selectbox, "Feuille active").options == ["Feuille principale"]
    _new_sheet(app, "Données du témoin", "data")
    assert "Régime haut" not in _widget(app.multiselect, "Groupes masqués").options

    reopened = _reopen_project("Chaudière")
    next(
        button for button in reopened.button if button.label.startswith("**Opération**")
    ).click().run()
    assert _widget(reopened.selectbox, "Feuille active").value == grouped
    assert "Variance" not in _stats_table(reopened) and "Écart-type" in _stats_table(reopened)
    _switch_sheet(reopened, total)
    assert "Variance" in _stats_table(reopened) and "Écart-type" not in _stats_table(reopened)
    assert "Groupe" not in _stats_table(reopened)
    _switch_sheet(reopened, detail)
    assert _widget(reopened.radio, "Présentation").value == "Vue détaillée"
    assert _widget(reopened.multiselect, "Variables à tracer").value == ["Vapeur"]
    assert _widget(reopened.datetime_input, "Début").value == datetime(2025, 3, 1, 1)
    assert _widget(reopened.datetime_input, "Fin").value == datetime(2025, 3, 1, 4)
    assert _widget(reopened.number_input, "Nombre de classes").value == 19
    traces = json.loads(reopened.get("plotly_chart")[0].proto.spec)["data"]
    points = next(trace for trace in traces if trace["name"] == "Régime haut")
    assert pd.to_datetime(points["x"]).tolist() == [
        datetime(2025, 3, 1, 2),
        datetime(2025, 3, 1, 3),
    ]
    _switch_sheet(reopened, overlay)
    assert _widget(reopened.radio, "Présentation").value.startswith("Superposer")
    assert _widget(reopened.multiselect, "Variables à tracer").value == ["Air", "Oxygène"]
    assert _widget(reopened.datetime_input, "Début").value == datetime(2025, 3, 1, 2)
    assert _widget(reopened.datetime_input, "Fin").value == datetime(2025, 3, 1, 5)
    assert _widget(reopened.number_input, "Nombre de classes").value == 10
    _switch_sheet(reopened, scores)
    assert any(h.value == "Projection des observations (scores)" for h in reopened.subheader)


def _point_rows(app):
    traces = json.loads(app.get("plotly_chart")[0].proto.spec)["data"]
    by_group = {}
    for trace in traces:
        data = trace.get("customdata")
        if trace["type"] not in {"scatter", "scattergl"} or data is None:
            continue
        if isinstance(data, dict):
            shape = tuple(int(n) for n in data["shape"].split(","))
            data = np.frombuffer(base64.b64decode(data["bdata"]), dtype=data["dtype"]).reshape(
                shape
            )
        by_group.setdefault(trace["name"], set()).update(int(row[0]) for row in data)
    return by_group


def test_undated_excel_sheets_share_filtered_rows_and_groups_after_reopening(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("PLANTMV_PROJECT_PATH", raising=False)
    monkeypatch.setenv("PLANTMV_PROJECTS_DIR", str(tmp_path))
    app = _create_project("Lots")
    frame = pd.DataFrame(
        {
            "Lot": [f"L{i}" for i in range(1, 9)],
            "X": [1, 2, 3, 4, 5, np.nan, 7, 8],
            "Y": [11, 12, 13, 14, 15, 16, np.nan, 18],
            "Groupe": ["A", "B"] * 4,
        }
    )
    workbook = BytesIO()
    frame.to_excel(workbook, index=False, sheet_name="Mesures")
    app.file_uploader(key="source_upload").upload(
        "lots.xlsx",
        workbook.getvalue(),
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ).run()
    app.button(key="save_source_button").click().run()
    app.selectbox(key="pca_source").select_index(0).run()
    _new_analysis(app, "Qualité des lots")
    scatter = _new_sheet(app, "X et Y", "scatter")
    _widget(app.multiselect, "Variables à filtrer par valeur").set_value(["X"]).run()
    _widget(app.number_input, "Minimum de X").set_value(2.0)
    _widget(app.number_input, "Maximum de X").set_value(7.0).run()
    _widget(app.selectbox, "Variable X").set_value("X").run()
    _widget(app.selectbox, "Variable Y").set_value("Y").run()
    _select_two_observations(app)

    def assert_plot_rows(current):
        by_group = _point_rows(current)
        assert set().union(*by_group.values()) == {1, 2, 3, 4}
        assert set().union(*(v for k, v in by_group.items() if "Régime haut" in k)) == {2, 3}

    assert_plot_rows(app)
    data = _new_sheet(app, "Observations du lot", "data")

    def assert_table(current):
        table = next(df.value for df in current.dataframe if "Groupe (analyse)" in df.value)
        assert table["Lot"].tolist() == ["L2", "L3", "L4", "L5", "L7"]
        assert table["Groupe"].tolist() == ["B", "A", "B", "A", "A"]
        assert table.loc[table["Groupe (analyse)"].eq("Régime haut"), "Lot"].tolist() == [
            "L3",
            "L4",
        ]
        assert table["Groupe (analyse)"].isna().sum() == 3

    assert_table(app)
    quartiles = _new_sheet(app, "Distribution de Y par régime", "quartiles")
    _widget(app.multiselect, "Variables des diagrammes de quartiles").set_value(["Y"]).run()
    _widget(app.checkbox, "Afficher toutes les observations").set_value(True).run()

    assert_plot_rows(app)
    reopened = _reopen_project("Lots")
    assert _widget(reopened.selectbox, "Feuille active").value == quartiles
    assert _widget(reopened.multiselect, "Variables des diagrammes de quartiles").value == ["Y"]
    assert _widget(reopened.checkbox, "Afficher toutes les observations").value
    assert_plot_rows(reopened)
    _switch_sheet(reopened, data)
    assert_table(reopened)
    _switch_sheet(reopened, scatter)
    assert_plot_rows(reopened)
