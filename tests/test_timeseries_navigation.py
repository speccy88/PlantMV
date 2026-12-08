import base64
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups
from plant_energy_modeler.workbench import (
    observation_source_key,
    save_observation_groups,
    save_source_snapshot,
)


def _widget(widgets, label):
    return next(widget for widget in widgets if widget.label == label)


def _curves(app: AppTest):
    return [json.loads(item.proto.spec) for item in app.get("plotly_chart")]


def test_grid_paging_detail_and_return_share_range_styles_and_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = ["Zinc", "Énergie", *(f"Débit {n:02d}" for n in range(32, 0, -1))]
    frame = pd.DataFrame(
        {name: [1.0 * n, 1.5 * n, 2.0 * n] for n, name in enumerate(names, 1)},
        index=pd.date_range("2026-01-01", periods=3),
    ).rename_axis("Time")
    save_source_snapshot(tmp_path, "mesures.csv", frame.to_csv().encode())
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30
    ).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    app.radio(key="analysis_kind").set_value("Séries temporelles").run()
    assert _widget(app.multiselect, "Variables à tracer").value == names[:1]
    _widget(app.button, "Toutes les variables").click().run()
    assert _widget(app.multiselect, "Variables à tracer").value == names
    assert len(_curves(app)) == 6
    assert [g["data"][0]["name"] for g in _curves(app)] == names[:6]
    _widget(app.selectbox, "Tri de la grille").set_value("Ordre alphabétique").run()
    _widget(app.selectbox, "Page de la grille").set_value(2).run()
    page_names = sorted(names)[6:12]
    assert [g["data"][0]["name"] for g in _curves(app)] == page_names

    _widget(app.datetime_input, "Début").set_value(datetime(2026, 1, 2)).run()
    _widget(app.number_input, "Y minimum").set_value(-17.0).run()
    app.radio(key="series_mark").set_value("Courbes").run()
    original = _curves(app)[0]
    assert all(
        g["layout"]["xaxis"]["range"] == original["layout"]["xaxis"]["range"] for g in _curves(app)
    )
    assert len(original["data"][1]["customdata"]) > 0

    event = app._tree.get_widget_states()
    event.widgets.add(
        id=app.get("plotly_chart")[0].proto.id,
        string_value=json.dumps({"selection": {"points": [{"customdata": [1]}], "box": []}}),
    )
    app._run(event)
    assert all(trace["type"] == "scatter" for panel in _curves(app) for trace in panel["data"])
    assert _curves(app)[1]["data"][1]["selectedpoints"] == [0]

    _widget(app.button, "Ouvrir le détail").click().run()
    assert _widget(app.selectbox, "Variable affichée").value == page_names[0]
    assert app.radio(key="series_layout").value == "Vue détaillée"
    assert len(_curves(app)) == 1
    assert _widget(app.number_input, "Y minimum").value == -17.0
    assert _curves(app)[0]["layout"]["xaxis"]["range"] == original["layout"]["xaxis"]["range"]
    assert _curves(app)[0]["data"][1]["customdata"] == original["data"][1]["customdata"]
    assert _curves(app)[0]["data"][1]["selectedpoints"] == [0]
    _widget(app.selectbox, "Variable affichée").set_value(names[-1]).run()
    assert _widget(app.number_input, "Y minimum").value is None
    _widget(app.button, "Revenir à la grille").click().run()
    assert _widget(app.selectbox, "Page de la grille").value == 2
    assert _widget(app.selectbox, "Tri de la grille").value == "Ordre alphabétique"
    assert _widget(app.number_input, "Y minimum").value == -17.0
    _widget(app.selectbox, "Page de la grille").set_value(6).run()
    assert len(_curves(app)) == 4
    assert [g["data"][1]["name"] for g in _curves(app)][-2:] == ["Énergie", "Zinc"]
    _widget(app.selectbox, "Page de la grille").set_value(2).run()
    assert _widget(app.number_input, "Y minimum").value == -17.0
    assert _widget(app.multiselect, "Variables à tracer").value == names
    assert not app.exception and not app.error


def test_overlay_groups_each_variables_points_and_lines_under_one_legend_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    variables = [f"Mesure {i}" for i in range(1, 7)]
    frame = (
        pd.DataFrame(
            {name: [i + 0.1, None, i + 0.3, i + 0.4] for i, name in enumerate(variables)},
            index=pd.date_range("2026-02-01", periods=4),
        )
        .rename_axis("Time")
        .reset_index()
    )
    source = save_source_snapshot(tmp_path, "procédé.parquet", frame.to_parquet(index=False))
    key = observation_source_key(source, None, None)
    group = ObservationGroup(
        name="En charge", color="#7951aa", marker="diamond", size=12, rows=[0, 2]
    )
    save_observation_groups(tmp_path, key, ObservationGroups(groups=[group]))
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=25
    ).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    app.radio(key="analysis_kind").set_value("Séries temporelles").run()
    _widget(app.multiselect, "Variables à tracer").set_value(variables).run()
    app.radio(key="series_layout").set_value("Superposer les variables (axe Y commun)").run()
    (plot,) = _curves(app)
    entries = [trace for trace in plot["data"] if trace.get("showlegend")]
    assert [trace["name"] for trace in entries] == variables
    palette = {trace["legendgroup"]: trace["marker"]["color"] for trace in entries}
    assert len(set(palette.values())) == 6
    for trace in plot["data"]:
        expected = group.color if trace.get("meta") == group.name else palette[trace["legendgroup"]]
        assert trace["marker"]["color"] == expected
    assert plot["layout"]["legend"]["groupclick"] == "togglegroup"
    assert plot["layout"]["legend"]["y"] > 1
    assert not plot["layout"]["xaxis"].get("fixedrange")

    app.radio(key="series_mark").set_value("Courbes").run()
    _widget(app.radio, "Couleur des points").set_value("Par groupe").run()
    (plot,) = _curves(app)
    for variable in variables:
        traces = [trace for trace in plot["data"] if trace["legendgroup"] == variable]
        (line,) = [trace for trace in traces if trace["mode"] == "lines"]
        assert line["showlegend"] and line["name"] == variable and not line["connectgaps"]
        assert [trace for trace in traces if trace["showlegend"]] == [line]
        values = line["y"]
        if isinstance(values, dict):
            values = np.frombuffer(base64.b64decode(values["bdata"]), dtype=values["dtype"])
        assert pd.isna(values[1])
        (grouped,) = [trace for trace in traces if trace.get("meta") == "En charge"]
        assert grouped["marker"]["symbol"] == "diamond"
        assert grouped["marker"]["color"] == group.color
        assert grouped["marker"]["size"] == 12
        assert len(grouped["x"]) == 2
    _widget(app.radio, "Échelle Y").set_value("Un axe Y par variable").run()
    (plot,) = _curves(app)
    assert len({t["yaxis"] for t in plot["data"]}) == len(variables)
    for variable in variables:
        assert len({t["yaxis"] for t in plot["data"] if t["legendgroup"] == variable}) == 1
    assert not app.exception and not app.error


def _row_ids(trace) -> list[int]:
    data = trace["customdata"]
    if isinstance(data, dict):
        return np.frombuffer(base64.b64decode(data["bdata"]), dtype=data["dtype"]).tolist()
    return [entry[0] for entry in data]


def test_saved_group_styles_and_source_rows_in_all_time_series_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = pd.DataFrame(
        {
            "Time": pd.to_datetime(["2026-05-03", "2026-05-01", "2026-05-01", "2026-05-02", None]),
            "Vapeur": [55, 50, 52, 54, 60],
            "Air": [22.0, 23.0, np.nan, np.nan, 21.0],
        }
    )
    source = save_source_snapshot(tmp_path, "mesures.parquet", frame.to_parquet(index=False))
    key = observation_source_key(source, None, None)
    # Group and variable share a label. Air's only finite, dated values are both in the group.
    group = ObservationGroup(
        name="Vapeur", color="#d22f55", marker="square", size=15, rows=[0, 1, 4]
    )
    save_observation_groups(tmp_path, key, ObservationGroups(groups=[group]))
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=25
    ).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    app.radio(key="analysis_kind").set_value("Séries temporelles").run()
    _widget(app.multiselect, "Variables à tracer").set_value(["Vapeur", "Air"]).run()

    def check(traces, *, overlay=False):
        trace = next(
            t
            for t in traces
            if t.get("meta" if overlay else "name") == group.name
            and t.get("customdata") is not None
        )
        assert _row_ids(trace) == [1, 0]
        assert trace["marker"]["color"] == group.color
        assert trace["marker"]["symbol"] == group.marker
        assert trace["marker"]["size"] == group.size

    for style in ["Points", "Courbes"]:
        app.radio(key="series_mark").set_value(style).run()
        for graph in _curves(app):
            check(graph["data"])
        _widget(app.button, "Ouvrir le détail").click().run()
        for variable in ("Vapeur", "Air"):
            _widget(app.selectbox, "Variable affichée").set_value(variable).run()
            check(_curves(app)[0]["data"])
        _widget(app.button, "Revenir à la grille").click().run()

    app.radio(key="series_layout").set_value("Superposer les variables (axe Y commun)").run()
    for style in ["Points", "Courbes"]:
        app.radio(key="series_mark").set_value(style).run()
        for mode in ["Par groupe", "Par variable"]:
            _widget(app.radio, "Couleur des points").set_value(mode).run()
            (plot,) = _curves(app)
            assert [t["name"] for t in plot["data"] if t.get("showlegend")] == ["Vapeur", "Air"]
            for variable in ("Vapeur", "Air"):
                traces = [t for t in plot["data"] if t["legendgroup"] == variable]
                check(traces, overlay=True)
                (entry,) = [t for t in traces if t.get("showlegend")]
                assert entry.get("meta") != group.name
                if variable == "Air" and style == "Points":
                    assert "customdata" not in entry
            assert [t.get("meta") for t in plot["data"][-2:]] == [group.name, group.name]
    assert not app.exception and not app.error
