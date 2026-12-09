import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from streamlit.testing.v1 import AppTest
from worksheet_navigation import open_view

from plant_energy_modeler.workbench import save_source_snapshot


def test_colored_axes_bind_all_traces_and_preserve_source_observations(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    from series_axes import OverlayAxes, apply_overlay_axes

    variables = ["Vapeur", "Oxygène", "Air", "Pression", "Température", "Niveau"]
    colors = dict(zip(variables, ["blue", "green", "red", "navy", "gray", "purple"], strict=True))
    fig = go.Figure()
    trace_variables = []
    for variable in variables:
        for mode in ["lines", "markers"]:
            fig.add_scatter(
                x=[1, 2], y=[2, 4], customdata=[[4], [7]], mode=mode, legendgroup=variable
            )
            trace_variables.append(variable)
    fig.update_xaxes(range=[0, 10])
    bounds = dict.fromkeys(variables, (None, None))
    bounds.update({"Oxygène": (0.85, 1.15), "Vapeur": (100.0, None), "Air": (None, 210.0)})
    settings = OverlayAxes(bounds, {}, variables[:5])
    apply_overlay_axes(fig, variables, {"Vapeur": "t/h"}, colors, trace_variables, settings)
    axes = [fig.layout[k] for k in ["yaxis", "yaxis2", "yaxis3", "yaxis4", "yaxis5", "yaxis6"]]
    assert [axis.side for axis in axes[:5]] == ["left", "right", "left", "right", "left"]
    assert len({axis.position for axis in axes[:5]}) == 5
    assert axes[0].title.text == "Vapeur (t/h)"
    assert [axis.title.font.color for axis in axes] == list(colors.values())
    assert [axis.autorange for axis in axes] == ["max", False, "min", True, True, True]
    # A partial range alone is discarded by the Plotly frontend on rerender.
    assert axes[0].autorangeoptions.minallowed == 100
    assert axes[2].autorangeoptions.maxallowed == 210
    assert axes[1].range == (0.85, 1.15)
    assert not axes[5].showticklabels and all(axis.showticklabels for axis in axes[:5])
    assert fig.layout.xaxis.range == (0, 10)
    assert [t.yaxis for t in fig.data] == [
        y for y in ("y", "y2", "y3", "y4", "y5", "y6") for _ in (1, 2)
    ]
    assert all(list(t.customdata) == [[4], [7]] for t in fig.data)
    assert [t.legendgroup for t in fig.data] == trace_variables


def test_changing_scales_and_reopening_preserves_axes_and_selected_rows(tmp_path, monkeypatch):
    names = ["Liqueur", "Oxygène", "Vapeur", "Air", "Pression"]
    data = {"Date": pd.date_range("2026-01-01", periods=12, freq="h")}
    for name, scale in zip(names, (4, 0.01, 20, 80, 1000), strict=True):
        data[name] = [scale * i for i in range(12)]
    save_source_snapshot(tmp_path, "mesures.csv", pd.DataFrame(data).to_csv(index=False).encode())
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))

    def open_app():
        app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30).run()
        return app.radio(key="workspace_radio").set_value("Analyse multivariée").run()

    def widget(collection, label):
        return next(item for item in collection if item.label == label)

    def spec(app):
        assert not app.exception and not app.error
        (plot,) = app.get("plotly_chart")
        return json.loads(plot.proto.spec)

    app = open_app()
    open_view(app, "Séries temporelles")
    widget(app.multiselect, "Variables à tracer").set_value(names).run()
    app.radio(key="series_layout").set_value("Superposer les variables (axe Y commun)").run()
    assert "yaxis2" not in spec(app)["layout"]
    widget(app.selectbox, "Variable à recolorer").set_value("Oxygène").run()
    original_color = widget(app.color_picker, "Couleur de la courbe").value
    widget(app.color_picker, "Couleur de la courbe").set_value("#6054bc").run()
    app.radio(key="series_mark").set_value("Courbes").run()
    traces = [t for t in spec(app)["data"] if t["legendgroup"] == "Oxygène"]
    assert {t["line"]["color"] for t in traces if t["mode"] == "lines"} == {"#6054bc"}
    assert {t["marker"]["color"] for t in traces if t["mode"] == "markers"} == {"#6054bc"}
    app.radio(key="series_mark").set_value("Points").run()
    widget(app.radio, "Échelle Y").set_value("Un axe Y par variable").run()
    widget(app.selectbox, "Variable à régler").set_value("Oxygène").run()
    widget(app.number_input, "Y minimum").set_value(0.01).run()
    widget(app.number_input, "Y maximum").set_value(0.18).run()
    widget(app.radio, "Côté").set_value("Gauche").run()
    widget(app.multiselect, "Axes gradués visibles").set_value(["Oxygène", "Pression"]).run()
    widget(app.selectbox, "Variable à régler").set_value("Vapeur").run()
    plot = spec(app)
    assert plot["layout"]["yaxis2"]["range"] == [0.01, 0.18]
    assert plot["layout"]["yaxis2"]["side"] == "left"
    assert not plot["layout"]["yaxis"]["showticklabels"]
    event = app._tree.get_widget_states()
    event.widgets.add(
        id=app.get("plotly_chart")[0].proto.id,
        string_value=json.dumps({"selection": {"points": [{"customdata": [4]}], "box": []}}),
    )
    app._run(event)
    widget(app.radio, "Échelle Y").set_value("Axe Y commun").run()
    assert all(t["selectedpoints"] == [4] for t in spec(app)["data"])
    widget(app.radio, "Échelle Y").set_value("Un axe Y par variable").run()
    assert all(t["selectedpoints"] == [4] for t in spec(app)["data"])
    reopened = open_app()
    assert widget(reopened.radio, "Échelle Y").value == "Un axe Y par variable"
    assert widget(reopened.multiselect, "Axes gradués visibles").value == ["Oxygène", "Pression"]
    assert spec(reopened)["layout"]["yaxis2"]["range"] == [0.01, 0.18]
    assert spec(reopened)["layout"]["yaxis2"]["side"] == "left"
    assert spec(reopened)["layout"]["yaxis2"]["color"] == "#6054bc"
    widget(reopened.selectbox, "Variable à recolorer").set_value("Oxygène").run()
    assert widget(reopened.color_picker, "Couleur de la courbe").value == "#6054bc"
    widget(reopened.button, "Rétablir la couleur par défaut").click().run()
    assert spec(reopened)["layout"]["yaxis2"]["color"].lower() == original_color.lower()


def test_two_time_sheets_share_row_selection_and_reopen_independent_displays(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    monkeypatch.setenv("AXES_TEST_PROJECT", str(tmp_path))
    program = """
from pathlib import Path
import os
import pandas as pd
import streamlit as st
from analysis_display import AnalysisDisplay, AnalysisDisplayStore, enter_analysis
from observation_view import ObservationView
from plant_energy_modeler.exploration import ObservationGroups
from timeseries_view import render_time_series

root = Path(os.environ["AXES_TEST_PROJECT"])
sheet = st.radio("Feuille de travail", ["A", "B"])
frame = pd.DataFrame(
    {"Temps": pd.date_range("2026-01-01", periods=20, freq="h"), "A": range(20), "B": range(20, 40)}
)
enter_analysis(root, sheet, observation_key="source")
display = AnalysisDisplayStore(
    root,
    sheet,
    observation_key="source",
    series_key=sheet,
    named=True,
    defaults=AnalysisDisplay(
        layout="Superposer les variables (axe Y commun)" if sheet == "A" else "Vue détaillée"
    ),
)
view = ObservationView(
    "source",
    ObservationGroups(),
    frozenset(st.session_state.get("observation_selection_source", [])),
    frame.index,
    0,
)
display.series_settings(restore=True)
render_time_series(
    frame,
    view=view,
    data_key="src",
    preferred_time="Temps",
    units={},
    group_project=root,
    analysis_variables=["A", "B"],
    display_store=display,
)
display.series_settings(restore=False)
"""

    def launch():
        return AppTest.from_string(program, default_timeout=20).run()

    def item(widgets, label):
        return next(w for w in widgets if w.label == label)

    app = launch()
    assert not app.exception and not app.error
    assert app.radio(key="series_layout").value.startswith("Superposer")
    item(app.radio, "Échelle Y").set_value("Un axe Y par variable").run()
    item(app.number_input, "Y maximum").set_value(84.0).run()
    item(app.selectbox, "Variable à décrire").set_value("B").run()
    item(app.number_input, "Nombre de classes").set_value(18).run()
    app.session_state["observation_selection_source"] = (5,)
    app.session_state["monitor_pending_pca"] = "transfert"
    item(app.radio, "Feuille de travail").set_value("B").run()
    assert app.radio(key="series_layout").value == "Vue détaillée"
    assert item(app.number_input, "Nombre de classes").value == 10
    assert item(app.number_input, "Y maximum").value is None
    assert app.session_state["monitor_pending_pca"] == "transfert"
    assert app.session_state["observation_selection_source"] == (5,)
    item(app.number_input, "Y minimum").set_value(2.0).run()
    item(app.radio, "Feuille de travail").set_value("A").run()
    assert item(app.radio, "Échelle Y").value == "Un axe Y par variable"
    assert item(app.number_input, "Nombre de classes").value == 18
    assert item(app.selectbox, "Variable à décrire").value == "B"
    assert item(app.number_input, "Y maximum").value == 84.0
    assert item(app.number_input, "Y minimum").value is None
    reopened = launch()
    assert item(reopened.number_input, "Y maximum").value == 84.0
    item(reopened.radio, "Feuille de travail").set_value("B").run()
    assert item(reopened.number_input, "Y minimum").value == 2.0
    assert not reopened.error and not reopened.exception
