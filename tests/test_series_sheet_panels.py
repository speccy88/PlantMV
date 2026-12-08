import json
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_chart_copies_keep_separate_settings_on_reopen(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    monkeypatch.setenv("SERIES_PANEL_TEST", str(tmp_path))
    program = """
import os
from pathlib import Path
import pandas as pd
import streamlit as st
from analysis_display import AnalysisDisplay, AnalysisDisplayStore
from observation_view import ObservationView
from plant_energy_modeler.exploration import ObservationGroups
from plot_view import bind_plot_view
from series_sheet_panels import render_series_panel

root = Path(os.environ["SERIES_PANEL_TEST"])
frame = pd.DataFrame(
    {"Date": pd.date_range("2026-01-01", periods=4), "A": [1, 2, 3, 4], "B": [4, 3, 2, 1]}
)
view = ObservationView("data", ObservationGroups(), frozenset({1}), frame.index, 0)
kinds = ("grid", "grid", "detail", "distribution", "distribution", "statistics", "group_statistics")
for i, kind in enumerate(kinds):
    identity = f"panel{i}"
    display = AnalysisDisplayStore(
        root, identity, observation_key="data", series_key=identity, named=True,
        defaults=AnalysisDisplay(layout="Vue détaillée"),
    )
    bind_plot_view(root, identity)
    render_series_panel(kind, frame, view=view, display=display, preferred_time="Date",
                        units={}, data_key="source", analysis_variables=["A", "B"])
"""

    def open_sheet():
        return AppTest.from_string(program, default_timeout=40).run()

    app = open_sheet()
    assert not app.exception and not app.error
    assert len(app.get("plotly_chart")) == 7
    app.radio(key="series_mark_panel0").set_value("Courbes").run()
    assert app.radio(key="series_mark_panel1").value == "Points"
    app.number_input(key="histogram_bins_panel3").set_value(17).run()
    assert app.number_input(key="histogram_bins_panel4").value == 10
    app.selectbox(key="histogram_variable_panel4").set_value("B").run()
    assert app.selectbox(key="histogram_variable_panel3").value == "A"
    next(item for item in app.button if item.label == "Ouvrir le détail").click().run()
    assert len([it for it in app.button if it.label == "Revenir à la grille"]) == 1
    assert len([it for it in app.button if it.label == "Ouvrir le détail"]) == 2
    assert not app.exception and not app.error
    minimum = next(item for item in app.number_input if item.label == "Y minimum")
    minimum.set_value(-7.0).run()
    restored = open_sheet()
    charts = [json.loads(chart.proto.spec) for chart in restored.get("plotly_chart")]
    assert charts[0]["layout"]["yaxis"]["range"][0] == -7.0
    assert "range" not in charts[1]["layout"]["yaxis"]
    assert restored.radio(key="series_mark_panel0").value == "Courbes"
    assert restored.radio(key="series_mark_panel1").value == "Points"
    assert restored.number_input(key="histogram_bins_panel3").value == 17
    assert restored.selectbox(key="histogram_variable_panel4").value == "B"
    assert not restored.exception and not restored.error
