"""Exercise duplicate sheet blocks through Streamlit, including independent settings."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


def _sheet(kind, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    code = """
from pathlib import Path
import pandas as pd
from analysis_display import AnalysisDisplayStore
from observation_view import ObservationView
from other_sheet_panels import render_other_panel
from plant_energy_modeler.exploration import ObservationGroups
from plant_energy_modeler.preprocessing import prepare_exploration
from plot_view import bind_plot_view

frame = pd.DataFrame({
    "Horodatage": pd.date_range("2026-01-01", periods=48, freq="h"),
    "Air": range(48), "Vapeur": range(48, 0, -1), "Pression": [2, 3] * 24,
})
prepared = prepare_exploration(frame, [])
view = ObservationView("observations", ObservationGroups(), frozenset({3}), frame.index, 1)
for instance in ("first", "second"):
    display = AnalysisDisplayStore(root, instance, observation_key=view.key,
                                   series_key=instance, named=True)
    bind_plot_view(root, instance)
    render_other_panel(kind, frame, view, display, project_frame=frame, root=root,
                       raw_frame=frame, prepared=prepared, included=frame.index,
                       data_key="sample", steps=[])
"""
    return AppTest.from_string(
        f"from pathlib import Path\nroot = Path({str(tmp_path)!r})\nkind = {kind!r}\n" + code,
        default_timeout=30,
    ).run()


@pytest.mark.parametrize(
    "kind",
    [
        "variables",
        "data",
        "correlations",
        "reference_correlations",
        "scatter",
        "quartiles",
        "summary",
        "predictive",
        "forecast",
        "monitoring",
        "monitoring_run",
        "maintenance",
    ],
)
def test_duplicate_panel_instances(kind, tmp_path, monkeypatch):
    app = _sheet(kind, tmp_path, monkeypatch)
    assert not app.exception and not app.error


def test_duplicate_scatter_axes_remain_independent(tmp_path, monkeypatch):
    app = _sheet("scatter", tmp_path, monkeypatch)
    app.selectbox(key="scatter_x_second").select("Pression").run()
    assert not app.exception
    assert app.selectbox(key="scatter_x_first").value == "Air"
    assert app.selectbox(key="scatter_x_second").value == "Pression"
    assert len(app.get("plotly_chart")) == 2


def test_duplicate_keeps_display_choices_and_time_axis_bounds(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    from analysis_display import AnalysisDisplayStore, panel_display_identity, series_clock_key

    sheet = AnalysisDisplayStore(tmp_path, "sheet", observation_key="shared", named=True)

    def panel(block_id):
        identity = panel_display_identity(sheet.identity, block_id)
        return AnalysisDisplayStore(
            tmp_path, identity, observation_key="shared", named=True, series_key=identity
        )

    original = panel("original")
    clock = "Date de mesure"
    older_axis_key = f"y_min_{series_clock_key(original.series_key, clock)}_vapeur"
    other_clock_axis = f"y_max_{series_clock_key('clock', 'Date de collecte')}_air"
    original.save(
        clock=clock,
        scatter_x="Air",
        scatter_y="Vapeur",
        time_variables=["Air", "Vapeur"],
        y_limits={older_axis_key: 25.0, other_clock_axis: 90.0},
    )
    sheet.copy_panel_settings("original", "copy")
    copy = panel("copy")
    new_axis_key = f"y_min_{series_clock_key(copy.series_key, clock)}_vapeur"
    assert copy.settings.clock == clock
    assert copy.settings.time_variables == ["Air", "Vapeur"]
    assert copy.settings.y_limits == {new_axis_key: 25.0, other_clock_axis: 90.0}
    assert copy.settings.scatter_y == "Vapeur"
    copy.save(scatter_y="Pression")
    assert panel("original").settings.scatter_y == "Vapeur"
