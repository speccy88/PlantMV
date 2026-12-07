import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.scatter import fit_scatter_regression, visible_pairs


def test_pairs_keep_source_positions_and_the_line_uses_only_finite_pairs():
    frame = pd.DataFrame(
        {"X": [1, 3, np.inf, 6, 4], "Y": [4, 12, 3, np.nan, 7]},
        index=[201, 202, 203, 204, 205],
    )
    points = visible_pairs(frame, pd.Index([4, 3, 0, 2]), "X", "Y")
    assert points.index.tolist() == [4, 0]
    line = fit_scatter_regression(points)
    assert line is not None
    assert line.slope == pytest.approx(1)
    assert line.intercept == pytest.approx(3)
    assert line.r_squared == pytest.approx(1)
    assert line.endpoints_y == pytest.approx((4, 7))


def test_fit_handles_constant_axes_single_point_and_large_offsets():
    points = pd.DataFrame({"x": [1e12, 1e12 + 1, 1e12 + 2], "y": [3, 5, 7]})
    line = fit_scatter_regression(points)
    assert line is not None
    assert line.slope == pytest.approx(2)
    assert line.endpoints_y == pytest.approx((3, 7))
    constant = fit_scatter_regression(points.assign(y=5))
    assert constant is not None and constant.r_squared is None
    assert constant.slope == 0 and constant.endpoints_y == (5, 5)
    assert fit_scatter_regression(points.assign(x=1)) is None
    assert fit_scatter_regression(points.head(1)) is None


def test_ui_filters_styles_selection_and_sheet_settings(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    monkeypatch.setenv("SCATTER_TEST_PROJECT", str(tmp_path))
    source = """
from pathlib import Path
import os
import numpy as np
import pandas as pd
import streamlit as st
from analysis_display import AnalysisDisplayStore, enter_analysis
from observation_view import ObservationView
from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups
from scatter_view import render_scatter

root = Path(os.environ["SCATTER_TEST_PROJECT"])
sheet = st.radio("Feuille", ["A", "B"])
frame = pd.DataFrame({"P":[1, 3, 7, np.nan, 9], "Q":[3, 7, np.inf, 17, 19], "R":[3,0,2,1,4]})
group = ObservationGroup(name="Quart", color="#003399", marker="diamond", size=9, rows=[1, 4])
rows = pd.Index([4, 0, 2, 3, 1])
enter_analysis(root, sheet, observation_key="source")
selected = st.session_state.get("observation_selection_source", ())
view = ObservationView("source", ObservationGroups(groups=[group]), frozenset(selected), rows,
                       st.session_state.get("observation_revision_source",0))
display = AnalysisDisplayStore(root, sheet, observation_key="source", named=True)
render_scatter(frame, view, display)
st.caption(str(sorted(selected)))
"""
    app = AppTest.from_string(source, default_timeout=15).run()
    assert not app.exception
    app.checkbox[0].set_value(True).run()
    assert [metric.value for metric in app.metric] == ["2", "1", "1.0000"]
    assert any("· 3" in text.value for text in app.caption)
    plot = app.get("plotly_chart")[0]
    initial_key = plot.proto.id.split("scatter_xy_")[-1]
    traces = json.loads(plot.proto.spec)["data"]
    marker = next(trace["marker"] for trace in traces if trace.get("name") == "Quart")
    assert (marker["color"], marker["symbol"], marker["size"]) == ("#003399", "diamond", 9)
    event = app._tree.get_widget_states()
    event.widgets.add(
        id=plot.proto.id,
        string_value=json.dumps({"selection": {"points": [{"customdata": [4]}], "lasso": []}}),
    )
    app._run(event)
    assert app.caption[-1].value == "[4]"
    app.selectbox[0].set_value("Q").run()
    assert [control.value for control in app.selectbox] == ["Q", "P"]
    assert initial_key != app.get("plotly_chart")[0].proto.id.split("scatter_xy_")[-1]
    app.radio[0].set_value("B").run()
    assert [control.value for control in app.selectbox] == ["P", "Q"]
    assert not app.checkbox[0].value and app.caption[-1].value == "[4]"
    reopened = AppTest.from_string(source, default_timeout=15).run()
    assert [control.value for control in reopened.selectbox] == ["Q", "P"]
    assert reopened.checkbox[0].value
    assert not app.exception and not reopened.exception
