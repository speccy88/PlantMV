from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups


@pytest.fixture
def plot(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    from observation_view import ObservationView, add_observation_points

    def render(rows, heat, grouped=(), *, shared=(), hidden=()):
        ids = pd.Index(rows, dtype=int)
        points = pd.DataFrame({"x": ids, "y": -ids, "info": ids.map(str)}, index=ids)
        groups = ObservationGroups(
            groups=[
                ObservationGroup(
                    name="Régime B", color="#7147a8", marker="diamond", size=12, rows=list(grouped)
                )
            ]
        )
        if shared:
            groups = groups.assign(
                ObservationGroup(name="Régime A", color="#116699"), shared, keep_memberships=True
            )
        figure = go.Figure()
        view = ObservationView("essai", groups, frozenset(), ids, 0, frozenset(hidden))
        add_observation_points(
            figure, points, view, name="Sans groupe", heat=heat, heat_title="X<Y"
        )
        return figure

    return render


def _points_by_source(figure):
    return {
        int(custom[0]): (trace, index)
        for trace in figure.data
        for index, custom in enumerate(trace.customdata)
    }


def test_common_measure_scale_includes_hidden_extremes_and_keeps_group_symbols(plot):
    heat = pd.Series([100.0, -50.0, 24.5, np.inf, 8.0], index=[14, 4, 9, 21, 32])
    for grouped in ((9, 21), (9, 21, 32)):
        chart = plot([32, 21, 9], heat, grouped)
        axis = chart.layout.coloraxis
        assert axis.showscale and (axis.cmin, axis.cmax) == (-50, 100)
        assert axis.colorbar.title.text == "X&lt;Y"
        points = _points_by_source(chart)
        assert set(points) == {32, 21, 9}
        for row in (9, 32):
            trace, i = points[row]
            assert trace.marker.coloraxis == "coloraxis"
            assert trace.marker.color[i] == heat[row]
            assert f"X&lt;Y · {heat[row]}" in trace.text[i]
        for row in grouped:
            trace, _ = points[row]
            assert (trace.name, trace.marker.symbol, trace.marker.size) == (
                "Régime B",
                "diamond",
                12,
            )
        missing, i = points[21]
        assert missing.marker.coloraxis is None
        assert missing.marker.color != "#7147a8"
        assert "X&lt;Y · Indisponible" in missing.text[i]
        assert sum(bool(t.showlegend) for t in chart.data if t.name == "Régime B") == 1

    fixed = plot([32, 21, 9], None, (9, 21))
    trace, i = _points_by_source(fixed)[9]
    assert trace.marker.color == "#7147a8"
    assert trace.text[i] == "9"
    assert "coloraxis" not in fixed.layout.to_plotly_json()


def test_constant_or_unavailable_measure_avoids_a_spurious_colorbar(plot):
    heat = pd.Series([3.5, pd.NA, 3.5], index=[2, 4, 7], dtype="Float64")
    constant = plot([2, 4, 7], heat, (7,))
    assert "coloraxis" not in constant.layout.to_plotly_json()
    points = _points_by_source(constant)
    measured, i = points[2]
    assert measured.marker.color == points[7][0].marker.color
    assert "X&lt;Y · 3.5" in measured.text[i]
    missing, i = points[4]
    assert measured.marker.color != missing.marker.color
    assert "Indisponible" in missing.text[i]

    # A finite global range is immaterial if every visible measurement is unavailable.
    heat.at[2] = -8.0
    unavailable = plot([4, 11], heat, (4,))
    assert "coloraxis" not in unavailable.layout.to_plotly_json()
    assert len({trace.marker.color for trace in unavailable.data}) == 1
    assert all("Indisponible" in text for trace in unavailable.data for text in trace.text)


def test_shared_points_are_in_each_shown_trace_with_the_same_source_row(plot):
    chart = plot([2, 4, 7], None, grouped=(2, 4), shared=(4, 7))
    assert {trace.name: trace.customdata[:, 0].tolist() for trace in chart.data} == {
        "Régime B": [2, 4],
        "Régime A": [4, 7],
    }
    assert all(
        any("Groupes · Régime B · Régime A" in label for label in t.text) for t in chart.data
    )
    filtered = plot([4, 7], None, grouped=(2, 4), shared=(4, 7), hidden=("Régime B",))
    assert [(t.name, t.customdata[:, 0].tolist()) for t in filtered.data] == [("Régime A", [4, 7])]
