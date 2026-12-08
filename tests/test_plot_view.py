"""Regression coverage for native Plotly ranges and legend state on work sheets."""

from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime
from importlib import import_module
from pathlib import Path

import plotly.graph_objects as go
import pytest


@pytest.fixture
def viewport(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return import_module("plot_view")


def test_relayout_validates_physical_axes_and_trace_groups(viewport) -> None:
    figure = go.Figure()
    figure.add_scatter(x=[datetime(2025, 1, 1)], y=[8], legendgroup="Vapeur")
    figure.add_scatter(x=[datetime(2025, 1, 1)], y=[4], legendgroup="Oxygène", yaxis="y2")
    figure.update_layout(yaxis2={"range": [0, 5]})
    axes, groups = viewport._definition(figure)
    view = viewport.ChartViewport()
    viewport._patch(
        view,
        {
            "axes": {
                "xaxis": ["2025-01-01", "2025-01-02"],
                "yaxis": ["invalide", 3],
                "yaxis2": [0.5, 3.5],
                "yaxis3": [1, 2],
            },
            "visibility": {"Oxygène": False, "Inconnu": False, "Vapeur": "false"},
        },
        axes,
        groups,
    )
    assert set(view.axes) == {"xaxis", "yaxis2"}
    assert view.axes["yaxis2"].limits == (0.5, 3.5)
    assert view.hidden == {"Oxygène"}
    viewport._patch(view, {"axes": {"yaxis2": None}, "visibility": {"Oxygène": True}}, axes, groups)
    assert set(view.axes) == {"xaxis"}
    assert not view.hidden
    viewport._patch(view, {"axes": {"yaxis2": "auto"}}, axes, groups)
    assert view.axes["yaxis2"].limits is None
    viewport._patch(view, {"reset": True}, axes, groups)
    assert not view.axes


def test_zoom_reopens_by_sheet_and_replaces_only_axis_changed_by_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, viewport
) -> None:
    monkeypatch.setattr(viewport.st, "session_state", {})
    monkeypatch.setattr(viewport.st, "container", lambda **kw: nullcontext())
    capture = []
    monkeypatch.setattr(viewport, "_capture", lambda *args: capture.append(args))

    def make(high: int = 20) -> go.Figure:
        chart = go.Figure()
        chart.add_scatter(x=[1, 2, 3], y=[2, 12, 3], name="B")
        chart.update_layout(yaxis={"range": [0, high]})
        return chart

    def open_chart(sheet: str, high: int = 20) -> go.Figure:
        viewport.bind_plot_view(tmp_path, sheet)
        chart = make(high)
        with viewport.remember_plot_view(chart, "mesures"):
            pass
        return chart

    open_chart("A")
    path, _, axes, groups, _ = capture[-1]
    saved = viewport.ChartViewport()
    viewport._patch(
        saved,
        {"axes": {"xaxis": [1, 2], "yaxis": [4, 11]}, "visibility": {"B": False}},
        axes,
        groups,
    )
    path.parent.mkdir(parents=True)
    path.write_text(saved.model_dump_json())
    other = open_chart("B")
    assert other.layout.xaxis.range is None and other.data[0].visible is None
    restored = open_chart("A")
    assert restored.layout.yaxis.range == (4, 11) and restored.data[0].visible == "legendonly"
    changed = open_chart("A", 30)
    assert changed.layout.xaxis.range == (1, 2) and changed.layout.yaxis.range == (0, 30)
    assert open_chart("A", 20).layout.yaxis.range == (0, 20)


def test_changing_variables_invalidates_only_the_shared_y_viewport(viewport) -> None:
    figure = go.Figure(go.Scatter(x=[0, 1], y=[3, 5]))
    figure.update_yaxes(title_text="Valeur", uirevision='["Air", "Vapeur"]')
    before, _ = viewport._definition(figure)
    figure.update_yaxes(uirevision='["Air", "Pression"]')
    after, _ = viewport._definition(figure)
    assert before["xaxis"] == after["xaxis"]
    assert before["yaxis"] != after["yaxis"]
