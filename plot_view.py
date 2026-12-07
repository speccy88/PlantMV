"""Persist the mouse viewport and legend of one native Plotly chart on a work sheet."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime
from functools import lru_cache
from itertools import islice
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from pydantic import Field
from streamlit.components.v2.types import ComponentRenderer
from streamlit.elements.lib.layout_utils import Width
from streamlit.runtime import Runtime

from plant_energy_modeler.analysis_catalog import analysis_write_lock
from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import PersistenceError
from plant_energy_modeler.workbench import _atomic_write

_AXIS = re.compile(r"[xy]axis(?:[2-9]|[1-9][0-9]+)?")
_SCOPE = "_plantmv_plot_presentation"
type Limit = str | float
type Bounds = tuple[Limit, Limit]


class SavedAxis(StrictModel):
    baseline: str
    limits: Bounds | None


class ChartViewport(StrictModel):
    axes: dict[str, SavedAxis] = Field(default_factory=dict)
    hidden: set[str] = Field(default_factory=set)


def bind_plot_view(workspace: Path, presentation_identity: str) -> None:
    """Associate subsequent selectable figures with the current sheet and data source."""
    st.session_state[_SCOPE] = (str(workspace), presentation_identity)


def scoped_chart_key(key: str) -> str:
    scope = st.session_state.get(_SCOPE)
    if not scope:
        return key
    suffix = hashlib.sha256(str(scope[1]).encode()).hexdigest()[:16]
    return f"{key}_{suffix}"


def _load(path: Path) -> ChartViewport:
    try:
        return ChartViewport.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return ChartViewport()
    except (OSError, ValueError) as exc:
        raise PersistenceError(f"Lecture du zoom du graphique impossible ({exc}).") from exc


def _bounds(value: object, dated: bool) -> Bounds | None:
    if not isinstance(value, list) or len(value) != 2:
        return None
    if dated:
        if any(not isinstance(v, str) or len(v) > 64 for v in value):
            return None
        try:
            start, end = (datetime.fromisoformat(v) for v in value)
            return (value[0], value[1]) if start != end else None
        except ValueError:
            return None
    if any(type(v) not in (int, float) for v in value):
        return None
    try:
        start_value, end_value = (float(v) for v in value)
    except OverflowError:
        return None
    if not math.isfinite(start_value) or not math.isfinite(end_value) or start_value == end_value:
        return None
    return start_value, end_value


def _date_axis(figure: go.Figure, name: str, axis_type: str | None) -> bool:
    if axis_type is not None:
        return axis_type == "date"
    coordinate = name[0]
    reference = name.replace("axis", "")
    for trace in figure.data:
        if (getattr(trace, f"{coordinate}axis", None) or coordinate) != reference:
            continue
        values = getattr(trace, coordinate, None)
        if values is None:
            continue
        for value in islice(values, 16):
            if isinstance(value, date | np.datetime64):
                return True
            if isinstance(value, str):
                try:
                    datetime.fromisoformat(value)
                except ValueError:
                    return False
                return True
            if value is not None:
                return False
    return False


def _definition(figure: go.Figure) -> tuple[dict[str, tuple[str, bool]], list[str | None]]:
    layout = figure.layout.to_plotly_json()
    axes = {}
    for axis_name in {"xaxis", "yaxis", *(name for name in layout if _AXIS.fullmatch(name))}:
        axis = layout.get(axis_name, {})
        title = axis.get("title", {}).get("text")
        # Axis ownership matters when superposed variables are reordered or removed.
        owners = (
            sorted(
                {
                    t.legendgroup
                    for t in figure.data
                    if t.legendgroup
                    and (getattr(t, "yaxis", None) or "y") == axis_name.replace("axis", "")
                }
            )
            if axis_name.startswith("y") and "yaxis2" in layout
            else []
        )
        signature = json.dumps(
            [axis.get("range"), axis.get("autorange"), axis.get("type"), title, owners],
            default=str,
            ensure_ascii=False,
        )
        axes[axis_name] = (signature, _date_axis(figure, axis_name, axis.get("type")))
    groups = [
        str(t.legendgroup or t.name) if t.legendgroup or t.name else None for t in figure.data
    ]
    return axes, groups


def _patch(
    state: ChartViewport,
    change: object,
    axes: dict[str, tuple[str, bool]],
    groups: list[str | None],
) -> None:
    if not isinstance(change, dict):
        return
    if change.get("reset") is True:
        state.axes.clear()
    axis_changes = change.get("axes", {})
    if isinstance(axis_changes, dict):
        for name, limits in axis_changes.items():
            if name not in axes:
                continue
            if limits is None:
                state.axes.pop(name, None)
            elif limits == "auto":
                state.axes[name] = SavedAxis(baseline=axes[name][0], limits=None)
            elif (bounds := _bounds(limits, axes[name][1])) is not None:
                state.axes[name] = SavedAxis(baseline=axes[name][0], limits=bounds)
    visibility = change.get("visibility", {})
    if isinstance(visibility, dict):
        for group, shown in visibility.items():
            if group not in groups or type(shown) is not bool:
                continue
            if shown:
                state.hidden.discard(group)
            else:
                state.hidden.add(group)


@lru_cache(maxsize=1)
def _renderer(_runtime: Runtime) -> ComponentRenderer:
    return st.components.v2.component(
        "plantmv_plot_viewport",
        js=(Path(__file__).with_name("ui_assets") / "plot_view.js").read_text(encoding="utf-8"),
    )


@st.fragment
def _capture(
    path: Path,
    host: str,
    axes: dict[str, tuple[str, bool]],
    groups: list[str | None],
    initial: dict[str, Bounds | None],
) -> None:
    widget = f"viewport_event_{host}"

    def save() -> None:
        event = st.session_state[widget].get("change")
        if not isinstance(event, dict) or event.get("scope") != host:
            return
        with analysis_write_lock(path.parent):
            state = _load(path)
            before = state.model_dump()
            _patch(state, event, axes, groups)
            if state.model_dump() != before:
                _atomic_write(path, state.model_dump_json(indent=2).encode())
        # Rebuild the native chart with its configured axes after a home gesture on
        # a reopened zoomed sheet. Other gestures only rerun this listener fragment.
        if event.get("reset") is True:
            st.session_state[widget + "_reset"] = True

    if st.session_state.pop(widget + "_reset", False):
        st.rerun()

    _renderer(Runtime.instance())(
        key=widget,
        data={"scope": host, "axes": sorted(axes), "initial": initial},
        on_change_change=save,
    )


@contextmanager
def remember_plot_view(figure: go.Figure, key: str) -> Iterator[None]:
    scope = st.session_state.get(_SCOPE)
    if scope is None:
        yield
        return
    workspace, identity = scope
    host = hashlib.sha256(f"{identity}/{key}".encode()).hexdigest()
    path = Path(workspace) / "exploration" / "zoom" / f"{host}.json"
    axes, groups = _definition(figure)
    state = _load(path)
    if any(n in axes and s.baseline != axes[n][0] for n, s in state.axes.items()):
        with analysis_write_lock(path.parent):
            state = _load(path)
            state.axes = {
                n: s for n, s in state.axes.items() if n not in axes or s.baseline == axes[n][0]
            }
            _atomic_write(path, state.model_dump_json(indent=2).encode())
    initial = {}
    for name, saved in state.axes.items():
        if name in axes and axes[name][0] == saved.baseline:
            initial[name] = saved.limits
            if saved.limits is None:
                figure.layout[name].range = None
                figure.layout[name].autorange = True
            else:
                figure.update_layout({name: {"range": list(saved.limits), "autorange": False}})
    for trace, group in zip(figure.data, groups, strict=True):
        if group in state.hidden and trace.visible is not False:
            trace.visible = "legendonly"
    with st.container(key=f"plot_host_{host}", gap=None):
        yield
        _capture(path, host, axes, groups, initial)


def display_plotly(figure: go.Figure, *, key: str, width: Width = "stretch") -> None:
    """Display a native Plotly chart and restore its viewport and legend on this sheet."""
    with remember_plot_view(figure, key):
        st.plotly_chart(figure, key=scoped_chart_key(key), width=width)
