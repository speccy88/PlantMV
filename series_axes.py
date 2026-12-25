"""Physical Y axes and display controls for superposed time series."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from html import escape
from typing import Literal

import plotly.graph_objects as go

from plantmv_ui import st

COMMON = "Axe Y commun"
INDEPENDENT = "Un axe Y par variable"
_SIDES = ("Automatique", "Gauche", "Droite")
MAX_VISIBLE_AXES = 5
type Bounds = tuple[float | None, float | None]


@dataclass
class OverlayAxes:
    bounds: dict[str, Bounds]
    sides: dict[str, str]
    visible: list[str]


def axis_range(bounds: Bounds) -> dict[str, object]:
    """Keep each specified endpoint fixed when Plotly computes the other endpoint."""
    low, high = bounds
    if low is None and high is None:
        return {}
    if low is None:
        return {"range": [None, high], "autorange": "min", "autorangeoptions": {"maxallowed": high}}
    if high is None:
        return {"range": [low, None], "autorange": "max", "autorangeoptions": {"minallowed": low}}
    return {"range": [low, high], "autorange": False}


def _saved_bounds(key: str) -> Bounds:
    low, high = st.session_state.get(f"series_limits_saved_{key}", (None, None))
    return st.session_state.get(f"y_min_{key}", low), st.session_state.get(f"y_max_{key}", high)


def y_bounds(key: str) -> Bounds | None:
    left, right = st.columns(2)
    low, high = f"y_min_{key}", f"y_max_{key}"
    for widget, value in zip((low, high), _saved_bounds(key), strict=True):
        if widget not in st.session_state and value is not None:
            st.session_state[widget] = value
    minimum = left.number_input("Y minimum", value=None, placeholder="Auto", key=low)
    maximum = right.number_input("Y maximum", value=None, placeholder="Auto", key=high)
    st.session_state[f"series_limits_saved_{key}"] = (minimum, maximum)
    if minimum is not None and maximum is not None and minimum >= maximum:
        st.error("Le minimum Y doit être inférieur au maximum Y.")
        return None
    return minimum, maximum


def overlay_axis_controls(
    variables: list[str], units: dict[str, str], key: str
) -> OverlayAxes | Literal[False] | None:
    scale_key = f"series_overlay_scale_{key}"
    scale_saved = f"series_overlay_scale_saved_{key}"
    if scale_key not in st.session_state:
        st.session_state[scale_key] = st.session_state.get(scale_saved, COMMON)
    scale = st.radio("Échelle Y", (COMMON, INDEPENDENT), key=scale_key, horizontal=True)
    st.session_state[scale_saved] = scale
    if scale == COMMON:
        return None
    visible_key = f"series_overlay_axes_{key}"
    visible_saved = f"series_overlay_axes_saved_{key}"
    sides_key = f"series_overlay_sides_saved_{key}"
    sides: dict[str, str] = dict(st.session_state.get(sides_key, {}))
    previous = st.session_state.get(visible_saved)
    default = (
        variables[:MAX_VISIBLE_AXES]
        if previous is None
        else [v for v in previous if v in variables]
    )
    if (
        visible_key not in st.session_state
        or (previous is None and st.session_state[visible_key] != default)
        or any(v not in variables for v in st.session_state[visible_key])
    ):
        st.session_state[visible_key] = default

    def save_visible() -> None:
        st.session_state[visible_saved] = list(st.session_state[visible_key])

    bounds_keys = {v: f"{key}_{hashlib.sha256(v.encode()).hexdigest()[:12]}" for v in variables}
    with st.expander("Réglages des axes Y"):
        visible = st.multiselect(
            "Axes gradués visibles",
            variables,
            max_selections=MAX_VISIBLE_AXES,
            key=visible_key,
            on_change=save_visible,
            help="Sur un petit écran, choisissez un ou deux axes. Chaque courbe garde son échelle.",
        )
        variable = st.selectbox(
            "Variable à régler",
            variables,
            format_func=lambda v: f"{v} ({units[v]})" if units.get(v) else v,
            key=f"series_overlay_edit_{key}",
        )
        variable_key = bounds_keys[variable]
        side_key = f"series_overlay_side_{variable_key}"
        if side_key not in st.session_state:
            st.session_state[side_key] = sides.get(variable, _SIDES[0])
        side = st.radio("Côté", _SIDES, key=side_key, horizontal=True)
        if side == _SIDES[0]:
            sides.pop(variable, None)
        else:
            sides[variable] = side
        st.session_state[sides_key] = sides
        current = y_bounds(variable_key)
    if len(visible) < len(variables):
        st.caption(
            f"{len(visible)} axes gradués pour {len(variables)} variables tracées. "
            "Modifiez les graduations dans « Réglages des axes Y »."
        )
    elif len(visible) > 2:
        st.caption(
            "Sur un petit écran, choisissez un ou deux axes gradués dans « Réglages des axes Y »."
        )
    if current is None:
        return False
    bounds = {v: _saved_bounds(k) for v, k in bounds_keys.items()}
    for v, (low, high) in bounds.items():
        if low is not None and high is not None and low >= high:
            st.error(f"Vérifiez les bornes de {v} dans « Réglages des axes Y ».")
            return False
    return OverlayAxes(bounds, sides, visible)


def apply_overlay_axes(
    figure: go.Figure,
    variables: list[str],
    units: dict[str, str],
    colors: dict[str, str],
    trace_variables: list[str],
    settings: OverlayAxes,
) -> None:
    """Bind every trace of a variable to the same physical scale and time axis."""
    references = {v: ("y" if i == 1 else f"y{i}") for i, v in enumerate(variables, start=1)}
    for trace, variable in zip(figure.data, trace_variables, strict=True):
        trace.yaxis = references[variable]
    sides = {
        v: settings.sides.get(v, "Gauche" if i % 2 == 0 else "Droite")
        for i, v in enumerate(variables)
    }
    left = [v for v in variables if v in settings.visible and sides[v] == "Gauche"]
    right = [v for v in variables if v in settings.visible and sides[v] == "Droite"]
    # Reserve a gutter for each extra axis. All variables share the remaining time domain.
    spacing = 0.105
    start = max(0, len(left) - 1) * spacing
    end = 1.0 - max(0, len(right) - 1) * spacing
    positions = {v: start - i * spacing for i, v in enumerate(left)}
    positions.update({v: end + i * spacing for i, v in enumerate(right)})
    figure.update_xaxes(domain=[start, end])
    for variable, reference in references.items():
        visible = variable in positions
        color = colors[variable]
        unit = units.get(variable)
        title = f"{variable} ({unit})" if unit else variable
        axis: dict[str, object] = {
            "anchor": "free",
            "position": min(1.0, max(0.0, positions.get(variable, start))),
            "side": "left" if sides[variable] == "Gauche" else "right",
            "showticklabels": visible,
            "showline": visible,
            "ticks": "outside" if visible else "",
            "color": color,
            "tickfont": {"size": 11, "color": color},
            "title": {
                "text": escape(title) if visible else "",
                "font": {"size": 12, "color": color},
                "standoff": 3,
            },
            "showgrid": variable == next(iter(settings.visible), None),
            "zeroline": False,
            "automargin": True,
            "fixedrange": False,
            "autorange": True,
        }
        if reference != "y":
            axis["overlaying"] = "y"
        axis.update(axis_range(settings.bounds[variable]))
        figure.update_layout({f"yaxis{reference[1:]}": axis})
    figure.update_layout(margin={"l": 62 if left else 18, "r": 62 if right else 18})
