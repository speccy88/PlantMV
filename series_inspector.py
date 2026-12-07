"""Navigate the displayed series and control shared observation group visibility."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import streamlit as st

from observation_view import ObservationView, render_observation_groups
from plant_energy_modeler.display_filters import update_display_filters

_SYMBOLS = {
    "circle": "●",
    "square": "■",
    "diamond": "◆",
    "triangle-up": "▲",
    "cross": "✚",
    "x": "x",
}


def _chart_navigation(series_key: str) -> None:
    clock = st.session_state.get(f"series_clock_{series_key}")
    if not clock:
        return
    stem = sha256(f"{series_key}/{clock}".encode()).hexdigest()[:12]
    variables = st.session_state.get(f"series_variables_saved_{stem}", [])
    if not variables:
        return
    options = [("grid", "Grille des variables"), *(("detail", name) for name in variables)]
    if len(variables) > 1:
        options.append(("overlay", "Superposition"))
    mode = st.session_state.get("series_layout", "Grille des variables")
    active = st.session_state.get(f"series_detail_saved_{stem}", variables[0])
    if mode == "Vue détaillée" and active in variables:
        current = ("detail", active)
    elif mode.startswith("Superposer") and len(variables) > 1:
        current = ("overlay", "Superposition")
    else:
        current = options[0]
    key = f"series_sheet_navigation_{stem}"
    if st.session_state.get(key) != current:
        st.session_state[key] = current

    def select_sheet() -> None:
        kind, name = st.session_state[key]
        if kind == "detail":
            st.session_state[f"series_detail_{stem}"] = name
            st.session_state[f"series_detail_saved_{stem}"] = name
        layouts = {
            "grid": "Grille des variables",
            "detail": "Vue détaillée",
            "overlay": "Superposer les variables (axe Y commun)",
        }
        st.session_state["series_layout"] = layouts[kind]

    st.selectbox(
        "Graphique affiché",
        options,
        index=None,
        key=key,
        format_func=lambda item: item[1],
        on_change=select_sheet,
    )


def render_series_inspector(
    group_project: Path | None, view: ObservationView, *, series_key: str | None = None
) -> None:
    if group_project is None:
        return
    _chart_navigation(series_key if series_key is not None else view.key)
    st.markdown("##### Groupes")
    selector = f"observation_hidden_{view.key}"
    hidden = set(st.session_state.get(selector, []))
    display = [
        (None, "#246c99", "circle"),
        *((g.name, g.color, g.marker) for g in view.groups.groups),
    ]

    def change_visibility(name: str | None, key: str) -> None:
        current = list(st.session_state.get(selector, []))
        if st.session_state[key]:
            current = [group for group in current if group != name]
        elif name not in current:
            current.append(name)
        st.session_state[selector] = current
        update_display_filters(
            group_project, view.key, lambda filters: filters.model_copy(update={"hidden": current})
        )

    for name, color, symbol in display:
        key = f"series_group_visible_{view.key}_{sha256(repr(name).encode()).hexdigest()[:12]}"
        visible = name not in hidden
        if st.session_state.get(key) != visible:
            st.session_state[key] = visible
        marker, control = st.columns([0.12, 0.88], gap=None, vertical_alignment="center")
        marker.html(f'<span style="color:{color}" aria-hidden="true">{_SYMBOLS[symbol]}</span>')
        control.checkbox(
            name or "Sans groupe",
            key=key,
            on_change=change_visibility,
            args=(name, key),
            help="Afficher les observations de ce groupe.",
        )
    render_observation_groups(group_project, view)
