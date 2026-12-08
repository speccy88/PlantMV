# ruff: noqa: RUF001
"""Inspect and control the observation groups displayed on the series charts."""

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


def render_series_inspector(group_project: Path | None, view: ObservationView) -> None:
    if group_project is None:
        return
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
            help="Afficher ou masquer ce groupe dans les filtres d’affichage de l’analyse.",
        )
    render_observation_groups(group_project, view)
