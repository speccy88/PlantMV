"""Select and create named work sheets belonging to the active project analysis."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from plant_energy_modeler.analysis_sheets import (
    SHEET_LABELS,
    AnalysisSheet,
    create_sheet,
    get_active_sheet,
    list_sheets,
    open_sheet,
)
from plant_energy_modeler.errors import PlantEnergyModelerError


def render_sheet_picker(workspace: Path, *, key: str) -> AnalysisSheet:
    active = get_active_sheet(workspace)
    names = {sheet.id: sheet.name for sheet in list_sheets(workspace)}
    selection = f"sheet_active_{key}"
    new_sheet = f"sheet_new_{key}"
    open_error = f"sheet_open_error_{key}"
    if st.session_state.get(selection) != active.id:
        st.session_state[selection] = active.id

    def select_sheet() -> None:
        try:
            open_sheet(workspace, st.session_state[selection])
        except (PlantEnergyModelerError, OSError, ValueError) as exc:
            st.session_state[open_error] = str(exc)
        else:
            st.session_state.pop(new_sheet, None)

    selector, action = st.columns([3, 1], vertical_alignment="bottom")
    selector.selectbox(
        "Feuille active",
        list(names),
        index=None,
        key=selection,
        format_func=names.__getitem__,
        on_change=select_sheet,
        help="Choisissez la feuille de travail à ouvrir dans cette analyse.",
    )
    if action.button("Nouvelle feuille", key=f"sheet_add_{key}", width="stretch"):
        st.session_state[new_sheet] = True
    if message := st.session_state.pop(open_error, None):
        st.error(message)
    if not st.session_state.get(new_sheet):
        return active

    with st.form(f"sheet_create_{key}"):
        name = st.text_input("Nom de la feuille", max_chars=150, key=f"sheet_name_{key}")
        kind = st.selectbox(
            "Type de feuille",
            list(SHEET_LABELS),
            format_func=SHEET_LABELS.__getitem__,
            key=f"sheet_kind_{key}",
        )
        create, cancel = st.columns(2)
        submit = create.form_submit_button("Créer la feuille", type="primary", width="stretch")
        dismiss = cancel.form_submit_button("Annuler", width="stretch")
    if dismiss:
        st.session_state.pop(new_sheet, None)
        st.rerun()
    if submit:
        if not name.strip():
            st.error("Saisissez un nom de feuille.")
            return active
        try:
            create_sheet(workspace, name, kind)
        except (PlantEnergyModelerError, OSError, ValueError) as exc:
            st.error(str(exc))
        else:
            st.session_state.pop(new_sheet, None)
            st.rerun()
    return active
