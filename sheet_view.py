"""Select and create named work sheets belonging to the active project analysis."""

from __future__ import annotations

from pathlib import Path

from name_suggestions import available_name, refresh_name
from plant_energy_modeler.analysis_sheets import (
    SHEET_LABELS,
    AnalysisSheet,
    create_sheet,
    get_active_sheet,
    list_sheets,
    open_sheet,
)
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.sheet_layout import find_panel_sheet, load_layout
from plantmv_ui import st
from sheet_help_view import render_sheet_help


def render_group_grid_link(workspace: Path, *, key: str) -> None:
    grid = find_panel_sheet(workspace, "grid", "grid")
    label = (
        f"Ouvrir la grille « {grid.name} »"
        if grid
        else "Créer une grille pour examiner les groupes"
    )
    if not st.button(
        label,
        key=f"group_grid_{key}",
        help="Retrouvez les mêmes observations sur chaque série temporelle de cette analyse.",
    ):
        return
    try:
        if grid:
            open_sheet(workspace, grid.id)
        else:
            name = available_name(SHEET_LABELS["grid"], (s.name for s in list_sheets(workspace)))
            create_sheet(workspace, name, "grid")
    except (PlantEnergyModelerError, OSError, ValueError) as exc:
        st.error(str(exc))
        return
    st.rerun()


def render_sheet_picker(workspace: Path, *, key: str) -> AnalysisSheet:
    active = get_active_sheet(workspace)
    sheets = list_sheets(workspace)
    available = {}
    for sheet in sheets:
        if sheet.kind not in SHEET_LABELS:
            layout = load_layout(workspace, sheet.id)
            if layout is None or all(b.belongs_to_workspace for b in layout.blocks):
                continue
            sheet = sheet.model_copy(update={"kind": "custom"})
        available[sheet.id] = sheet
    if active.id not in available:
        open_sheet(workspace, "main")
        active = available["main"]
    else:
        active = available[active.id]
    names = {sheet.id: sheet.name for sheet in available.values()}
    selection = f"sheet_active_{key}"
    last_active = f"sheet_last_active_{key}"
    new_sheet = f"sheet_new_{key}"
    open_error = f"sheet_open_error_{key}"
    # Seed a missing picker, or follow a catalog change such as sheet creation.
    # Otherwise leave the incoming widget value intact for this render.
    if (
        st.session_state.get(last_active) != active.id
        or st.session_state.get(selection) not in names
    ):
        st.session_state[selection] = active.id

    selector, action = st.columns([3, 1], vertical_alignment="bottom")
    selected_id = selector.selectbox(
        "Feuille active",
        list(names),
        index=None,
        key=selection,
        format_func=names.__getitem__,
        help=(
            "Chaque feuille conserve ses graphiques, ses tableaux et leurs réglages. Les "
            "groupes et les étapes de prétraitement sont partagés entre les feuilles de cette "
            "analyse."
        ),
    )
    if selected_id in names and selected_id != active.id:
        try:
            open_sheet(workspace, selected_id)
            active = available[selected_id]
        except (PlantEnergyModelerError, OSError, ValueError) as exc:
            st.session_state[open_error] = str(exc)
            st.session_state.pop(last_active, None)
            st.rerun()
        st.session_state.pop(new_sheet, None)
    st.session_state[last_active] = active.id
    if action.button("Nouvelle feuille", key=f"sheet_add_{key}", width="stretch"):
        st.session_state[new_sheet] = True
    if message := st.session_state.pop(open_error, None):
        st.error(message)
    if not st.session_state.get(new_sheet):
        return active

    name_key = f"sheet_name_{key}"
    with st.container(border=True):
        type_field, name_field = st.columns(2)
        kind = type_field.selectbox(
            "Type de feuille",
            list(SHEET_LABELS),
            format_func=SHEET_LABELS.__getitem__,
            key=f"sheet_kind_{key}",
            help="Survolez un type ou parcourez la liste avec les flèches pour voir son aperçu. "
            "Sur écran tactile, touchez un type pour afficher son aperçu sous la liste.",
        )
        base = "Feuille" if kind == "custom" else SHEET_LABELS[kind]
        suggested = available_name(
            base, (sheet.name for sheet in sheets), numbered=kind == "custom"
        )
        refresh_name(name_key, suggested)
        name = name_field.text_input(
            "Nom de la feuille",
            max_chars=150,
            key=name_key,
            help="Le nom proposé suit le type de feuille. Modifiez-le pour préciser votre analyse.",
        )
        render_sheet_help(key, kind)
        create, cancel = st.columns(2)
        submit = create.button("Créer la feuille", type="primary", width="stretch")
        dismiss = cancel.button("Annuler", width="stretch")
    if dismiss:
        st.session_state.pop(new_sheet, None)
        st.rerun()
    if submit:
        name = name.strip() or suggested
        try:
            create_sheet(workspace, name, kind)
        except (PlantEnergyModelerError, OSError, ValueError) as exc:
            st.error(str(exc))
        else:
            st.session_state.pop(new_sheet, None)
            st.rerun()
    return active
