# ruff: noqa: RUF001
"""Navigation between diagnostic questions with a shared selection of source observations."""

from pathlib import Path

import streamlit as st

from analysis_display import AnalysisDisplayStore
from observation_view import ObservationView
from plant_energy_modeler.analysis_sheets import (
    SHEET_LABELS,
    create_sheet,
    list_sheets,
    open_sheet,
)
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.sheet_layout import find_panel_sheet, load_layout

_GOALS = {
    "Repérer un comportement inhabituel": ("Indicateurs T² et SPE", None, None),
    "Examiner une observation": ("Inspecteur d’observations", None, None),
    "Vérifier la mesure d’un capteur": (
        "Reconstruction des mesures",
        "recon_method_{}",
        "Estimation à partir des autres variables",
    ),
    "Comprendre les relations entre variables": (
        "Projections et validation",
        "pca_vcoords_{}",
        "Cercle des corrélations",
    ),
    "Comparer deux conditions": (
        "Groupes et régimes",
        "diag_regimes_{}",
        "Profils de deux ensembles",
    ),
    "Identifier des régimes d’exploitation": (
        "Groupes et régimes",
        "diag_regimes_{}",
        "Classification des scores",
    ),
    "Rechercher une dérive progressive": (
        "Épisodes et dérives",
        "diag_episode_{}_panel",
        "Dérives et corrélations mobiles",
    ),
    "Étudier une variable de performance": (
        "Groupes et régimes",
        "diag_regimes_{}",
        "Variables de performance",
    ),
    "Consigner les résultats": ("Rapport d’investigation", None, None),
}


def render_diagnostic_navigation(view: ObservationView) -> None:
    page_key = f"diag_page_{view.key}"
    pending = st.session_state.pop(f"open_inspector_{view.key}", False)
    if pending:
        st.session_state[page_key] = "Inspecteur d’observations"
    if st.session_state.pop(f"open_report_{view.key}", False):
        st.session_state[page_key] = "Rapport d’investigation"
    with st.expander("Choisir une analyse selon l’objectif"):
        goal = st.selectbox(
            "Objectif de l’investigation", list(_GOALS), key=f"diag_goal_{view.key}"
        )

        def navigate() -> None:
            page, field, value = _GOALS[goal]
            st.session_state[page_key] = page
            if field:
                st.session_state[field.format(view.key)] = value

        st.button(
            "Ouvrir la vue correspondante", key=f"diag_navigate_{view.key}", on_click=navigate
        )
    if view.selection and st.session_state.get(page_key) != "Inspecteur d’observations":
        st.button(
            "Examiner la sélection dans l’inspecteur",
            key=f"diag_inspect_{view.key}",
            on_click=lambda: st.session_state.update({page_key: "Inspecteur d’observations"}),
        )


def render_inspector_link(
    workspace: Path,
    display: AnalysisDisplayStore,
    variable_key: str,
    view: ObservationView,
    variables: list[str] | None,
) -> None:
    if not view.selection or not st.button(
        "Ouvrir l’inspecteur ACP pour la sélection",
        help="Ouvre une feuille Diagnostics ACP à la même étape de préparation.",
        key=f"open_diagnostic_selection_{view.key}",
    ):
        return
    try:
        dest = find_panel_sheet(workspace, "pca_inspector", "diagnostics")
        if dest is None:
            names = {s.name.casefold() for s in list_sheets(workspace)}
            name = base = SHEET_LABELS["diagnostics"]
            suffix = 2
            while name.casefold() in names:
                name = f"{base} ({suffix})"
                suffix += 1
            dest = create_sheet(workspace, name, "diagnostics")
        else:
            open_sheet(workspace, dest.id)
        target = AnalysisDisplayStore(
            workspace,
            dest.presentation_identity(variable_key),
            observation_key=view.key,
            named=True,
        )
        settings = display.settings
        target.save(
            stage=settings.stage,
            intermediate=settings.intermediate,
            intermediate_anchor=settings.intermediate_anchor,
            intermediate_label=settings.intermediate_label,
        )
    except (OSError, ValueError, PlantEnergyModelerError) as exc:
        st.error(str(exc))
        return
    if load_layout(workspace, dest.id) is None:
        if variables:
            st.session_state[f"diag_origin_variables_{view.key}"] = variables
        st.session_state[f"open_inspector_{view.key}"] = True
    st.rerun()
