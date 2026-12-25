"""Shared variable search, statistical preview and batch selection widgets."""

from __future__ import annotations

import pandas as pd

from plant_energy_modeler.variable_catalog import matching_variables
from plantmv_ui import st


def select_from_catalog(
    catalog: pd.DataFrame,
    *,
    key: str,
    widget_key: str,
    label: str,
    defaults: list[str],
    select_all_key: str | None = None,
) -> list[str]:
    kinds = catalog["Type"].drop_duplicates().tolist()
    controls = st.columns([2, 1, 1] if len(kinds) > 1 else [2, 1])
    query = controls[0].text_input("Rechercher par nom", key=f"{key}_query", placeholder="Ex. FIC")
    kind = "Tous"
    if len(kinds) > 1:
        kind = controls[1].selectbox("Type de variable", ["Tous", *kinds], key=f"{key}_kind")
    availability = controls[-1].selectbox(
        "Disponibilité",
        ["Toutes", "Avec données", "Complètes", "Partielles", "Sans données"],
        key=f"{key}_availability",
    )
    matches = matching_variables(catalog, query, kind, availability)
    available = catalog.index.tolist()
    found = matches.index.tolist()
    previous = st.session_state.get(widget_key, defaults)
    selected = [name for name in previous if name in catalog.index]
    if widget_key not in st.session_state or previous != selected:
        st.session_state[widget_key] = selected

    left, right = st.columns([1.65, 1], gap="medium")
    left.markdown("#### Variables disponibles")
    left.caption(f"{len(found)} / {len(available)} variables")
    unfiltered = not query.strip() and kind == "Tous" and availability == "Toutes"
    action = (
        "Toutes les variables" if select_all_key and unfiltered else "Ajouter les correspondances"
    )
    actions = left.container(horizontal=True)
    if actions.button(action, key=select_all_key or f"{key}_add_results", disabled=not found):
        st.session_state[widget_key] = list(dict.fromkeys([*selected, *found]))
        selected = st.session_state[widget_key]
    if not unfiltered:
        found_set = set(found)
        if actions.button(
            "Retirer les correspondances",
            key=f"{key}_remove_results",
            disabled=not found_set.intersection(selected),
        ):
            selected = [name for name in selected if name not in found_set]
            st.session_state[widget_key] = selected
    right.markdown("#### Variables sélectionnées")
    choices = set(found).union(selected)
    chosen = right.multiselect(
        label,
        [name for name in available if name in choices],
        key=widget_key,
        placeholder="Sélectionner des variables",
    )
    st.dataframe(
        matches.reset_index(),
        hide_index=True,
        height=212,
        width="stretch",
        column_config={
            "Variable": st.column_config.TextColumn(pinned=True),
            "Observations": st.column_config.NumberColumn(
                help="Nombre de valeurs renseignées et finies pour les mesures numériques."
            ),
            "Écart-type": st.column_config.NumberColumn(help="Écart-type de l'échantillon."),
        },
    )
    return chosen
