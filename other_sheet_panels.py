# ruff: noqa: RUF001
"""Data, correlation and statistics panels for an analysis sheet."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis_display import AnalysisDisplayStore
from observation_view import ObservationView
from plant_energy_modeler.preprocessing import PreparedObservations
from plant_energy_modeler.variable_catalog import variable_catalog
from plantmv_ui import st

OTHER_PANEL_TYPES = {
    "variables": "Catalogue des variables",
    "data": "Tableau des données",
    "correlations": "Matrice de corrélations",
    "reference_correlations": "Corrélations par variable de référence",
    "scatter": "Nuage de points X/Y",
    "quartiles": "Diagrammes de quartiles",
    "summary": "Synthèse de l’analyse",
}


def _data_table(frame: pd.DataFrame, view: ObservationView, key: str) -> None:
    table = frame.iloc[view.visible].copy()
    st.caption(f"{len(table):,} observations · {len(table.columns)} colonnes")
    group_column = "Groupe"
    while group_column in table:
        group_column += " (analyse)"
    table.insert(0, group_column, view.labels(view.visible).array)
    st.dataframe(
        table,
        width="stretch",
        height=530,
        hide_index=True,
        key=f"observations_{key}",
        column_config={
            group_column: st.column_config.TextColumn(
                pinned=True, help="Les appartenances multiples sont séparées par « · »."
            )
        },
    )


def render_other_panel(
    kind: str,
    frame: pd.DataFrame,
    view: ObservationView,
    display: AnalysisDisplayStore,
    *,
    project_frame: pd.DataFrame,
    root: Path,
    raw_frame: pd.DataFrame,
    prepared: PreparedObservations,
) -> None:
    """Render one block with its own controls and the analysis observation identities."""
    key = display.identity
    if kind == "variables":
        st.dataframe(
            variable_catalog(frame.iloc[view.visible]).reset_index(),
            width="stretch",
            hide_index=True,
            height=530,
            key=f"catalogue_{key}",
        )
    elif kind == "data":
        _data_table(frame, view, key)
    elif kind in {"correlations", "reference_correlations"}:
        from correlation_view import render_correlations

        render_correlations(
            frame,
            view,
            display,
            project_frame=project_frame,
            mode="matrix" if kind == "correlations" else "reference",
        )
    elif kind == "scatter":
        from scatter_view import render_scatter

        render_scatter(frame, view, display, show_title=False)
    elif kind == "quartiles":
        from quartiles_view import render_quartiles

        render_quartiles(frame, view, display, project_frame=project_frame, show_title=False)
    elif kind == "summary":
        from preprocessing_view import render_summary

        render_summary(root, raw_frame, prepared, view, presentation_id=key)
    else:
        raise ValueError(f"Type de panneau inconnu ({kind}).")
