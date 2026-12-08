# ruff: noqa: RUF001
"""Render the ordered panels of a worksheet against its shared analysis data."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pandas as pd
import streamlit as st

from analysis_display import AnalysisDisplayStore, panel_display_identity
from observation_view import ObservationView
from other_sheet_panels import OTHER_PANEL_TYPES, render_other_panel
from pca_sheet_panels import PCA_PANELS, prepare_sheet_pca, render_pca_panel
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.preprocessing import PreparedObservations, PreprocessingStep
from plant_energy_modeler.sheet_layout import SheetLayout
from plot_view import bind_plot_view
from series_sheet_panels import SERIES_PANELS, render_series_panel
from sheet_outline import block_anchor, render_sheet_outline

PANEL_CATALOG = {
    "variables": OTHER_PANEL_TYPES["variables"],
    "data": OTHER_PANEL_TYPES["data"],
    **SERIES_PANELS,
    **{
        k: OTHER_PANEL_TYPES[k]
        for k in ("scatter", "quartiles", "correlations", "reference_correlations", "summary")
    },
    **PCA_PANELS,
    **OTHER_PANEL_TYPES,
}


def legacy_panel_kinds(kind: str, mode: str, display: AnalysisDisplayStore) -> list[str]:
    """Show which panels correspond to the current single-view sheet in the catalogue."""
    if kind == "custom":
        return []
    settings = display.settings
    if mode == "Séries temporelles":
        chart = {
            "Vue détaillée": "detail",
            "Superposer les variables (axe Y commun)": "overlay",
        }.get(settings.layout, "grid")
        return [chart, "distribution"]
    if mode == "Statistiques des variables":
        return ["group_statistics" if settings.statistics_by_group else "statistics"]
    if mode == "Corrélations":
        return [
            "reference_correlations" if settings.correlation_view == "reference" else "correlations"
        ]
    if mode == "Diagnostics ACP":
        return ["pca_scores", "pca_loadings", "pca_validation"]
    if mode == "ACP":
        return ["pca_scores", "pca_loadings", "pca_contributions"]
    return [
        {
            "Nuage de points X/Y": "scatter",
            "Diagramme de quartiles": "quartiles",
            "Synthèse": "summary",
            "Modélisation prédictive": "predictive",
            "Surveillance": "monitoring",
        }.get(mode, kind)
    ]


def render_composed_sheet(
    layout: SheetLayout,
    workspace: Path,
    sheet_display: AnalysisDisplayStore,
    view: ObservationView,
    prepared: PreparedObservations,
    *,
    project_frame: pd.DataFrame,
    raw_frame: pd.DataFrame,
    data_key: object,
    steps: list[PreprocessingStep],
    source_label: str,
    preferred_time: str | None,
    live_loader: Callable[[], pd.DataFrame] | None,
) -> None:
    rows = layout.rows()
    if not rows:
        st.info("Cochez un graphique, un tableau ou une analyse dans le catalogue de la feuille.")
        return
    render_sheet_outline(rows)
    view = replace(view, svg_points=sum(map(len, rows)) > 3)
    frame, included = prepared.frame, prepared.rows
    model = None
    if any(block.kind in PCA_PANELS for row in rows for block in row):
        with st.expander("Modèle ACP de la feuille"):
            model = prepare_sheet_pca(
                workspace,
                frame,
                included,
                view,
                data_key=data_key,
                display=sheet_display,
                source_label=source_label,
                model_key=f"sheet_pca_{sheet_display.identity}",
            )

    try:
        for row in rows:
            cells = st.columns(len(row)) if len(row) > 1 else [st.container()]
            for block, cell in zip(row, cells, strict=True):
                identity = panel_display_identity(sheet_display.identity, block.id)
                display = AnalysisDisplayStore(
                    workspace,
                    identity,
                    observation_key=view.key,
                    named=True,
                    series_key=identity,
                    defaults=sheet_display.settings.model_copy(deep=True),
                )
                bind_plot_view(workspace, identity, panel=True)
                panel_view = replace(view, key=identity, selection_scope=view.key)
                with cell:
                    st.subheader(block.title, anchor=block_anchor(block.id))
                    try:
                        if block.kind in PCA_PANELS:
                            render_pca_panel(
                                block.kind,
                                model,
                                panel_view,
                                display,
                                score_style=block.score_style(view.key),
                            )
                        elif block.kind in SERIES_PANELS:
                            render_series_panel(
                                block.kind,
                                frame,
                                view=panel_view,
                                display=display,
                                data_key=data_key,
                                preferred_time=preferred_time,
                                units=frame.attrs.get("plantmv_units", {}),
                                analysis_variables=list(frame.columns),
                            )
                        else:
                            render_other_panel(
                                block.kind,
                                frame,
                                view,
                                display,
                                project_frame=project_frame,
                                root=workspace,
                                raw_frame=raw_frame,
                                prepared=prepared,
                                included=included,
                                data_key=data_key,
                                steps=steps,
                                live_loader=live_loader,
                            )
                    except (PlantEnergyModelerError, ValueError, OSError) as exc:
                        st.error(f"Impossible d’afficher ce panneau ({exc}).")
    finally:
        bind_plot_view(workspace, sheet_display.identity)
