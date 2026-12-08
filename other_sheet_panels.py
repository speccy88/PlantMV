# ruff: noqa: RUF001
"""Data, correlation, prediction and monitoring panels for an analysis sheet."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import streamlit as st

from analysis_display import AnalysisDisplayStore
from observation_view import ObservationView
from plant_energy_modeler.exploration_transforms import FillMissing, TimeShift
from plant_energy_modeler.preprocessing import PreparedObservations, PreprocessingStep
from plant_energy_modeler.variable_catalog import variable_catalog

_MONITORING_MODES = {
    "monitoring": "Concevoir une vue",
    "monitoring_run": "Démarrer une vue",
    "maintenance": "Référence de fonctionnement sain",
}
OTHER_PANEL_TYPES = {
    "variables": "Catalogue des variables",
    "data": "Tableau des données",
    "correlations": "Matrice de corrélations",
    "reference_correlations": "Corrélations par variable de référence",
    "scatter": "Nuage de points X/Y",
    "quartiles": "Diagrammes de quartiles",
    "summary": "Synthèse de l’analyse",
    "predictive": "Estimation tabulaire",
    "forecast": "Prévision chronologique",
    "monitoring": "Conception d’une vue de surveillance",
    "monitoring_run": "Lecture d’une vue de surveillance",
    "maintenance": "Référence de fonctionnement sain",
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
    included: pd.Index,
    data_key: object,
    steps: list[PreprocessingStep],
    live_loader: Callable[[], pd.DataFrame] | None = None,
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
    elif kind in {"predictive", "forecast", *_MONITORING_MODES}:
        retrospective = any(
            (isinstance(op, TimeShift) and op.minutes < 0)
            or (isinstance(op, FillMissing) and op.method == "linear")
            for op in steps
        )
        if retrospective:
            st.warning(
                "Une étape utilise des mesures ultérieures. Les résultats de cette branche "
                "s’interprètent en rétrospective. Pour évaluer une prévision ou utiliser la "
                "surveillance directe, choisissez les données brutes ou une préparation qui "
                "utilise seulement les mesures disponibles à la date de prévision."
            )
        if kind in _MONITORING_MODES:
            from monitoring_view import render_monitoring

            render_monitoring(
                root,
                frame,
                source_key=key,
                mode=_MONITORING_MODES[kind],
                live_loader=None if retrospective else live_loader,
                source_rows=view.visible,
                selected_rows=view.selection,
            )
        else:
            from predictive_view import render_predictive

            render_predictive(
                frame,
                included,
                view,
                root=root,
                data_key=data_key,
                presentation_id=key,
                measured_source=raw_frame,
                steps=steps,
                section=kind,
            )
    else:
        raise ValueError(f"Type de panneau inconnu ({kind}).")
