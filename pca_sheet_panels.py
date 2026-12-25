# ruff: noqa: RUF001
"""Independent PCA results from one fitted model in a composed analysis sheet."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from advanced_pca_view import (
    PCA_TABLE_LABELS,
    SheetPCA,
    prepare_sheet_pca,
    projection_settings,
    render_calculation_tables,
    render_diagnostic_page,
    render_scores,
    render_variance,
)
from analysis_display import AnalysisDisplayStore
from observation_view import ObservationView
from pca_archive_view import (
    render_attach_figures,
    render_investigation_library,
)
from pca_geometry_view import (
    render_biplot,
    render_component_summary,
    render_validation,
    variable_projection,
)
from pca_threshold_view import render_single_indicator
from plant_energy_modeler.sheet_layout import ScoreStyle
from plantmv_ui import st
from plot_view import collect_report_view

__all__ = ["PCA_PANELS", "SheetPCA", "prepare_sheet_pca", "render_pca_panel"]

_REGIMES = {
    "pca_regimes": "Profils de deux ensembles",
    "pca_matched": "Conditions historiques comparables",
    "pca_clusters": "Classification des scores",
    "pca_performance": "Variables de performance",
    "pca_model_comparison": "Comparaison de modèles",
}
_EPISODES = {
    "pca_episodes": "Épisodes de dépassement",
    "pca_contribution_map": "Carte des contributions",
    "pca_drift": "Dérives et corrélations mobiles",
}

_DIAGNOSTICS = {
    "pca_indicators": "Indicateurs T² et SPE",
    "pca_contributions": "Contributions et mesures",
    "pca_inspector": "Inspecteur d’observations",
    "pca_reconstruction": "Reconstruction des mesures",
    **_REGIMES,
    **_EPISODES,
    "pca_report": "Rapport d’investigation",
}

PCA_PANELS = {
    "pca_scores": "Projection des observations (scores)",
    "pca_loadings": "Projection des variables (loadings)",
    "pca_biplot": "Biplot des observations et des variables",
    "pca_t2": "Indicateur T² de Hotelling",
    "pca_spe": "Indicateur SPE",
    "pca_variance": "Résumé du modèle ACP (R² et Q²)",
    "pca_component": "Résumé d’une composante",
    "pca_validation": "Validation du modèle ACP",
    **PCA_TABLE_LABELS,
    **_DIAGNOSTICS,
}


def _score_view(view: ObservationView, groups: list[str] | None) -> ObservationView:
    if groups is None:
        return view
    shown = {name or None for name in groups}
    available = {group.name for group in view.groups.groups} | {None}
    return replace(view, hidden=view.hidden.union(available - shown))


def _projection(
    kind: str,
    context: SheetPCA,
    view: ObservationView,
    display: AnalysisDisplayStore,
    style: ScoreStyle,
) -> None:
    if context.projection.scores.shape[1] < 2:
        st.info("Ce graphique nécessite deux composantes. Vérifiez le rang du modèle ACP.")
        return
    settings = projection_settings(
        context.model,
        context.projection,
        context.reference,
        view,
        display,
        show_quality_tables=(kind == "pca_loadings"),
    )
    if kind == "pca_loadings":
        variable_projection(
            context.model,
            settings.plane,
            settings.axes,
            settings.titles,
            settings.threshold,
            view.key,
            display=display,
        )
    elif kind == "pca_biplot":
        render_biplot(
            context.model,
            context.projection,
            settings.plane,
            settings.axes,
            settings.threshold,
            view,
            context.frame,
            display=display,
        )
    else:
        color = None
        if style.color_mode == "value":
            color = style.color_variable
            if color is None or color not in context.frame:
                st.info(
                    "Choisissez une variable de coloration dans la configuration de cet élément."
                )
                return
            st.caption(
                f"Couleur selon {color}. Le rouge indique les valeurs faibles, le vert les valeurs "
                "élevées et le gris les valeurs manquantes."
            )
        render_scores(
            context.projection,
            settings,
            context.frame,
            context.time,
            _score_view(view, style.groups),
            color,
        )


def render_pca_panel(
    kind: str,
    context: SheetPCA | None,
    view: ObservationView,
    display: AnalysisDisplayStore,
    *,
    score_style: ScoreStyle | None = None,
) -> None:
    if context is None:
        st.info("Vérifiez les données et les paramètres du modèle ACP pour afficher cet élément.")
        return
    view = replace(
        view,
        model_scope=context.model_key,
        visible=view.visible.intersection(context.protocol.analysis_rows, sort=False),
    )
    with collect_report_view() as report:
        if kind in {"pca_scores", "pca_loadings", "pca_biplot"}:
            _projection(kind, context, view, display, score_style or ScoreStyle())
        elif kind in {"pca_t2", "pca_spe"}:
            render_single_indicator(
                "T²" if kind == "pca_t2" else "SPE",
                context.protocol,
                context.projection,
                context.time,
                context.time_label,
                view,
                display,
            )
        elif kind == "pca_variance":
            render_variance(context.validation, view.key)
            from association_view import render_coverage

            render_coverage(
                context.model,
                context.frame,
                context.reference,
                pd.Index(context.protocol.validation_rows),
                display.identity,
            )
        elif kind == "pca_component":
            render_component_summary(
                context.model, context.projection, context.reference, context.time, view, display
            )
        elif kind == "pca_validation":
            render_validation(
                context.model,
                context.projection,
                context.reference,
                pd.Index(context.protocol.validation_rows),
                context.frame,
                context.time,
                view.key,
            )
        elif kind in PCA_TABLE_LABELS:
            render_calculation_tables(
                context.model, context.projection, context.reference, view, kind=kind
            )
        else:
            if kind == "pca_report":
                render_investigation_library(context.workspace, view.key)
            page = _DIAGNOSTICS[kind]
            section = None
            if kind in _REGIMES:
                page, section = "Groupes et régimes", _REGIMES[kind]
            elif kind in _EPISODES:
                page, section = "Épisodes et dérives", _EPISODES[kind]
            render_diagnostic_page(page, context, view, show_heading=False, section=section)
    if kind != "pca_report" and (report.figures or report.tables):
        render_attach_figures(
            context.model_key, context.data_key, PCA_PANELS[kind], report, panel_key=view.key
        )
