# ruff: noqa: RUF001
"""Projection geometry and validation controls for diagnostic PCA sheets."""

from __future__ import annotations

import hashlib
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analysis_display import AnalysisDisplayStore
from observation_view import ObservationView, add_observation_points, draw_selectable
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.exercise_pca import (
    DiagnosticProjection,
    ExploratoryPCA,
    component_validation,
)
from plant_energy_modeler.pca_geometry import (
    ProjectionPlane,
    biplot_coordinates,
    component_sensitivity,
    spectrum_diagnostics,
    validation_blocks,
)
from plot_view import diagnostic_table, display_plotly

_MODES = {
    "Symétrique": 0.5,
    "Distances des observations": 1.0,
    "Relations entre les variables": 0.0,
}


def component_display_names(
    model: ExploratoryPCA,
    display: AnalysisDisplayStore | None,
) -> dict[str, str]:
    if display is None:
        return {}
    digest = hashlib.sha256(model.model_dump_json().encode()).hexdigest()
    return {
        cp: f"{cp} · {escape(name)}"
        for cp, name in display.settings.component_names.get(digest, {}).items()
    }


def variable_projection(
    model: ExploratoryPCA,
    plane: ProjectionPlane,
    axes: tuple[str, str],
    titles: tuple[str, str],
    threshold: float,
    key: str,
    display: AnalysisDisplayStore | None = None,
) -> None:
    circle = (
        st.radio(
            "Coordonnées des variables",
            ["Vecteurs propres", "Cercle des corrélations"],
            index=int(display.settings.pca_correlation_circle) if display else 0,
            horizontal=True,
            key=f"pca_vcoords_{key}",
        )
        == "Cercle des corrélations"
    )
    if display and circle != display.settings.pca_correlation_circle:
        display.save(pca_correlation_circle=circle)
    if circle:
        coordinates = plane.correlations
    else:
        positions = [int(axis[2:]) - 1 for axis in axes]
        coordinates = pd.DataFrame(
            np.asarray(model.loadings)[:, positions], index=model.variables, columns=list(axes)
        )
    keep = plane.variable_quality.ge(threshold)
    coordinates = coordinates.loc[keep]
    fig = go.Figure()
    if circle:
        angle = np.linspace(0, 2 * np.pi, 181)
        fig.add_scatter(
            x=np.cos(angle),
            y=np.sin(angle),
            mode="lines",
            hoverinfo="skip",
            showlegend=False,
            line={"color": "#a0a9b0", "width": 1},
        )
        x, y = [], []
        for a, b in coordinates.itertuples(index=False, name=None):
            x.extend([0, a, None])
            y.extend([0, b, None])
        fig.add_scatter(
            x=x,
            y=y,
            mode="lines",
            hoverinfo="skip",
            showlegend=False,
            line={"width": 1, "color": "#7990a3"},
        )
    fig.add_scatter(
        x=coordinates[axes[0]],
        y=coordinates[axes[1]],
        text=[escape(str(v)) for v in coordinates.index],
        customdata=plane.variable_quality[keep],
        mode="markers+text",
        textposition="top center",
        showlegend=False,
        marker={"color": "#146692", "size": 7},
        cliponaxis=False,
        hovertemplate=f"%{{text}}<br>{axes[0]} %{{x:.6g}}<br>{axes[1]} %{{y:.6g}}"
        "<br>Cos² dans le plan %{customdata:.3f}<extra></extra>",
    )
    fig.update_layout(
        xaxis_title=titles[0],
        yaxis_title=titles[1],
        height=370,
        margin={"l": 40, "r": 40, "t": 30, "b": 30},
    )
    if circle:
        fig.update_xaxes(range=[-1.12, 1.12], constrain="domain")
        fig.update_yaxes(range=[-1.12, 1.12], scaleanchor="x", scaleratio=1, constrain="domain")
    else:
        for axis, component in zip(("xaxis", "yaxis"), axes, strict=True):
            maximum = coordinates[component].abs().max()
            extent = 1.2 * float(maximum) if pd.notna(maximum) and maximum > 0 else 1.0
            fig.update_layout({axis: {"range": [-extent, extent]}})
    origin = {"zeroline": True, "zerolinewidth": 2, "zerolinecolor": "#58697a"}
    fig.update_xaxes(**origin)
    fig.update_yaxes(**origin)
    first, second = axes
    display_plotly(
        fig,
        key=f"advanced_{'circle' if circle else 'loadings'}_{key}_{first}_{second}",
        numeric_axes=None if circle else axes,
    )
    if circle:
        st.caption(
            "Les coordonnées sont les corrélations avec les deux composantes. Pour les variables "
            "proches du cercle, des directions voisines indiquent une association positive, "
            "des directions opposées une association négative. Une flèche courte limite la lecture."
        )


def render_biplot(
    model: ExploratoryPCA,
    projection: DiagnosticProjection,
    plane: ProjectionPlane,
    axes: tuple[str, str],
    threshold: float,
    view: ObservationView,
    frame: pd.DataFrame,
    display: AnalysisDisplayStore | None = None,
) -> None:
    key = view.key
    modes = list(_MODES)
    convention = st.selectbox(
        "Échelle du biplot",
        modes,
        index=modes.index(display.settings.pca_biplot_scale) if display else 0,
        key=f"pca_scaling_{key}",
    )
    alpha = _MODES[convention]
    st.caption(
        f"α = {alpha:g}. Le produit scalaire d’un point et d’une flèche donne la mesure "
        "centrée-réduite reconstruite dans ce plan. α = 1 conserve les distances des scores, "
        "α = 0 représente les relations entre variables et α = 0,5 partage l’échelle."
    )
    eligible = plane.variable_quality[plane.variable_quality.ge(threshold)].sort_values(
        ascending=False, kind="stable"
    )
    saved_variables = display.settings.pca_biplot_variables if display else None
    available = eligible.index.tolist()
    shown = st.multiselect(
        "Variables du biplot",
        available,
        default=available
        if saved_variables is None
        else [v for v in saved_variables if v in eligible],
        key=f"pca_vectors_{key}_{axes[0]}_{axes[1]}",
    )
    max_count = st.number_input(
        "Nombre maximal de flèches par qualité décroissante",
        min_value=1,
        max_value=len(model.variables),
        value=min(len(model.variables), display.settings.pca_biplot_arrows if display else 8),
        key=f"pca_arrows_{key}",
    )
    if display:
        # Keep an explicit choice when all currently eligible arrows were selected.
        # The default of None includes new variables after a model or quality-filter change.
        chosen = (
            None
            if saved_variables is None and shown == available
            else [
                *[v for v in saved_variables or () if v not in eligible],
                *shown,
            ]
        )
        display.save(
            pca_biplot_variables=chosen, pca_biplot_scale=convention, pca_biplot_arrows=max_count
        )
    scores, vectors = biplot_coordinates(model, projection.scores, axes, alpha)
    quality = plane.observation_quality.reindex(scores.index)
    keep = (quality.ge(threshold) | (quality.isna() & (threshold == 0))) & scores.index.isin(
        view.visible
    )
    points = scores.loc[keep].set_axis(["x", "y"], axis=1)
    points["info"] = [
        f"Observation {idx + 1}<br>Cos² dans le plan {q:.3f}"
        if pd.notna(q)
        else f"Observation {idx + 1}<br>Cos² indéterminé"
        for idx, q in quality[keep].items()
    ]
    fig = go.Figure()
    add_observation_points(fig, points, view, name="Sans groupe")
    names = eligible[eligible.index.isin(shown)].head(max_count).index
    for x, y in vectors.loc[names].itertuples(index=False, name=None):
        fig.add_annotation(
            x=x,
            y=y,
            ax=0,
            ay=0,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            arrowcolor="#a14926",
            arrowwidth=1.5,
            arrowhead=2,
            arrowsize=1,
        )
    fig.add_scatter(
        x=vectors.loc[names, axes[0]],
        y=vectors.loc[names, axes[1]],
        text=[escape(str(n)) for n in names],
        textposition="top center",
        mode="text",
        name="Variables",
        showlegend=False,
        hovertemplate="%{text}<extra></extra>",
    )
    fig.update_layout(height=500, xaxis_title=axes[0], yaxis_title=axes[1])
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    draw_selectable(fig, view, key=f"pca_biplot_{axes[0]}_{axes[1]}")
    if view.selection:
        rows = scores.index[scores.index.isin(view.selection)]
        diagnostic_table(
            frame.loc[rows, model.variables].set_axis(rows + 1).rename_axis("Observation")
        )


def render_component_summary(
    model: ExploratoryPCA,
    projection: DiagnosticProjection,
    ref: pd.Index,
    time: pd.Series,
    view: ObservationView,
    display: AnalysisDisplayStore | None,
) -> None:
    digest = hashlib.sha256(model.model_dump_json().encode()).hexdigest()
    key = f"{display.series_key if display else view.key}_{digest[:12]}"
    labels = display.settings.component_names.get(digest, {}) if display else {}
    component = st.selectbox(
        "Composante à examiner",
        projection.scores.columns.tolist(),
        format_func=lambda cp: f"{cp} · {labels[cp]}" if cp in labels else cp,
        key=f"pca_describe_{key}",
    )
    if display:
        name = st.text_input(
            f"Nom descriptif de {component}",
            value=labels.get(component, ""),
            max_chars=100,
            key=f"pca_cpname_{key}_{component}",
            help="Cette annotation est conservée pour ce modèle dans la feuille.",
        ).strip()
        if name != labels.get(component, ""):
            updated = {**labels}
            if name:
                updated[component] = name
            else:
                updated.pop(component, None)
            display.save(component_names={**display.settings.component_names, digest: updated})
            st.rerun()
    idx = int(component[2:]) - 1
    weights = pd.Series(np.asarray(model.loadings)[:, idx], index=model.variables)
    table = pd.DataFrame(
        {
            "Coefficient": weights,
            "Contribution (%)": 100 * weights.pow(2),
            "Cos² sur la composante": weights.pow(2) * model.eigenvalues[idx],
        }
    ).sort_values("Contribution (%)", ascending=False, kind="stable")
    proportion = 100 * model.eigenvalues[idx] / sum(model.eigenvalues)
    st.write(f"{component} représente {proportion:.2f} % de la variance de la référence.")
    for positive, title in ((True, "Direction positive"), (False, "Direction négative")):
        subset = table.loc[table["Coefficient"].gt(0) if positive else table["Coefficient"].lt(0)]
        if len(subset):
            st.text(f"{title} · " + ", ".join(subset.index[:3]))
    diagnostic_table(table.rename_axis("Variable"), width="stretch")
    scores = projection.scores[component]
    shown = scores.index[scores.index.isin(view.visible)]
    fig = go.Figure()
    fig.add_histogram(x=scores.loc[ref], name="Apprentissage", opacity=0.6, histnorm="probability")
    fig.add_histogram(x=scores.loc[shown], name="Affichage", opacity=0.6, histnorm="probability")
    fig.update_layout(barmode="overlay", xaxis_title=f"Score {component}", yaxis_title="Proportion")
    display_plotly(fig, key=f"pca_score_hist_{key}_{component}")
    if pd.api.types.is_datetime64_any_dtype(time):
        points = pd.DataFrame({"x": time.reindex(shown), "y": scores.loc[shown]}).dropna()
        points["info"] = [
            f"Observation {i + 1}<br>{t}<br>{component} {v:.5g}" for i, (t, v) in points.iterrows()
        ]
        fig = go.Figure()
        add_observation_points(fig, points, view, name="Sans groupe")
        fig.update_layout(xaxis_title=time.name, yaxis_title=f"Score {component}")
        draw_selectable(fig, view, key=f"pca_score_trend_{component}")


def render_validation(
    model: ExploratoryPCA,
    projection: DiagnosticProjection,
    ref: pd.Index,
    validation_rows: pd.Index | None,
    frame: pd.DataFrame,
    time: pd.Series,
    key: str,
) -> None:
    spectrum, rank, cond = spectrum_diagnostics(model)
    st.write(
        f"La référence contient {model.training_rows} observations complètes pour "
        f"{len(model.variables)} variables. Le rang numérique est {rank}. "
        f"Le nombre de conditionnement de la matrice centrée-réduite vaut "
        f"{format(cond, '.4g') if np.isfinite(cond) else '∞'}."
    )
    constants = [
        str(name)
        for name, series in frame.loc[ref].items()
        if name not in model.variables
        and pd.api.types.is_numeric_dtype(series)
        and series.nunique(dropna=True) == 1
    ]
    outside = [str(name) for name in frame if name not in model.variables]
    st.caption(
        f"{len(outside)} colonnes hors du modèle. Variables numériques constantes sur "
        f"l’apprentissage parmi ces colonnes ({len(constants)}) · "
        + (", ".join(constants) or "aucune")
    )
    fig = go.Figure(
        go.Scatter(
            x=spectrum["Composante"],
            y=spectrum["Valeur propre"],
            mode="markers+lines",
            name="Valeur propre",
        )
    )
    fig.update_layout(xaxis_title="Composante", yaxis_title="Valeur propre", height=270)
    display_plotly(fig, key=f"pca_scree_{key}")
    diagnostic_table(spectrum, hide_index=True, width="stretch")
    st.caption(
        "Une faible valeur propre ou un conditionnement élevé signale des directions peu "
        "indépendantes. Avec trop peu de composantes, des variations de la référence restent "
        "dans le SPE. Avec trop de composantes, le modèle peut reproduire du bruit. Conserver "
        "tout l’espace des variables annule le SPE à la précision numérique près."
    )
    if validation_rows is not None and len(validation_rows):
        try:
            comparison = component_sensitivity(model, projection, ref, validation_rows)
        except PlantEnergyModelerError as exc:
            st.warning(str(exc))
        else:
            st.markdown("##### Sensibilité au nombre de composantes sur la validation indépendante")
            diagnostic_table(comparison, hide_index=True, width="stretch")
            rows = validation_rows.intersection(projection.scores.index)
            errors = projection.spe_contributions.loc[rows] ** 0.5 * model.scale
            diagnostic_table(
                pd.DataFrame(
                    {
                        "MAE (unité de la mesure)": errors.mean(),
                        "RMSE (unité de la mesure)": errors.pow(2).mean().pow(0.5),
                    }
                ).rename_axis("Variable")
            )
    else:
        st.caption("Définissez des observations de validation distinctes pour comparer les rangs.")
    timed = pd.api.types.is_datetime64_any_dtype(time)
    options = (["Chronologique à origine croissante"] if timed else []) + [
        "Observations indépendantes",
        "Lots entiers",
    ]
    mode = st.selectbox("Plan de validation croisée", options, key=f"pca_cv_plan_{key}")
    batch = None
    if mode == "Lots entiers":
        batch = st.selectbox(
            "Colonne identifiant le lot",
            frame.columns.tolist(),
            index=None,
            key=f"pca_cv_batch_{key}",
        )
    st.caption(
        "Chaque pli apprend ses propres moyennes, écarts-types et directions. Le Q² compare "
        "l’erreur de prédiction des variables masquées à celle de la moyenne d’apprentissage. "
        "En chronologie, seuls les instants antérieurs au bloc évalué servent à l’ajustement. "
        "En mode lots, toutes les observations d’un lot restent dans le même bloc."
    )
    if st.checkbox("Calculer le Q² selon ce plan", key=f"pca_cv_run_{key}"):
        if mode == "Lots entiers" and batch is None:
            st.info("Choisissez la colonne qui identifie les lots.")
            return
        blocks = None
        rows = ref
        try:
            if mode != "Observations indépendantes":
                design = (
                    time.loc[ref] if mode.startswith("Chronologique") else frame.loc[ref, batch]
                )
                rows = design.dropna().index
                st.caption(
                    f"{len(ref) - len(rows)} observations sans repère écartées de ce calcul."
                )
                blocks = validation_blocks(
                    design.loc[rows],
                    chronological=mode.startswith("Chronologique"),
                    retained=len(model.loadings[0]),
                )
                st.caption(
                    f"{len(blocks)} blocs évalués · {sum(len(test) for _, test in blocks)} "
                    f"observations réservées en validation croisée."
                )
            cv = component_validation(frame.loc[rows], model, blocks=blocks)
            diagnostic_table(cv[["Composantes", "Q²"]], hide_index=True, width="stretch")
            st.caption("Un Q² absent indique une prédiction indéterminée dans au moins un pli.")
        except (PlantEnergyModelerError, ValueError) as exc:
            st.warning(str(exc))
