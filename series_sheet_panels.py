# ruff: noqa: RUF001
"""Time series, distributions and statistics for individual worksheet items."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from analysis_display import AnalysisDisplayStore
from observation_view import ObservationView
from plant_energy_modeler.distribution import measurement_distribution
from plantmv_ui import st
from plot_view import display_plotly
from timeseries_view import _DETAIL, _GRID, _OVERLAY, _axis_label, render_time_series
from variable_statistics_view import render_variable_statistics, statistic_rows

SERIES_PANELS = {
    "detail": "Série temporelle détaillée",
    "grid": "Grille des variables",
    "overlay": "Superposition de variables",
    "distribution": "Distribution",
    "statistics": "Statistiques de toutes les variables",
    "group_statistics": "Statistiques par groupe",
}
_LAYOUT = {"detail": _DETAIL, "grid": _GRID, "overlay": _OVERLAY}


def _distribution(
    frame: pd.DataFrame, view: ObservationView, display: AnalysisDisplayStore, units: dict[str, str]
) -> None:
    variables = frame.select_dtypes(include="number").columns.tolist()
    if not variables:
        st.info("L’analyse ne contient aucune variable numérique.")
        return
    measure, classes = st.columns([2, 1])
    previous = display.settings.histogram_variable
    variable = measure.selectbox(
        "Variable à décrire",
        variables,
        index=variables.index(previous) if previous in variables else 0,
        key=display.widget("histogram_variable"),
    )
    bins = classes.number_input(
        "Nombre de classes",
        min_value=1,
        max_value=250,
        value=display.settings.histogram_bins,
        key=display.widget("histogram_bins"),
        help="Nombre de contenants de l’histogramme.",
    )
    display.save(histogram_variable=variable, histogram_bins=bins)
    rows = statistic_rows(frame, view, display, period_label="de la distribution")
    if rows is None:
        return
    colors = {group.name: group.color for group in view.groups.groups}
    labels = None
    if colors:
        labels = pd.Series(
            [
                tuple(g for g in view.memberships.get(row, ()) if g not in view.hidden)
                for row in rows
            ],
            dtype=object,
        )
    result = measurement_distribution(frame[variable].iloc[rows], labels, bins, group_names=colors)
    if result.histogram.empty:
        st.info("Aucune mesure finie pour cette variable parmi les observations affichées.")
        return
    fig = go.Figure()
    for name, bars in result.histogram.groupby("Groupe", sort=False):
        low = bars["Borne inférieure"]
        high = bars["Borne supérieure"]
        fig.add_bar(
            name=name if colors else "Observations",
            x=low * 0.5 + high * 0.5,
            y=bars["Effectif"],
            width=high - low,
            customdata=bars[["Borne inférieure", "Borne supérieure"]].to_numpy(),
            hovertemplate=(
                "Classe de %{customdata[0]:.6g} à %{customdata[1]:.6g}<br>"
                "Effectif %{y}<extra>%{fullData.name}</extra>"
            ),
            marker_color=colors.get(name, "#267299"),
            showlegend=bool(colors),
            opacity=0.55 if result.shared_observations else 1.0,
        )
    fig.update_layout(
        barmode="overlay" if result.shared_observations else "stack",
        xaxis_title=_axis_label(variable, units),
        yaxis_title="Effectif",
        legend_orientation="h",
        margin={"t": 16, "b": 40},
        height=360,
    )
    if result.shared_observations:
        st.caption(
            "Les barres sont superposées. Une observation commune compte dans chaque groupe."
        )
    display_plotly(fig, key=display.widget(f"histogram_plot_{variable}"))


def render_series_panel(
    kind: str,
    frame: pd.DataFrame,
    *,
    view: ObservationView,
    display: AnalysisDisplayStore,
    preferred_time: str | None,
    units: dict[str, str],
    data_key: object,
    analysis_variables: list[str] | None = None,
) -> None:
    """Render only the chosen item, using the display store of this instance."""
    if kind in _LAYOUT:
        display.series_settings(restore=True, panel=True)
        render_time_series(
            frame,
            view=view,
            data_key=data_key,
            preferred_time=preferred_time,
            units=units,
            analysis_variables=analysis_variables,
            display_store=display,
            panel_layout=_LAYOUT[kind],
        )
        display.series_settings(restore=False, panel=True)
    elif kind == "distribution":
        _distribution(frame, view, display, units)
    elif kind in {"statistics", "group_statistics"}:
        render_variable_statistics(frame, view, display, by_group=kind == "group_statistics")
    else:
        raise ValueError(f"Type de vue inconnu ({kind}).")
