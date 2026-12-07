# ruff: noqa: RUF001
"""Streamlit controls and charts for the time-series workspace."""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from itertools import batched
from pathlib import Path

import altair as alt
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from observation_view import (
    ObservationView,
    add_observation_points,
    draw_selectable,
    render_observation_groups,
)
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.timeseries import ObservedSeries, prepare_observed_series

_TIME_NAMES = {"time", "temps", "timestamp", "datetime", "dateheure", "date", "horodatage"}
_OBSERVATION_COLOR = "#267299"
_SERIES_COLORS = ("#267299", "#916c23", "#926a99", "#296e57", "#9d5c44")


def _time_options(frame: pd.DataFrame, preferred: str | None) -> tuple[list[str], int]:
    columns = frame.columns.tolist()
    datetime_columns = frame.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    time_names = [
        column
        for column in columns
        if "".join(char for char in column.casefold() if char.isalnum()) in _TIME_NAMES
    ]
    default = next(
        (name for name in [preferred, *datetime_columns, *time_names] if name in columns),
        columns[0],
    )
    return columns, columns.index(default)


def _select_variables(catalog: pd.DataFrame, key: str) -> list[str]:
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown("#### Variables disponibles")
        st.dataframe(catalog.reset_index(), hide_index=True, height=212, width="stretch")
    with right:
        st.markdown("#### Variables sélectionnées")
        available = catalog.index.tolist()
        defaults = catalog.index[catalog["Observations"].gt(0)].tolist()[:1]
        widget_key = f"series_variables_{key}"
        saved_key = f"series_variables_saved_{key}"
        if widget_key not in st.session_state:
            saved = st.session_state.get(saved_key, defaults)
            st.session_state[widget_key] = [name for name in saved if name in available]
        variables = st.multiselect(
            "Variables à tracer",
            available,
            placeholder="Rechercher une variable",
            key=widget_key,
        )
        st.session_state[saved_key] = variables
        if variables:
            st.dataframe(catalog.loc[variables].reset_index(), hide_index=True, width="stretch")
    return variables


def _select_period(series: ObservedSeries, key: str) -> tuple[datetime, datetime] | None:
    first = series.data.index.min().floor("min").to_pydatetime()
    last = series.data.index.max().ceil("min").to_pydatetime()
    if first == last:
        last += timedelta(minutes=1)
    start_key, end_key = f"series_start_{key}", f"series_end_{key}"

    def reset() -> None:
        st.session_state[start_key] = first
        st.session_state[end_key] = last

    st.markdown("#### Période affichée")
    if series.utc:
        st.caption("Les dates et heures sont affichées en UTC.")
    left, middle, right = st.columns([1, 1, 0.65], vertical_alignment="bottom")
    options = {"min_value": first, "max_value": last, "format": "DD/MM/YYYY", "step": 60}
    start = left.datetime_input("Début", value=first, key=start_key, **options)
    end = middle.datetime_input("Fin", value=last, key=end_key, **options)
    right.button("Toute la période", key=f"series_reset_{key}", on_click=reset, width="stretch")
    if start is None or end is None:
        st.info("Renseignez le début et la fin de la période.")
        return None
    if start > end:
        st.error("La fin doit être à la même date et heure que le début ou après.")
        return None
    return start, end


def _axis_label(variable: str, units: dict[str, str]) -> str:
    unit = units.get(variable)
    return f"{variable} ({unit})" if unit else variable


def _y_bounds(key: str) -> tuple[float | None, float | None] | None:
    left, right = st.columns(2)
    minimum = left.number_input("Y minimum", value=None, placeholder="Auto", key=f"y_min_{key}")
    maximum = right.number_input("Y maximum", value=None, placeholder="Auto", key=f"y_max_{key}")
    if minimum is not None and maximum is not None and minimum >= maximum:
        st.error("Le minimum Y doit être inférieur au maximum Y.")
        return None
    return minimum, maximum


def _add_measurements(
    figure: go.Figure,
    window: pd.DataFrame,
    rows: pd.Index,
    variable: str,
    label: str,
    view: ObservationView,
    *,
    line: bool,
    color: str,
) -> None:
    values = window[variable].where(rows.isin(view.visible))
    if line:
        figure.add_trace(
            go.Scattergl(
                x=window.index,
                y=values,
                mode="lines",
                connectgaps=False,
                line={"color": color, "width": 1.2},
                hoverinfo="skip",
                showlegend=False,
            )
        )
    available = values.notna().to_numpy()
    times = window.index[available]
    measurements = values.loc[available].to_numpy()
    points = pd.DataFrame(
        {
            "x": times,
            "y": measurements,
            "info": [
                f"{instant:%d/%m/%Y %H:%M:%S}<br>{label} {value:.6g}"
                for instant, value in zip(times, measurements, strict=True)
            ],
        },
        index=rows[available],
    )
    add_observation_points(figure, points, view, name=label, color=color)


def _time_plot(
    figure: go.Figure,
    x: dict[str, object],
    bounds: tuple[float | None, float | None],
    y_label: str,
    view: ObservationView,
    *,
    key: str,
    height: int,
) -> None:
    minimum, maximum = bounds
    y: dict[str, object] = {"title": y_label}
    if minimum is not None or maximum is not None:
        y["range"] = [minimum, maximum]
        if minimum is None:
            y["autorange"] = "min"
        elif maximum is None:
            y["autorange"] = "max"
        else:
            y["autorange"] = False
    figure.update_layout(xaxis=x, yaxis=y, height=height)
    draw_selectable(figure, view, key=key)


def _render_measurement_charts(
    window: pd.DataFrame,
    rows: pd.Index,
    variables: list[str],
    units: dict[str, str],
    x: dict[str, object],
    view: ObservationView,
    *,
    key: str,
    line: bool,
    overlay: bool,
) -> None:
    if overlay:
        with st.expander("Bornes Y de l’axe commun"):
            bounds = _y_bounds(f"{key}_overlay")
        if bounds is None:
            return
        figure = go.Figure()
        for position, variable in enumerate(variables):
            _add_measurements(
                figure,
                window,
                rows,
                variable,
                _axis_label(variable, units),
                view,
                line=line,
                color=_SERIES_COLORS[position % len(_SERIES_COLORS)],
            )
        _time_plot(figure, x, bounds, "Valeur", view, key=f"{key}_overlay", height=340)
        return

    for row in batched(variables, 2):
        panels = st.columns(2) if len(variables) > 1 else [st.container()]
        for panel, variable in zip(panels, row, strict=False):
            with panel:
                label = _axis_label(variable, units)
                st.markdown(f"##### {label}")
                variable_key = hashlib.sha256(variable.encode()).hexdigest()[:12]
                with st.expander("Bornes Y"):
                    bounds = _y_bounds(f"{key}_{variable_key}")
                if not window.loc[rows.isin(view.visible), variable].notna().any():
                    st.info("Aucune mesure dans la période affichée.")
                elif bounds is not None:
                    figure = go.Figure()
                    _add_measurements(
                        figure,
                        window,
                        rows,
                        variable,
                        label,
                        view,
                        line=line,
                        color=_OBSERVATION_COLOR,
                    )
                    _time_plot(
                        figure, x, bounds, label, view, key=f"{key}_{variable_key}", height=295
                    )


@st.fragment
def _render_distribution(
    window: pd.DataFrame,
    rows: pd.Index,
    variables: list[str],
    units: dict[str, str],
    view: ObservationView,
    key: str,
) -> None:
    with st.expander("Distribution et statistiques", expanded=True):
        variable = variables[0]
        if len(variables) > 1:
            variable = st.selectbox("Variable à décrire", variables, key=f"series_summary_{key}")
        data = pd.DataFrame({"valeur": window[variable].to_numpy(), "groupe": "Période affichée"})
        if view.groups.groups:
            data["groupe"] = view.labels(rows).fillna("Sans groupe").to_numpy()
        if data["valeur"].notna().sum() == 0:
            st.info("Aucune mesure de cette variable dans la période affichée.")
            return
        left, right = st.columns([1, 1.2], gap="medium")
        histogram = alt.Chart(data.dropna(subset=["valeur"])).mark_bar(color=_OBSERVATION_COLOR)
        histogram = histogram.encode(
            x=alt.X("valeur:Q", title=_axis_label(variable, units), bin=alt.Bin(maxbins=35)),
            y=alt.Y("count():Q", title="Observations"),
        )
        if view.groups.groups:
            histogram = histogram.encode(
                color=alt.Color(
                    "groupe:N",
                    title="Groupe",
                    scale=alt.Scale(
                        domain=["Sans groupe", *(group.name for group in view.groups.groups)],
                        range=[_OBSERVATION_COLOR, *(group.color for group in view.groups.groups)],
                    ),
                )
            )
        left.altair_chart(histogram.properties(height=180), width="stretch")
        summary = data.groupby("groupe", sort=False)["valeur"].agg(
            Observations="count",
            Minimum="min",
            Maximum="max",
            Moyenne="mean",
            Médiane="median",
            **{"Écart-type": "std"},
        )
        right.dataframe(
            summary.rename_axis("Groupe" if view.groups.groups else "Sélection").reset_index(),
            hide_index=True,
            width="stretch",
        )


def render_time_series(
    frame: pd.DataFrame,
    *,
    view: ObservationView,
    data_key: object,
    preferred_time: str | None,
    units: dict[str, str],
    group_project: Path | None = None,
) -> None:
    charts = st.container()
    if group_project is not None:
        render_observation_groups(group_project, view)
    with charts:
        st.subheader("Séries temporelles")
        if not len(frame.columns):
            st.info("Choisissez une feuille contenant un horodatage et des mesures.")
            return
        columns, default = _time_options(frame, preferred_time)
        clock = st.selectbox(
            "Colonne d’horodatage", columns, index=default, key=f"series_clock_{view.key}"
        )
        key = hashlib.sha256(f"{view.key}/{clock}".encode()).hexdigest()[:12]
        cache_key = (key, data_key)
        try:
            cached = st.session_state.get("observed_series")
            if cached is None or cached[0] != cache_key:
                series = prepare_observed_series(frame, clock)
                catalog = series.availability()
                catalog.insert(0, "Unité", [units.get(column, "") for column in catalog.index])
                st.session_state["observed_series"] = (cache_key, series, catalog)
            else:
                _, series, catalog = cached
        except (PlantEnergyModelerError, ValueError, OverflowError) as exc:
            st.error(str(exc))
            return
        if not series.numeric_columns:
            st.info("Choisissez une feuille contenant au moins une colonne numérique.")
            return
        if series.invalid_timestamps:
            st.caption(f"{series.invalid_timestamps} lignes sans horodatage lisible.")

        variables = _select_variables(catalog, key)
        period = _select_period(series, key)
        if not variables or period is None:
            return
        start, end = period
        window, rows = series.between(start, end)
        visible = rows.isin(view.visible)
        if not visible.any():
            st.info("Aucune observation sur la période avec les filtres actuels.")
            return

        kind, layout = st.columns(2)
        line = (
            kind.radio("Tracé", ["Points", "Courbes"], horizontal=True, key="series_mark")
            == "Courbes"
        )
        overlay = (
            len(variables) > 1
            and layout.radio(
                "Présentation",
                ["Panneaux séparés", "Superposer les variables (axe Y commun)"],
                horizontal=True,
                key="series_layout",
            )
            == "Superposer les variables (axe Y commun)"
        )
        x = {
            "title": "Temps (UTC)" if series.utc else "Temps",
            "type": "date",
            "range": [start, end],
        }
        _render_measurement_charts(
            window,
            rows,
            variables,
            units,
            x,
            view,
            key=key,
            line=line,
            overlay=overlay,
        )
    _render_distribution(window.loc[visible], rows[visible], variables, units, view, key)
