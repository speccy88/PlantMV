# ruff: noqa: RUF001
"""Streamlit controls and charts for the time-series workspace."""

from __future__ import annotations

import colorsys
import hashlib
import json
import unicodedata
from datetime import datetime
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING

import altair as alt
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import qualitative

from analysis_display import AnalysisDisplayStore, series_clock_key
from observation_view import (
    ObservationView,
    add_observation_points,
    draw_selectable,
)
from plant_energy_modeler.distribution import measurement_distribution
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.timeseries import ObservedSeries, prepare_observed_series
from plantmv_ui import st
from series_axes import (
    Bounds,
    OverlayAxes,
    apply_overlay_axes,
    axis_range,
    overlay_axis_controls,
    y_bounds,
)
from series_inspector import render_series_inspector
from time_range_view import select_period

if TYPE_CHECKING:
    from plant_energy_modeler.series_grid import GridChart

_GRID = "Grille des variables"
_DETAIL = "Vue détaillée"
_OVERLAY = "Superposer les variables (axe Y commun)"
_LAYOUTS = [_GRID, _DETAIL, _OVERLAY]
_PAGE_SIZE = 6

_TIME_NAMES = {"time", "temps", "timestamp", "datetime", "dateheure", "date", "horodatage"}
_OBSERVATION_COLOR = "#267299"
_SERIES_COLORS = tuple(dict.fromkeys([*qualitative.D3, *qualitative.Dark24, *qualitative.Alphabet]))


def _variable_color(position: int) -> str:
    if position < len(_SERIES_COLORS):
        return _SERIES_COLORS[position]
    hue = (position * 137.508) % 360
    rgb = colorsys.hls_to_rgb(hue / 360, 0.41, 0.62)
    return "#" + "".join(f"{round(channel * 255):02x}" for channel in rgb)


def _overlay_curve_colors(
    variables: list[str], defaults: dict[str, str], key: str
) -> dict[str, str]:
    saved_key = f"series_overlay_curve_colors_saved_{key}"
    overrides = st.session_state.get(saved_key, {})
    with st.expander("Couleurs des courbes"):
        variable = st.selectbox("Variable à recolorer", variables, key=f"overlay_recolor_{key}")
        if variable is None:
            return defaults | overrides
        token = hashlib.sha256(variable.encode()).hexdigest()[:12]
        picker = f"overlay_curve_color_{key}_{token}"
        default = defaults[variable]

        def save_color(*, reset: bool = False) -> None:
            if reset:
                st.session_state[picker] = default
            colors = dict(st.session_state.get(saved_key, {}))
            color = st.session_state[picker]
            if color.lower() == default.lower():
                colors.pop(variable, None)
            else:
                colors[variable] = color
            st.session_state[saved_key] = colors

        if picker not in st.session_state:
            st.session_state[picker] = overrides.get(variable, default)
        st.color_picker("Couleur de la courbe", key=picker, on_change=save_color)
        st.button(
            "Rétablir la couleur par défaut",
            key=f"{picker}_reset",
            disabled=variable not in overrides,
            on_click=save_color,
            kwargs={"reset": True},
        )
    return defaults | overrides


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


def _select_variables(catalog: pd.DataFrame, key: str, defaults: list[str]) -> list[str]:
    from variable_selector import select_from_catalog

    saved_key = f"series_variables_saved_{key}"
    variables = select_from_catalog(
        catalog,
        key=f"series_picker_{key}",
        widget_key=f"series_variables_{key}",
        label="Variables à tracer",
        defaults=defaults,
        select_all_key=f"series_all_{key}",
    )
    st.session_state[saved_key] = variables
    return variables


def _select_period(
    series: ObservedSeries,
    key: str,
    *,
    variable: str | None = None,
    view: ObservationView | None = None,
) -> tuple[datetime, datetime] | None:
    return select_period(series, key, variable=variable, view=view)


def _axis_label(variable: str, units: dict[str, str]) -> str:
    unit = units.get(variable)
    return f"{variable} ({unit})" if unit else variable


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
    overlay_color: str | None = None,
    curve_colored_points: bool = False,
) -> None:
    first_trace = len(figure.data)
    values = window[variable].where(rows.isin(view.visible))
    if line:
        figure.add_trace(
            go.Scatter(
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
    point_color = _OBSERVATION_COLOR if overlay_color == "Par groupe" else color
    # The unassigned trace must remain distinct even if a group is named after a variable.
    group_names = {group.name for group in view.groups.groups}
    ungrouped_name = label
    while ungrouped_name in group_names:
        ungrouped_name += " (sans groupe)"
    # Multiple linked panels rerender together after a selection. SVG keeps their markers
    # visible even when the browser runs out of WebGL contexts.
    add_observation_points(
        figure, points, view, name=ungrouped_name, color=point_color, trace_type=go.Scatter
    )
    if overlay_color is None:
        return

    traces = figure.data[first_trace:]
    for trace in traces:
        if trace.mode == "markers":
            if curve_colored_points:
                trace.marker.color = color
            trace.meta = trace.name
            trace.hovertemplate = "%{text}<extra>%{meta}</extra>"
        trace.update(showlegend=False, legendgroup=variable)
    if not traces or (
        not line and (overlay_color == "Par groupe" or traces[0].meta != ungrouped_name)
    ):
        # A variable-level key must not borrow the style of the first saved group.
        legend_color = "#68737d" if overlay_color == "Par groupe" else color
        figure.add_scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker={"color": legend_color},
            hoverinfo="skip",
            legendgroup=variable,
            showlegend=True,
            name=label,
        )
    else:
        traces[0].update(name=label, showlegend=True)


def _configure_time_plot(
    figure: go.Figure,
    x: dict[str, object],
    bounds: tuple[float | None, float | None],
    y_label: str,
    *,
    height: int,
) -> None:
    figure.update_layout(
        xaxis=x,
        yaxis={"title": y_label, **axis_range(bounds)},
        height=height,
        margin={"l": 46, "r": 22, "t": 58, "b": 50},
        legend={
            "orientation": "h",
            "x": 0,
            "y": 1.02,
            "yanchor": "bottom",
            "groupclick": "togglegroup",
            "traceorder": "normal",
        },
    )


def _open_detail(key: str, variable: str, layout_key: str) -> None:
    st.session_state[f"series_detail_{key}"] = variable
    st.session_state[f"series_detail_saved_{key}"] = variable
    st.session_state[layout_key] = _DETAIL


def _return_to_grid(layout_key: str) -> None:
    st.session_state[layout_key] = _GRID


def _detail_controls(variables: list[str], key: str, grid_key: str | None) -> str:
    detail_key = f"series_detail_{key}"
    saved_key = f"series_detail_saved_{key}"
    if st.session_state.get(detail_key) not in variables:
        saved = st.session_state.get(saved_key)
        st.session_state[detail_key] = saved if saved in variables else variables[0]
    if grid_key is None:
        variable = st.selectbox("Variable affichée", variables, key=detail_key)
    else:
        field, back = st.columns([2.5, 1], vertical_alignment="bottom")
        variable = field.selectbox("Variable affichée", variables, key=detail_key)
        back.button(
            "Revenir à la grille",
            key=f"series_return_{key}",
            on_click=_return_to_grid,
            args=(grid_key,),
        )
    st.session_state[saved_key] = variable
    return variable


def _grid_page(variables: list[str], key: str, titles: dict[str, str] | None = None) -> list[str]:
    sort_key, page_key = f"series_grid_sort_{key}", f"series_grid_page_{key}"
    saved_sort, saved_page = f"series_grid_sort_saved_{key}", f"series_grid_page_saved_{key}"
    orders = ["Ordre de sélection", "Ordre alphabétique"]
    if sort_key not in st.session_state:
        st.session_state[sort_key] = st.session_state.get(saved_sort, orders[0])
    left, right = st.columns([1.5, 1])

    def first_page() -> None:
        st.session_state[page_key] = 1
        st.session_state[saved_page] = 1

    order = left.selectbox("Tri de la grille", orders, key=sort_key, on_change=first_page)
    st.session_state[saved_sort] = order

    def alphabetical(variable: str) -> str:
        label = titles[variable] if titles is not None else variable
        decomposed = unicodedata.normalize("NFD", label.casefold())
        return "".join(char for char in decomposed if not unicodedata.combining(char))

    ordered = sorted(variables, key=alphabetical) if order == orders[1] else variables
    pages = (len(ordered) + _PAGE_SIZE - 1) // _PAGE_SIZE
    if pages == 1:
        st.session_state[saved_page] = 1
        return ordered
    current = st.session_state.get(page_key, st.session_state.get(saved_page, 1))
    st.session_state[page_key] = min(max(1, current), pages)
    page = right.selectbox(
        "Page de la grille",
        list(range(1, pages + 1)),
        key=page_key,
        format_func=lambda p: f"{p} sur {pages}",
    )
    st.session_state[saved_page] = page
    first = (page - 1) * _PAGE_SIZE
    return ordered[first : first + _PAGE_SIZE]


def _variable_plot(
    window: pd.DataFrame,
    rows: pd.Index,
    variable: str,
    label: str,
    x: dict[str, object],
    view: ObservationView,
    *,
    key: str,
    line: bool,
    detail: bool,
    layout_key: str,
) -> None:
    identifier = hashlib.sha256(variable.encode()).hexdigest()[:12]
    chart_key = f"{key}_{identifier}"
    if not detail:
        title, action = st.columns([1.8, 1], vertical_alignment="center")
        title.markdown(f"##### {label}")
        action.button(
            "Ouvrir le détail",
            key=f"series_open_{chart_key}",
            on_click=_open_detail,
            args=(key, variable, layout_key),
            help=f"Afficher {variable} en vue détaillée.",
        )
    chart = st.container()
    with st.expander("Bornes Y"):
        bounds = y_bounds(chart_key)
    with chart:
        if not window.loc[rows.isin(view.visible), variable].notna().any():
            st.info("Aucune mesure dans la période affichée.")
        elif bounds is not None:
            figure = go.Figure()
            _add_measurements(
                figure, window, rows, variable, label, view, line=line, color=_OBSERVATION_COLOR
            )
            _configure_time_plot(figure, x, bounds, label, height=440 if detail else 270)
            draw_selectable(figure, view, key=chart_key)


def _overlay_figure(
    window: pd.DataFrame,
    rows: pd.Index,
    variables: list[str],
    units: dict[str, str],
    x: dict[str, object],
    view: ObservationView,
    *,
    line: bool,
    colors: dict[str, str],
    color_mode: str,
    axes: OverlayAxes | None,
    bounds: Bounds,
    height: int,
    curve_colored_points: bool = False,
) -> go.Figure:
    figure = go.Figure()
    trace_variables = []
    for variable in variables:
        before = len(figure.data)
        _add_measurements(
            figure,
            window,
            rows,
            variable,
            _axis_label(variable, units),
            view,
            line=line,
            color=colors[variable],
            overlay_color=color_mode,
            curve_colored_points=curve_colored_points,
        )
        trace_variables.extend([variable] * (len(figure.data) - before))
    _configure_time_plot(figure, x, bounds, "Valeur", height=height)
    if axes is not None:
        apply_overlay_axes(figure, variables, units, colors, trace_variables, axes)
    # Paint groups above the lines and unassigned markers of all variables.
    group_names = {group.name for group in view.groups.groups}
    if group_names:
        figure.data = tuple(sorted(figure.data, key=lambda trace: trace.meta in group_names))
    return figure


def _overlay_plot(
    window: pd.DataFrame,
    rows: pd.Index,
    variables: list[str],
    units: dict[str, str],
    x: dict[str, object],
    view: ObservationView,
    *,
    key: str,
    line: bool,
    show_title: bool = True,
) -> None:
    if show_title:
        st.markdown("#### Variables multiples")
    color_mode = "Par variable"
    if view.groups.groups:
        color_key, saved = f"series_overlay_color_{key}", f"series_overlay_color_saved_{key}"
        if color_key not in st.session_state:
            st.session_state[color_key] = st.session_state.get(saved, color_mode)
        color_mode = st.radio(
            "Couleur des points",
            ["Par variable", "Par groupe"],
            horizontal=True,
            key=color_key,
            help=(
                "Les points sans groupe prennent la couleur de leur variable ou une couleur "
                "commune. Les points des groupes conservent leur couleur, leur symbole et leur "
                "taille. Chaque courbe garde la couleur de sa variable."
            ),
        )
        st.session_state[saved] = color_mode

    chart = st.container()
    axes = overlay_axis_controls(variables, units, key)
    if axes is False:
        return
    bounds = (None, None)
    if axes is None:
        with st.expander("Bornes Y de l’axe commun"):
            bounds = y_bounds(f"{key}_overlay")
        if bounds is None:
            return
    numeric = [
        name for name, dtype in window.dtypes.items() if pd.api.types.is_numeric_dtype(dtype)
    ]
    colors = {name: _variable_color(i) for i, name in enumerate(numeric)}
    colors = _overlay_curve_colors(variables, colors, key)
    with chart:
        figure = _overlay_figure(
            window,
            rows,
            variables,
            units,
            x,
            view,
            line=line,
            colors=colors,
            color_mode=color_mode,
            axes=axes,
            bounds=bounds,
            height=455,
        )
        draw_selectable(figure, view, key=f"{key}_overlay")


def render_custom_grid(
    window: pd.DataFrame,
    rows: pd.Index,
    charts: list[GridChart],
    units: dict[str, str],
    x: dict[str, object],
    view: ObservationView,
    *,
    key: str,
    line: bool,
    columns_per_row: int = 2,
) -> None:
    """Draw the visible named charts for this grid against the same source observations."""
    by_id = {chart.id: chart for chart in charts if chart.visible}
    if not by_id:
        return
    titles = {uid: chart.title for uid, chart in by_id.items()}
    page = _grid_page(list(by_id), f"{key}_custom", titles) if len(by_id) > 1 else list(by_id)
    available = set(window.select_dtypes(include="number").columns)
    columns = min(columns_per_row, len(by_id))
    for row in batched(page, columns):
        panels = st.columns(columns) if columns > 1 else [st.container()]
        for panel, uid in zip(panels, row, strict=False):
            chart = by_id[uid]
            with panel:
                st.markdown(f"##### {chart.title}")
                curves = [curve for curve in chart.curves if curve.variable in available]
                missing = [
                    curve.variable for curve in chart.curves if curve.variable not in available
                ]
                if missing:
                    st.caption("Mesures indisponibles à cette étape · " + ", ".join(missing))
                if not curves:
                    continue
                variables = [curve.variable for curve in curves]
                if not window.loc[rows.isin(view.visible), variables].notna().to_numpy().any():
                    st.info("Aucune mesure dans la période affichée.")
                    continue
                axes = None
                bounds: Bounds = (chart.minimum, chart.maximum)
                if not chart.shared_y:
                    bounds = (None, None)
                    axes = OverlayAxes(
                        bounds={curve.variable: (curve.minimum, curve.maximum) for curve in curves},
                        sides={curve.variable: curve.side for curve in curves},
                        visible=[curve.variable for curve in curves if curve.axis_visible],
                    )
                figure = _overlay_figure(
                    window,
                    rows,
                    variables,
                    units,
                    x,
                    view,
                    line=line,
                    colors={curve.variable: curve.color for curve in curves},
                    color_mode=chart.color_mode,
                    axes=axes,
                    bounds=bounds,
                    height=350,
                    curve_colored_points=chart.color_mode == "Par variable",
                )
                if chart.shared_y:
                    # Keep the time zoom when changing curves, but let the new measures rescale Y.
                    figure.update_yaxes(
                        title_text=_axis_label(variables[0], units)
                        if len(variables) == 1
                        else "Valeur",
                        uirevision=json.dumps(sorted(variables), ensure_ascii=False),
                    )
                draw_selectable(figure, view, key=f"{key}_custom_{chart.id}")


@st.fragment
def _render_distribution(
    window: pd.DataFrame,
    rows: pd.Index,
    variables: list[str],
    units: dict[str, str],
    view: ObservationView,
    key: str,
    *,
    display: AnalysisDisplayStore | None = None,
) -> None:
    with st.expander("Distribution et statistiques", expanded=True):
        if not variables:
            return
        variable = variables[0]
        if len(variables) > 1:
            summary_key = f"series_summary_{key}"
            if st.session_state.get(summary_key) not in variables:
                previous = display.settings.histogram_variable if display is not None else None
                st.session_state[summary_key] = previous if previous in variables else variable
            variable = st.selectbox("Variable à décrire", variables, key=summary_key)
            if display is not None:
                display.save(histogram_variable=variable)
        left, right = st.columns([1, 1.5], gap="medium")
        left.markdown("#### Distribution")
        chart_area = left.container()
        input_key = f"series_histogram_bins_{display.series_key if display else view.key}"
        initial = display.settings.histogram_bins if display else 10
        bins = left.number_input(
            "Nombre de classes",
            min_value=1,
            max_value=250,
            value=initial,
            key=input_key,
            help="Nombre de contenants de l’histogramme.",
        )
        if display is not None and bins != display.settings.histogram_bins:
            display.save(histogram_bins=bins)
        right.markdown("#### Statistiques de groupes")
        visible = rows.isin(view.visible)
        labels = None
        if view.groups.groups:
            labels = pd.Series(
                [
                    tuple(name for name in view.memberships.get(row, ()) if name not in view.hidden)
                    for row in rows[visible]
                ],
                dtype=object,
            )
        result = measurement_distribution(
            window[variable].iloc[visible],
            labels,
            bins,
            group_names=[g.name for g in view.groups.groups],
        )
        if result.histogram.empty:
            chart_area.info("Aucune mesure finie de cette variable dans la sélection.")
            return
        shared = result.shared_observations
        histogram = (
            alt.Chart(result.histogram)
            .mark_bar(color=_OBSERVATION_COLOR, opacity=0.55 if shared else 1)
            .encode(
                x=alt.X(
                    "Borne inférieure:Q",
                    bin="binned",
                    title=_axis_label(variable, units),
                    scale=alt.Scale(zero=False),
                ),
                x2=alt.X2("Borne supérieure:Q"),
                y=alt.Y(
                    "Effectif:Q",
                    stack=None if shared else "zero",
                    title="Observations par groupe" if shared else "Observations",
                ),
                tooltip=["Groupe:N", "Borne inférieure:Q", "Borne supérieure:Q", "Effectif:Q"],
            )
        )
        if view.groups.groups:
            names = result.histogram["Groupe"].unique().tolist()
            colors = {group.name: group.color for group in view.groups.groups}
            histogram = histogram.encode(
                color=alt.Color(
                    "Groupe:N",
                    scale=alt.Scale(
                        domain=names,
                        range=[colors.get(name, _OBSERVATION_COLOR) for name in names],
                    ),
                    legend=alt.Legend(orient="bottom"),
                )
            )
        chart_area.altair_chart(histogram.properties(height=205), width="stretch")
        if shared:
            right.caption(
                "Une observation commune compte dans chacun de ses groupes et une seule fois "
                "dans l’ensemble des observations."
            )
        right.dataframe(
            result.statistics,
            hide_index=True,
            width="stretch",
            column_config={
                "Groupe": st.column_config.TextColumn(pinned=True),
                "Effectif": st.column_config.NumberColumn(help="Nombre de mesures finies."),
                "Écart-type": st.column_config.NumberColumn(
                    help="Écart-type d’échantillon (n − 1)."
                ),
                "Variance": st.column_config.NumberColumn(help="Variance d’échantillon (n − 1)."),
                "Écart médian absolu": st.column_config.NumberColumn(
                    help="Médiane des écarts absolus à la médiane."
                ),
            },
        )


def render_time_series(
    frame: pd.DataFrame,
    *,
    view: ObservationView,
    data_key: object,
    preferred_time: str | None,
    units: dict[str, str],
    group_project: Path | None = None,
    analysis_variables: list[str] | None = None,
    display_store: AnalysisDisplayStore | None = None,
    panel_layout: str | None = None,
) -> None:
    if panel_layout is None:
        st.subheader("Séries temporelles")
    if not len(frame.columns):
        st.info("Choisissez une feuille contenant un horodatage et des mesures.")
        return
    if panel_layout is None:
        layout_key = "series_layout"
        mark_key = "series_mark"
        mode, style = st.columns([2.5, 1])
        previous_layout = st.session_state.get(layout_key)
        if previous_layout not in _LAYOUTS:
            st.session_state[layout_key] = _OVERLAY if previous_layout == "Axe Y commun" else _GRID
        layout = mode.radio(
            "Présentation",
            _LAYOUTS,
            horizontal=True,
            key=layout_key,
            format_func=lambda choice: "Superposer les variables" if choice == _OVERLAY else choice,
        )
    else:
        assert display_store is not None
        layout_key = f"series_layout_{display_store.identity}"
        mark_key = f"series_mark_{display_store.identity}"
        layout = panel_layout
        if panel_layout == _GRID and st.session_state.get(layout_key) == _DETAIL:
            layout = _DETAIL
        style = st.container()
    line = style.radio("Tracé", ["Points", "Courbes"], horizontal=True, key=mark_key) == "Courbes"

    options = st.expander("Variables et horodatage")
    columns, default = _time_options(frame, preferred_time)
    series_key = display_store.series_key if display_store is not None else view.key
    clock_key = f"series_clock_{series_key}"
    if st.session_state.get(clock_key) not in columns:
        st.session_state[clock_key] = columns[default]
    clock = options.selectbox("Colonne d’horodatage", columns, index=None, key=clock_key)
    if clock is None:
        st.info("Choisissez une colonne dans Variables et horodatage.")
        return
    key = series_clock_key(series_key, clock)
    cache_key = (data_key, clock, tuple(frame.columns))
    try:
        cached = st.session_state.get("observed_series")
        if cached is None or cached[0] != cache_key:
            series = prepare_observed_series(frame, clock)
            st.session_state["observed_series"] = (cache_key, series)
        else:
            series = cached[1]
        profile = st.session_state.get("observed_series_catalog")
        if profile is None or profile[0] != cache_key or not profile[1].equals(view.visible):
            catalog = series.availability(visible_rows=view.visible)
            catalog.insert(0, "Unité", [units.get(column, "") for column in catalog.index])
            st.session_state["observed_series_catalog"] = (cache_key, view.visible.copy(), catalog)
        else:
            catalog = profile[2]
    except (PlantEnergyModelerError, ValueError, OverflowError) as exc:
        st.error(str(exc))
        return
    if not series.numeric_columns:
        st.info("Choisissez une feuille contenant au moins une colonne numérique.")
        return
    if series.invalid_timestamps:
        options.caption(f"{series.invalid_timestamps} lignes sans horodatage lisible.")
    available = catalog.index.tolist()
    selected = st.session_state.get(f"series_variables_saved_{key}")
    if selected is None:
        selected = (
            catalog.index[catalog["Observations"].gt(0)].tolist()[:1]
            if analysis_variables is None
            else [name for name in analysis_variables if name in catalog.index]
        )
    custom_charts = None
    if layout == _GRID and display_store is not None:
        from series_grid_editor import render_grid_editor

        custom_charts = render_grid_editor(
            display_store, key, available, selected, color_for_index=_variable_color
        )
    if custom_charts is None:
        with options:
            variables = _select_variables(catalog, key, selected)
        if not variables:
            st.info("Ouvrez Variables et horodatage pour choisir au moins une mesure.")
    else:
        variables = list(
            dict.fromkeys(
                curve.variable
                for chart in custom_charts
                for curve in chart.curves
                if curve.variable in catalog.index
            )
        )
        if not variables:
            if custom_charts:
                st.info("Aucune courbe des graphiques cochés n’est disponible à cette étape.")
            else:
                st.info("Ajoutez ou cochez un graphique pour l’afficher dans la grille.")
    if not variables:
        render_series_inspector(group_project, view)
        return

    if layout == _DETAIL:
        grid_key = layout_key if panel_layout in {None, _GRID} else None
        chart_variables = [_detail_controls(variables, key, grid_key)]
    elif layout == _GRID and custom_charts is None and len(variables) > 1:
        chart_variables = _grid_page(variables, key)
    else:
        chart_variables = variables
    period = _select_period(series, key, variable=chart_variables[0], view=view)
    if period is None:
        return
    start, end = period
    window, rows = series.between(start, end)
    visible = rows.isin(view.visible)
    x = {
        "title": "Temps (UTC)" if series.utc else "Temps",
        "type": "date",
        "range": [start, end],
    }

    if layout == _DETAIL and group_project is not None:
        charts, inspector = st.columns([3.5, 1.25], gap="medium")
    else:
        charts, inspector = st.container(), st.container()
    if group_project is not None:
        with inspector:
            render_series_inspector(group_project, view)
    if not visible.any():
        charts.info("Aucune observation sur la période avec les filtres actuels.")
        return
    with charts:
        if custom_charts is not None:
            assert display_store is not None
            render_custom_grid(
                window,
                rows,
                custom_charts,
                units,
                x,
                view,
                key=key,
                line=line,
                columns_per_row=display_store.settings.grid_columns,
            )
        elif layout == _OVERLAY:
            _overlay_plot(
                window,
                rows,
                variables,
                units,
                x,
                view,
                key=key,
                line=line,
                show_title=panel_layout is None,
            )
        else:
            for row in batched(chart_variables, 2):
                panels = (
                    st.columns(2) if layout == _GRID and len(variables) > 1 else [st.container()]
                )
                for panel, variable in zip(panels, row, strict=False):
                    with panel:
                        _variable_plot(
                            window,
                            rows,
                            variable,
                            _axis_label(variable, units),
                            x,
                            view,
                            key=key,
                            line=line,
                            detail=layout == _DETAIL,
                            layout_key=layout_key,
                        )
        if panel_layout is not None:
            return
        _render_distribution(
            window.loc[visible],
            rows[visible],
            chart_variables if layout == _DETAIL else variables,
            units,
            view,
            key,
            display=display_store,
        )
