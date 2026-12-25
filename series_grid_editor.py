# ruff: noqa: RUF001
"""Choose visible time-series charts, their curves, colours and physical scales."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable

from pydantic import ValidationError

from analysis_display import AnalysisDisplayStore
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.series_grid import GridChart, GridCurve
from plantmv_ui import st
from series_axes import COMMON, INDEPENDENT, MAX_VISIBLE_AXES

_MODES = ("Automatique", "Personnalisée")
_COLORS = ("Par variable", "Par groupe")


def _curve(variable: str, position: int, color_for_index: Callable[[int], str]) -> GridCurve:
    return GridCurve(
        variable=variable,
        color=color_for_index(position),
        side="Gauche" if position % 2 == 0 else "Droite",
        axis_visible=position < MAX_VISIBLE_AXES,
    )


def _suggested_title(variable: str, ordinal: int) -> str:
    printable = "".join(char if char.isprintable() else " " for char in variable)
    return " ".join(printable.split())[:150].strip() or f"Graphique {ordinal}"


def _bounds(
    label: str, key: str, minimum: float | None, maximum: float | None
) -> tuple[float | None, float | None]:
    values = []
    for column, end, value in zip(
        st.columns(2), ("Minimum", "Maximum"), (minimum, maximum), strict=True
    ):
        widget = f"{key}_{end}"
        reset = f"{widget}_reset"
        if st.session_state.pop(reset, False):
            st.session_state.pop(widget, None)
            value = None
        bound = column.number_input(
            f"{end} Y {label}",
            value=value,
            placeholder="Automatique",
            format="%.8g",
            key=widget,
        )
        column.button(
            f"{end} automatique",
            key=f"{widget}_auto",
            disabled=bound is None,
            on_click=st.session_state.update,
            args=({reset: True},),
        )
        values.append(bound)
    return values[0], values[1]


def _edit_chart(
    chart: GridChart,
    available: list[str],
    scope: str,
    color_for_index: Callable[[int], str],
) -> GridChart:
    # A restored or externally edited chart gets fresh widget defaults. The chart ID
    # itself remains stable so zooms and observation selections survive chart edits.
    revision = hashlib.sha256(chart.model_dump_json().encode()).hexdigest()[:12]
    key = f"{scope}_{chart.id}_{revision}"
    title = st.text_input("Titre du graphique", chart.title, max_chars=150, key=f"{key}_title")
    existing = {curve.variable: curve for curve in chart.curves}
    unavailable = [name for name in existing if name not in available]
    variables = st.multiselect(
        "Courbes du graphique",
        [*available, *unavailable],
        default=list(existing),
        format_func=lambda name: (
            f"{name} (indisponible à cette étape)" if name in unavailable else name
        ),
        key=f"{key}_curves",
    )
    curves = [
        existing[name] if name in existing else _curve(name, i, color_for_index)
        for i, name in enumerate(variables)
    ]
    color_mode = st.radio(
        "Coloration des points",
        _COLORS,
        index=_COLORS.index(chart.color_mode),
        key=f"{key}_color_mode",
        horizontal=True,
        help="Les lignes utilisent la couleur de la courbe. Les marqueurs peuvent aussi "
        "indiquer les groupes de l’analyse.",
    )
    scale = st.radio(
        "Échelle Y",
        (COMMON, INDEPENDENT),
        index=int(not chart.shared_y),
        key=f"{key}_scale",
        horizontal=True,
    )
    minimum, maximum = chart.minimum, chart.maximum
    if scale == COMMON:
        minimum, maximum = _bounds("commun", key, minimum, maximum)
    else:
        # Add a newly selected curve's graduations by default. A change to the list of
        # curves remounts this control with the saved visibility of the remaining axes.
        axes_key = hashlib.sha256(repr(variables).encode()).hexdigest()[:12]
        graduations = st.multiselect(
            "Axes gradués visibles",
            variables,
            default=[c.variable for c in curves if c.axis_visible][:MAX_VISIBLE_AXES],
            max_selections=MAX_VISIBLE_AXES,
            key=f"{key}_axes_{axes_key}",
            help="Jusqu’à cinq axes peuvent porter des graduations. Chaque courbe utilise sa "
            "propre échelle, même quand ses graduations sont masquées.",
        )
        curves = [c.model_copy(update={"axis_visible": c.variable in graduations}) for c in curves]
    if curves:
        chooser = f"{scope}_{chart.id}_curve_to_edit"
        if chooser in st.session_state and st.session_state[chooser] not in variables:
            st.session_state[chooser] = variables[0]
        variable = st.selectbox("Courbe à régler", variables, key=chooser) or variables[0]
        i = variables.index(variable)
        curve = curves[i]
        curve_key = key + "_" + hashlib.sha256(variable.encode()).hexdigest()[:12]
        color = st.color_picker(f"Couleur de {variable}", curve.color, key=f"{curve_key}_color")
        side = curve.side
        lower, upper = curve.minimum, curve.maximum
        if scale == INDEPENDENT:
            side = st.radio(
                f"Côté de l’axe de {variable}",
                ("Gauche", "Droite"),
                index=int(curve.side == "Droite"),
                horizontal=True,
                key=f"{curve_key}_side",
            )
            lower, upper = _bounds(f"de {variable}", curve_key, lower, upper)
        curves[i] = GridCurve(
            variable=variable,
            color=color,
            side=side,
            minimum=lower,
            maximum=upper,
            axis_visible=curve.axis_visible,
        )
    return GridChart(
        id=chart.id,
        title=title,
        curves=curves,
        visible=chart.visible,
        color_mode=color_mode,
        shared_y=scale == COMMON,
        minimum=minimum,
        maximum=maximum,
    )


def _chart_list(
    display: AnalysisDisplayStore,
    key: str,
    available: list[str],
    charts: list[GridChart],
    color_for_index: Callable[[int], str],
) -> None:
    visible = []
    counts = Counter(chart.title for chart in charts)
    names = {
        chart.id: chart.title if counts[chart.title] == 1 else f"{chart.title} ({i + 1})"
        for i, chart in enumerate(charts)
    }
    if len(charts) > 1:
        columns_per_row = st.radio(
            "Graphiques par rangée",
            (1, 2),
            index=display.settings.grid_columns - 1,
            horizontal=True,
            key=f"{key}_columns",
        )
        display.save(grid_columns=columns_per_row)
    if charts:
        st.markdown("**Graphiques visibles**")
        columns = st.columns(3)
        for index, chart in enumerate(charts):
            checked = columns[index % 3].checkbox(
                names[chart.id],
                value=chart.visible,
                key=f"{key}_{chart.id}_visible_{int(chart.visible)}",
            )
            visible.append(chart.model_copy(update={"visible": checked}))
        if visible != charts:
            display.save(grid_charts=visible)
            st.rerun()

    chooser = f"{key}_selected_chart"
    if st.button("Ajouter un graphique", key=f"{key}_add"):
        number = len(charts) + 1
        while f"Graphique {number}" in counts:
            number += 1
        curves = [_curve(available[0], 0, color_for_index)] if available else []
        new = GridChart(title=f"Graphique {number}", curves=curves)
        display.save(grid_charts=[*charts, new])
        st.session_state[chooser] = new.id
        st.rerun()
    if not charts:
        return
    if chooser in st.session_state and st.session_state[chooser] not in names:
        st.session_state[chooser] = charts[0].id
    selected_id = st.selectbox(
        "Graphique à configurer",
        list(names),
        format_func=names.__getitem__,
        key=chooser,
    )
    if selected_id not in names:
        return
    index = next(i for i, item in enumerate(charts) if item.id == selected_id)
    chart = charts[index]
    try:
        edited = _edit_chart(chart, available, key, color_for_index)
    except ValidationError as exc:
        st.error(exc.errors()[0]["msg"].removeprefix("Value error, "))
    else:
        if chart != edited:
            display.save(grid_charts=[*charts[:index], edited, *charts[index + 1 :]])
            st.rerun()
    if st.button("Supprimer ce graphique", key=f"{key}_{chart.id}_remove"):
        display.save(grid_charts=[*charts[:index], *charts[index + 1 :]])
        st.rerun()


def render_grid_editor(
    display: AnalysisDisplayStore,
    key: str,
    available: list[str],
    selected: list[str],
    *,
    color_for_index: Callable[[int], str],
) -> list[GridChart] | None:
    """Return visible configured charts, or None for the automatic grid."""
    key = f"series_grid_editor_{display.identity}_{key}"
    mode = st.radio(
        "Organisation de la grille",
        _MODES,
        index=_MODES.index(display.settings.grid_mode),
        horizontal=True,
        key=f"{key}_mode",
        help="La grille automatique présente une variable par graphique. La grille personnalisée "
        "permet de choisir les courbes de chaque graphique et leurs échelles.",
    )
    try:
        if mode != display.settings.grid_mode:
            display.save(grid_mode=mode)
        if mode == "Automatique":
            return None
        charts = display.settings.grid_charts
        if charts is None:
            charts = [
                GridChart(
                    title=_suggested_title(name, i + 1),
                    curves=[_curve(name, 0, color_for_index)],
                )
                for i, name in enumerate(selected)
                if name in available
            ]
            display.save(grid_charts=charts)
        with st.expander("Configurer les graphiques de la grille", expanded=True):
            _chart_list(display, key, available, charts, color_for_index)
    except (OSError, PlantEnergyModelerError) as exc:
        st.error(str(exc))
    return [chart for chart in display.settings.grid_charts or [] if chart.visible]
