"""Selectable scatter plot of two measured variables in their original scales."""

from __future__ import annotations

import hashlib
import json
from html import escape

import pandas as pd
import plotly.graph_objects as go  # type: ignore[import-untyped]

from analysis_display import AnalysisDisplayStore
from observation_view import ObservationView, add_observation_points, draw_selectable
from plant_energy_modeler.scatter import fit_scatter_regression, visible_pairs
from plantmv_ui import st


def render_scatter(
    frame: pd.DataFrame,
    view: ObservationView,
    display: AnalysisDisplayStore,
    *,
    show_title: bool = True,
) -> None:
    if show_title:
        st.subheader("Nuage de points X/Y")
    numeric = frame.select_dtypes(
        include="number", exclude=["timedelta", "complex"]
    ).columns.tolist()
    if len(numeric) < 2:
        st.info("Choisissez au moins deux variables numériques dans cette analyse.")
        return

    x_field, y_field = st.columns(2)
    x_key, y_key = (f"scatter_{axis}_{display.identity}" for axis in ("x", "y"))
    if st.session_state.get(x_key) not in numeric:
        saved_x = display.settings.scatter_x
        st.session_state[x_key] = saved_x if saved_x in numeric else numeric[0]
    x = x_field.selectbox("Variable X", numeric, key=x_key, index=None)
    y_options = [name for name in numeric if name != x]
    if st.session_state.get(y_key) not in y_options:
        st.session_state[y_key] = next(
            (
                name
                for name in (display.settings.scatter_y, display.settings.scatter_x)
                if name in y_options
            ),
            y_options[0],
        )
    y = y_field.selectbox("Variable Y", y_options, key=y_key, index=None)
    if x is None or y is None:
        st.info("Choisissez une variable pour chacun des deux axes.")
        return
    regression = st.checkbox(
        "Afficher la droite de régression",
        value=display.settings.scatter_regression,
        key=f"scatter_regression_{display.identity}",
    )
    display.save(scatter_x=x, scatter_y=y, scatter_regression=regression)

    points = visible_pairs(frame, view.visible, x, y)
    render_pair_plot(points, view, x, y, regression=regression, key="scatter_xy")


def render_pair_plot(
    points: pd.DataFrame,
    view: ObservationView,
    x: str,
    y: str,
    *,
    regression: bool,
    key: str,
    show_count: bool = True,
) -> None:
    if points.empty:
        st.info("Aucune observation visible ne possède une valeur finie pour les deux variables.")
        return
    figure = go.Figure()
    if regression:
        line = fit_scatter_regression(points)
        if line is None:
            st.info(
                "La droite exige au moins deux paires avec des valeurs distinctes de X."
                if points["x"].nunique() < 2
                else "La plage numérique des mesures empêche le calcul de la droite."
            )
        else:
            figure.add_scatter(
                x=line.endpoints_x,
                y=line.endpoints_y,
                mode="lines",
                name="Droite de régression",
                line={"color": "#384656", "width": 2},
                hoverinfo="skip",
            )
            slope, intercept, score = st.columns(3)
            slope.metric(
                "Pente", f"{line.slope:.6g}", help="Variation estimée de Y pour une unité de X."
            )
            intercept.metric(
                "Ordonnée à l’origine",  # noqa: RUF001
                f"{line.intercept:.6g}",
                help="Valeur estimée de Y pour X = 0.",
            )
            score.metric(
                "R²",
                f"{line.r_squared:.4f}" if line.r_squared is not None else "Indéfini",
                help="Part de la variance de Y expliquée. Indéfini si Y est constant.",
            )
    if show_count:
        st.caption(f"Paires de mesures finies parmi les observations visibles · {len(points):,}")
    info = (
        "Observation "
        + (points.index + 1).astype(str)
        + "<br>"
        + escape(x)
        + " "
        + points["x"].map("{:.6g}".format)
        + "<br>"
        + escape(y)
        + " "
        + points["y"].map("{:.6g}".format)
    )
    add_observation_points(figure, points.assign(info=info), view, name="Sans groupe")
    figure.update_layout(xaxis_title=x, yaxis_title=y, height=460)
    axes_key = hashlib.sha256(json.dumps([x, y]).encode()).hexdigest()[:16]
    draw_selectable(figure, view, key=f"{key}_{axes_key}")
