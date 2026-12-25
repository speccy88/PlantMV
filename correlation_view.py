# ruff: noqa: RUF001
"""Pairwise Pearson matrix and linked scatter plot on filtered process observations."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import altair as alt
import numpy as np
import pandas as pd

from analysis_display import AnalysisDisplayStore, time_columns
from observation_view import ObservationView
from plant_energy_modeler.correlations import (
    PearsonMatrix,
    correlation_measurements,
    pairwise_pearson,
)
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.scatter import visible_pairs
from plant_energy_modeler.timeseries import prepare_observed_series
from plantmv_ui import st
from reference_correlation_view import render_reference_correlations
from scatter_view import render_pair_plot
from time_range_view import select_period

_SCOPES = {
    "analysis": "Toutes les variables numériques de l’analyse",
    "project": "Toutes les variables du projet",
    "subset": "Sélection de variables de l’analyse",
}


def _frame_hash(data: pd.DataFrame) -> bytes:
    """Hash every measurement, including frames that exceed Streamlit's sampling threshold."""
    signature = hashlib.sha256(repr(tuple(data.columns)).encode())
    signature.update(pd.util.hash_pandas_object(data, index=False).to_numpy().tobytes())
    return signature.digest()


@st.cache_data(max_entries=8, show_spinner=False, hash_funcs={pd.DataFrame: _frame_hash})
def _matrix(measurements: pd.DataFrame) -> PearsonMatrix:
    return pairwise_pearson(measurements)


def _filter_rows(
    frame: pd.DataFrame,
    first_variable: pd.Series,
    view: ObservationView,
    display: AnalysisDisplayStore,
) -> pd.Index:
    prefix = f"correlation_{display.identity}"
    rows = view.visible
    settings = display.settings
    if view.groups.groups:
        names = [group.name for group in view.groups.groups]
        groups: list[str | None] = [*names, None]
        ungrouped = "Observations sans groupe" if "Sans groupe" in names else "Sans groupe"
        saved = settings.correlation_groups
        chosen: Sequence[str | None] = st.multiselect(
            "Groupes inclus",
            groups,
            default=groups if saved is None else [g for g in groups if g in saved],
            key=f"{prefix}_groups",
            format_func=lambda name: name if name is not None else ungrouped,
        )
        display.save(correlation_groups=None if set(chosen) == set(groups) else list(chosen))
        samples = view.rows_by_group(rows)
        selected = {row for name in chosen for row in samples.get(name, ())}
        rows = rows[rows.isin(selected)]
    clocks = time_columns(frame, settings.clock)
    if clocks:
        limit = st.checkbox(
            "Limiter à une période",
            value=settings.correlation_use_period,
            key=f"{prefix}_use_period",
        )
        display.save(correlation_use_period=limit)
        if limit:
            clock = st.selectbox(
                "Horodatage",
                clocks,
                index=clocks.index(settings.clock) if settings.clock in clocks else 0,
                key=f"{prefix}_clock",
            )
            stem = hashlib.sha256(f"{prefix}/{clock}".encode()).hexdigest()[:12]
            if clock == settings.clock:
                for bound in ("start", "end"):
                    value = getattr(settings, bound)
                    if value is not None:
                        st.session_state.setdefault(f"series_{bound}_{stem}", value)
            try:
                series = prepare_observed_series(
                    pd.concat([frame[clock], first_variable], axis=1), clock
                )
                period = select_period(series, stem, variable=first_variable.name, view=view)
            except (PlantEnergyModelerError, ValueError, OverflowError) as exc:
                st.error(f"Période inutilisable ({exc})")
                return rows[:0]
            if period is None:
                return rows[:0]
            display.save(clock=clock, start=period[0], end=period[1])
            _, dated = series.between(*period)
            rows = rows.intersection(dated, sort=False)
    return rows


def _heatmap(
    matrix: PearsonMatrix, variables: list[str], key: str, x_key: str, y_key: str, *, enlarged: bool
) -> None:
    data = matrix.coefficients.rename_axis(index="Y", columns="X").stack(future_stack=True)
    cells = data.rename("r").reset_index()
    cells["n"] = matrix.counts.to_numpy().ravel()
    # Vega-Lite drops rows with a null quantitative colour even inside a condition.
    # A finite scale input keeps undefined cells available for inspection and selection.
    cells["couleur"] = cells["r"].fillna(0.0)
    cells["valeur"] = cells["r"].map(lambda r: f"{r:.4f}" if np.isfinite(r) else "Indéfini")
    cells.loc[cells["n"].lt(2), "valeur"] = "Indéfini (moins de deux paires)"
    cells["description"] = [
        f"X {x} · Y {y} · r de Pearson {coefficient} · {count} paires finies"
        for x, y, coefficient, count in zip(
            cells["X"], cells["Y"], cells["valeur"], cells["n"], strict=True
        )
    ]
    step = 30 if enlarged else min(34, max(7, 570 // len(variables)))
    font_size = min(11, step - 1)
    current = (alt.datum.X == st.session_state[x_key]) & (alt.datum.Y == st.session_state[y_key])
    pair = alt.selection_point(
        name="paire", fields=["X", "Y"], on="click", toggle=False, clear=False
    )
    chart = (
        alt.Chart(cells)
        .mark_rect()
        .encode(
            description=alt.Description("description:N"),
            stroke=alt.condition(current, alt.value("#222e38"), alt.value("#e2e6eb")),
            strokeWidth=alt.condition(current, alt.value(2), alt.value(0.5)),
            x=alt.X(
                "X:N",
                sort=variables,
                title=None,
                axis=alt.Axis(
                    orient="top",
                    labelAngle=-65,
                    labelOverlap=False,
                    labelLimit=220,
                    labelFontSize=font_size,
                ),
            ),
            y=alt.Y(
                "Y:N",
                sort=variables,
                title=None,
                axis=alt.Axis(labelOverlap=False, labelLimit=240, labelFontSize=font_size),
            ),
            color=alt.condition(
                "isValid(datum.r)",
                alt.Color(
                    "couleur:Q",
                    title="r de Pearson",
                    scale=alt.Scale(domain=[-1, 0, 1], range=["#2166ac", "#ffffff", "#b2182b"]),
                    legend=alt.Legend(orient="bottom", values=[-1, -0.5, 0, 0.5, 1]),
                ),
                alt.value("#c3c8cf"),
            ),
            tooltip=[
                "X:N",
                "Y:N",
                alt.Tooltip("valeur:N", title="r de Pearson"),
                alt.Tooltip("n:Q", title="Paires finies", format="d"),
            ],
        )
        .add_params(pair)
    )

    def choose_pair() -> None:
        selected = st.session_state[key].get("selection", {}).get("paire", [])
        if selected:
            cell = selected[-1]
            if cell.get("X") in variables and cell.get("Y") in variables:
                st.session_state[x_key], st.session_state[y_key] = cell["X"], cell["Y"]

    with st.container(height=650 if enlarged and len(variables) > 20 else "content", border=False):
        st.altair_chart(
            chart.properties(width=alt.Step(step), height=alt.Step(step)),
            key=key,
            width="content",
            theme=None,
            selection_mode="paire",
            on_select=choose_pair,
        )


def _matrix_view(
    measurements: pd.DataFrame, display: AnalysisDisplayStore, key: str
) -> tuple[str, str, float]:
    matrix = _matrix(measurements)
    variables = measurements.columns.tolist()
    size = len(variables)
    pair_count = size * (size - 1) // 2
    pair_label = "paire distincte" if pair_count == 1 else "paires distinctes"
    row_count = f"{len(measurements):,}".replace(",", " ")
    st.caption(
        f"{size} variable{'s' if size > 1 else ''} · {pair_count} {pair_label} hors diagonale · "
        f"{row_count} observation{'s' if len(measurements) > 1 else ''} après filtres. "
        "Les valeurs absentes, infinies et les messages "
        "texte sont écartés pour chaque paire. Le gris indique un coefficient indéfini."
    )
    x_key, y_key = f"{key}_x", f"{key}_y"
    defaults = (variables[0], variables[min(1, size - 1)])
    saved = display.settings.correlation_pair or defaults
    for widget, name, default in zip((x_key, y_key), saved, defaults, strict=True):
        if st.session_state.get(widget) not in variables:
            st.session_state[widget] = name if name in variables else default
    enlarged = False
    if size > 16:
        enlarged = st.checkbox(
            "Agrandir les cellules",
            value=display.settings.correlation_enlarged,
            key=f"{key}_enlarge",
        )
        display.save(correlation_enlarged=enlarged)
    _heatmap(matrix, variables, f"{key}_matrix", x_key, y_key, enlarged=enlarged)
    with st.expander(
        "Tableaux des coefficients et des effectifs", key=f"{key}_details", on_change="rerun"
    ) as tables:
        if tables.open:
            counts = st.radio(
                "Valeurs du tableau",
                ["Coefficients", "Paires finies"],
                horizontal=True,
                key=f"{key}_table",
            )
            st.dataframe(
                matrix.counts if counts == "Paires finies" else matrix.coefficients, width="stretch"
            )
    st.markdown("#### Nuage de points de la paire")
    st.caption("Cliquez sur une cellule ou choisissez les deux variables.")
    x_column, y_column = st.columns(2)
    x = x_column.selectbox("Variable X", variables, key=x_key, index=None)
    y = y_column.selectbox("Variable Y", variables, key=y_key, index=None)
    display.save(correlation_pair=(x, y))
    return x, y, matrix.coefficients.at[y, x]


def render_correlations(
    frame: pd.DataFrame,
    view: ObservationView,
    display: AnalysisDisplayStore,
    *,
    project_frame: pd.DataFrame | None = None,
    mode: str | None = None,
) -> None:
    key = f"correlations_{display.identity}"
    modes = {"matrix": "Matrice", "reference": "Par variable de référence"}
    if mode is None:
        st.subheader("Corrélations")
        mode = st.radio(
            "Vue des corrélations",
            list(modes),
            format_func=modes.get,
            index=list(modes).index(display.settings.correlation_view),
            key=f"{key}_view",
            horizontal=True,
        )
        display.save(correlation_view=mode)
    scopes = list(_SCOPES) if project_frame is not None else ["analysis", "subset"]
    saved_scope = display.settings.correlation_scope
    scope = st.radio(
        "Variables à comparer",
        scopes,
        format_func=_SCOPES.get,
        index=scopes.index(saved_scope) if saved_scope in scopes else 0,
        key=f"{key}_scope",
        horizontal=True,
    )
    display.save(correlation_scope=scope)
    source = project_frame if scope == "project" and project_frame is not None else frame
    from plant_energy_modeler.study import QUANTITATIVE, load_dictionary, source_folder

    dictionary = load_dictionary(source_folder(display.file.parent.parent, display.observation_key))
    measurements = correlation_measurements(source)
    if dictionary.tags:
        measurements = measurements[
            [
                c
                for c in measurements
                if c not in dictionary.tags or dictionary.tags[c].role in QUANTITATIVE
            ]
        ]
    numeric = measurements.columns.tolist()
    variables = numeric
    if scope == "project":
        st.caption(
            "Toutes les variables numériques de la feuille source active à l’étape affichée."
        )
    if scope == "subset":
        saved = display.settings.correlation_variables
        variables = st.multiselect(
            "Variables à corréler",
            numeric,
            default=numeric if saved is None else [v for v in saved if v in numeric],
            key=f"{key}_variables",
        )
        display.save(correlation_variables=variables)
    if not variables:
        st.info("Choisissez au moins une variable numérique pour calculer les corrélations.")
        return
    with st.expander("Groupes et période"):
        rows = _filter_rows(source, measurements[variables[0]], view, display)
    if not len(rows):
        st.info("Aucune observation après application des filtres, des groupes et de la période.")
        return
    visible = measurements[variables].iloc[rows]
    if mode == "reference":
        st.caption(
            f"{len(visible):,} observations après filtres. Chaque coefficient utilise "
            "les mesures finies communes à la référence et à la variable comparée."
        )
        x, y, coefficient = render_reference_correlations(visible, display, key)
    else:
        x, y, coefficient = _matrix_view(visible, display, key)
    with st.expander(
        "Spearman et corrélation partielle", key=key + "_common", on_change="rerun"
    ) as adjusted:
        if adjusted.open:
            from association_view import render_pair_review

            render_pair_review(visible.set_axis(rows), view, display, x, y, key)
    regression = st.checkbox(
        "Afficher la droite de régression",
        value=display.settings.correlation_regression,
        key=f"{key}_regression",
    )
    display.save(correlation_regression=regression)
    points = visible_pairs(measurements, rows, x, y)
    score, count = st.columns(2)
    score.metric("r de Pearson", f"{coefficient:.4f}" if np.isfinite(coefficient) else "Indéfini")
    count.metric("Paires finies", str(len(points)))
    if not np.isfinite(coefficient):
        if len(points) < 2:
            st.caption("Au moins deux paires finies sont nécessaires.")
        else:
            constants = list(
                dict.fromkeys(
                    name for axis, name in [("x", x), ("y", y)] if points[axis].nunique() == 1
                )
            )
            if constants:
                st.caption("Variance nulle sur ces paires pour " + ", ".join(constants) + ".")
            else:
                st.caption("Le coefficient est indéfini pour la plage numérique de ces mesures.")
    render_pair_plot(points, view, x, y, regression=regression, key=f"{key}_plot", show_count=False)
