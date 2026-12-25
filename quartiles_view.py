# ruff: noqa: RUF001
"""Compare group distributions and select the underlying individual observations."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from html import escape
from itertools import batched

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import qualitative

from analysis_display import AnalysisDisplayStore
from observation_view import ObservationView, draw_selectable
from plant_energy_modeler.quartiles import QuartileSample, summarize_quartiles
from plantmv_ui import st


@dataclass(frozen=True)
class SampleGroup:
    key: str
    label: str
    color: str
    rows: pd.Index
    symbol: str = "circle"
    size: int = 7


def _named_groups(view: ObservationView) -> list[SampleGroup]:
    rows = view.visible
    samples = view.rows_by_group(rows)
    groups = []
    for group in view.groups.groups:
        source = samples.get(group.name, rows[:0])
        if len(source):
            groups.append(
                SampleGroup(
                    "group/" + group.name, group.name, group.color, source, group.marker, group.size
                )
            )
    ungrouped = samples.get(None, rows[:0])
    if len(ungrouped):
        label = "Sans groupe" if view.groups.groups else "Observations visibles"
        used = {group.name for group in view.groups.groups}
        while label in used:
            label += " (sans affectation)"
        groups.append(SampleGroup("ungrouped", label, "#267299", ungrouped))
    return groups


def _column_groups(series: pd.Series, rows: pd.Index) -> list[SampleGroup]:
    # Factorize the complete column so colors remain stable when observation filters change.
    codes, levels = pd.factorize(series, sort=True)
    row_codes = codes[rows.to_numpy()]
    visible = pd.Series(row_codes).groupby(row_codes, sort=True).indices
    colors = [*qualitative.D3, *qualitative.Dark24]
    groups = []
    used: set[str] = set()
    for code in sorted(visible, key=lambda k: (k == -1, k)):
        positions = visible[code]
        if code == -1:
            token, label, color = "missing", "Valeur manquante", "#737f87"
        else:
            value = levels[code]
            token = f"{type(value).__name__}/{value!r}"
            label = str(value)
            color = colors[code % len(colors)]
        if label in used:
            qualifier = "sans valeur" if code == -1 else type(levels[code]).__name__
            label = f"{label} ({qualifier})"
            while label in used:
                label += f" ({qualifier})"
        used.add(label)
        groups.append(SampleGroup(token, label, color, rows.take(positions)))
    return groups


def _points(
    figure: go.Figure, points: pd.Series, group: SampleGroup, position: int, *, outliers: bool
) -> None:
    if points.empty:
        return
    ids = points.index.to_numpy(dtype=np.int64)
    # Jitter is deterministic and solely horizontal on the group axis.
    offsets = (((ids % 997) * 317) % 997 / 996.0 - 0.5) * 0.26 if len(ids) > 1 else 0.0
    status = "Hors moustaches" if outliers else "Dans les moustaches"
    figure.add_scattergl(
        x=np.broadcast_to(position + offsets, len(ids)),
        y=points.to_numpy(),
        mode="markers",
        name=group.label,
        legendgroup=group.key,
        showlegend=False,
        customdata=ids.reshape(-1, 1),
        text=(ids + 1).astype(str),
        marker={
            "color": group.color,
            "symbol": group.symbol,
            "size": group.size + (2 if outliers else 0),
            "opacity": 0.95 if outliers else 0.52,
        },
        selected={"marker": {"opacity": 1}},
        unselected={"marker": {"opacity": 0.35}},
        hovertemplate=(
            f"{escape(group.label)} · {status}<br>Valeur %{{y:.6g}}<br>"
            "Observation source %{text}<extra></extra>"
        ),
    )


def _add_box(figure: go.Figure, sample: QuartileSample, group: SampleGroup, position: int) -> None:
    box = sample.box
    if box is None:
        return
    tooltip = (
        f"{escape(group.label)}<br>Effectif {len(sample.finite)}<br>Q1 {box.q1:.6g}"
        f"<br>Médiane {box.median:.6g}<br>Q3 {box.q3:.6g}"
        f"<br>Moustaches {box.lower_whisker:.6g} à {box.upper_whisker:.6g}"
        f"<br>Bornes de Tukey {box.lower_bound:.6g} à {box.upper_bound:.6g}"
    )
    r, g, b = bytes.fromhex(group.color.lstrip("#"))
    figure.add_box(
        x=[position],
        q1=[box.q1],
        median=[box.median],
        q3=[box.q3],
        lowerfence=[box.lower_whisker],
        upperfence=[box.upper_whisker],
        orientation="v",
        name=group.label,
        legendgroup=group.key,
        line={"color": group.color},
        width=0.52,
        fillcolor=f"rgba({r},{g},{b},0.23)",
        showlegend=False,
        boxpoints=False,
        hoveron="boxes",
        hovertemplate=tooltip + "<extra></extra>",
    )


def _plot_variable(
    frame: pd.DataFrame,
    variable: str,
    groups: list[SampleGroup],
    all_points: bool,
    view: ObservationView,
    display: AnalysisDisplayStore,
) -> None:
    figure = go.Figure()
    records = []
    units = frame.attrs.get("plantmv_units", {})
    label = f"{variable} ({units[variable]})" if units.get(variable) else variable
    st.markdown(f"##### {label}")
    for position, group in enumerate(groups):
        series = frame[variable].iloc[group.rows].copy()
        series.index = group.rows
        sample = summarize_quartiles(series)
        box = sample.box
        records.append(
            {
                "Groupe": group.label,
                "Effectif fini": len(sample.finite),
                "Manquantes ou non finies": sample.missing,
                "Q1": box.q1 if box else None,
                "Médiane": box.median if box else None,
                "Q3": box.q3 if box else None,
                "Moustache basse": box.lower_whisker if box else None,
                "Moustache haute": box.upper_whisker if box else None,
                "Borne basse de Tukey": box.lower_bound if box else None,
                "Borne haute de Tukey": box.upper_bound if box else None,
                "Hors moustaches": int(sample.outside.sum()),
            }
        )
        _add_box(figure, sample, group, position)
        if all_points:
            _points(figure, sample.finite.loc[~sample.outside], group, position, outliers=False)
        _points(figure, sample.finite.loc[sample.outside], group, position, outliers=True)
    if figure.data:
        chart_key = hashlib.sha256((display.identity + "/" + variable).encode()).hexdigest()[:16]
        figure.update_layout(
            xaxis={
                "tickmode": "array",
                "tickvals": list(range(len(groups))),
                "ticktext": [escape(g.label) for g in groups],
                "range": [-0.6, len(groups) - 0.4],
                "automargin": True,
                "zeroline": False,
            },
            yaxis={"title": escape(label), "automargin": True},
            height=385,
            showlegend=False,
        )
        draw_selectable(
            figure, view, key=f"quartiles_{chart_key}", panel_chart_key=f"quartiles/{variable}"
        )
    else:
        st.info("Aucune valeur finie dans les groupes retenus pour cette variable.")
    empty_groups = [str(r["Groupe"]) for r in records if r["Effectif fini"] == 0]
    if figure.data and empty_groups:
        st.caption("Groupes sans mesure finie · " + ", ".join(empty_groups))
    if any(entry["Effectif fini"] == 1 for entry in records):
        st.caption(
            "Pour un groupe à une seule mesure finie, les quartiles et les moustaches coïncident."
        )
    with st.expander("Effectifs et quartiles"):
        st.dataframe(pd.DataFrame(records), hide_index=True, width="stretch")


def render_quartiles(
    frame: pd.DataFrame,
    view: ObservationView,
    display: AnalysisDisplayStore,
    *,
    project_frame: pd.DataFrame | None = None,
    show_title: bool = True,
) -> None:
    if show_title:
        st.subheader("Diagrammes de quartiles")
    choices = frame.select_dtypes(include="number").columns.tolist()
    if not choices:
        st.info("Cette analyse ne contient aucune variable numérique.")
        return
    settings = display.settings
    saved = settings.quartile_variables if settings.quartile_variables is not None else choices[:1]
    variables = st.multiselect(
        "Variables des diagrammes de quartiles",
        choices,
        default=[v for v in saved if v in choices],
        key=display.widget("quartile_variables"),
    )
    left, right = st.columns(2)
    by = left.radio(
        "Comparer selon",
        ["Groupes de l’analyse", "Une colonne"],
        index=int(settings.quartile_by_column),
        horizontal=True,
        key=display.widget("quartile_grouping"),
    )
    all_points = right.checkbox(
        "Afficher toutes les observations",
        value=settings.quartile_all_points,
        key=display.widget("quartile_all_points"),
    )
    by_column = by == "Une colonne"
    display.save(
        quartile_variables=variables, quartile_by_column=by_column, quartile_all_points=all_points
    )
    if not variables:
        st.info("Choisissez au moins une variable numérique.")
        return
    if view.visible.empty:
        st.info("Aucune observation ne satisfait les filtres de l’analyse.")
        return
    scope = "named"
    if by_column:
        context = project_frame if project_frame is not None else frame
        if not context.index.equals(frame.index):
            st.error("Les lignes du contexte et de l’analyse ne sont pas alignées.")
            return
        columns = [
            name for name in context if not pd.api.types.is_datetime64_any_dtype(context[name])
        ]
        columns.sort(key=lambda name: pd.api.types.is_numeric_dtype(context[name]))
        field = st.selectbox(
            "Colonne de comparaison",
            columns,
            index=columns.index(settings.quartile_column)
            if settings.quartile_column in columns
            else None,
            key=display.widget("quartile_column"),
            placeholder="Choisir une équipe, une saison ou une autre catégorie",
        )
        if field is None:
            return
        display.save(quartile_column=field)
        scope = "column/" + field
        try:
            groups = _column_groups(context[field], view.visible)
        except (TypeError, ValueError):
            st.error("Choisissez une colonne dont les valeurs sont des catégories simples.")
            return
    else:
        groups = _named_groups(view)
    mapping = {g.key: g for g in groups}
    previous = display.settings.quartile_groups.get(scope)
    default = list(mapping)[:8] if previous is None else [k for k in previous if k in mapping]
    group_key = display.widget(
        "quartile_group_list_" + hashlib.sha256(scope.encode()).hexdigest()[:12]
    )
    if st.session_state.get(group_key) != default:
        st.session_state[group_key] = default

    def save_groups() -> None:
        # Temporarily hidden categories survive changes to observation filters.
        unavailable = [k for k in previous or [] if k not in mapping]
        updated = {
            **display.settings.quartile_groups,
            scope: [*unavailable, *st.session_state[group_key]],
        }
        display.save(quartile_groups=updated)

    options = list(mapping)
    if len(groups) > 150:
        search = st.text_input("Rechercher des groupes", key=group_key + "_search")
        matches = [g.key for g in groups if search.casefold() in g.label.casefold()]
        options = list(dict.fromkeys([*default, *matches[:150]]))
        if len(matches) > 150:
            st.caption(
                f"{len(matches)} groupes correspondent à la recherche. "
                "Les 150 premiers sont proposés avec les groupes déjà sélectionnés."
            )
    selected = st.multiselect(
        "Groupes à comparer",
        options,
        format_func=lambda k: mapping[k].label,
        key=group_key,
        on_change=save_groups,
    )
    if len(groups) > 8 and previous is None:
        st.caption(
            "Les huit premiers groupes sont proposés initialement. "
            "Modifiez la sélection pour en comparer d’autres."
        )
    if not selected:
        st.info("Choisissez les groupes à comparer.")
        return
    st.caption(
        "La boîte va de Q1 à Q3 et son trait central indique la médiane. Les moustaches "
        "atteignent les mesures extrêmes dans les bornes de Tukey (1,5 × l’écart interquartile). "
        "Les points au-delà des moustaches sont affichés et sélectionnables."
    )
    groups = [mapping[k] for k in selected]
    for row in batched(variables, 2):
        panels = st.columns(2) if len(variables) > 1 else [st.container()]
        for panel, variable in zip(panels, row, strict=False):
            with panel:
                _plot_variable(frame, variable, groups, all_points, view, display)
