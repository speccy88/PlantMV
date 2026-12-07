"""Controls and point rendering shared by the exploratory charts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups
from plant_energy_modeler.workbench import load_observation_groups, save_observation_groups

_GROUP_COLORS = ("#c15330", "#27795e", "#7147a8", "#946711", "#3469a8", "#a54972")
_SYMBOLS = {
    "circle": "Cercle",
    "square": "Carré",
    "diamond": "Losange",
    "triangle-up": "Triangle",
    "cross": "Croix",
    "x": "Croix diagonale",
}
_BASE_COLOR = "#246c99"


@dataclass(frozen=True)
class ObservationView:
    key: str
    groups: ObservationGroups
    selection: frozenset[int]
    visible: pd.Index
    revision: int

    def labels(self, rows: pd.Index) -> pd.Series:
        membership = {row: group.name for group in self.groups.groups for row in group.rows}
        return pd.Series(rows.map(membership), index=rows, dtype="string")


def _selection_key(key: str) -> str:
    return f"observation_selection_{key}"


def _clear_selection(key: str) -> None:
    set_observation_selection(key, ())


def set_observation_selection(key: str, rows: tuple[int, ...]) -> None:
    st.session_state[_selection_key(key)] = rows
    revision_key = f"observation_revision_{key}"
    st.session_state[revision_key] = st.session_state.get(revision_key, 0) + 1


def _edit_groups(
    root: Path, key: str, groups: ObservationGroups, selection: frozenset[int]
) -> None:
    names = {group.name: group for group in groups.groups}
    editing = st.selectbox(
        "Groupe à modifier",
        list(names),
        index=None,
        placeholder="Nouveau groupe",
        key=f"observation_group_edit_{key}",
    )
    group = names.get(editing)
    default_color = group.color if group else _GROUP_COLORS[len(names) % len(_GROUP_COLORS)]
    with st.form(f"observation_group_style_{key}_{editing}"):
        name = editing
        if group is None:
            name = st.text_input("Nom du nouveau groupe", max_chars=80)
        left, middle, right = st.columns([0.7, 1.2, 1])
        color = left.color_picker("Couleur", value=default_color)
        symbols = list(_SYMBOLS)
        marker = middle.selectbox(
            "Symbole",
            symbols,
            index=symbols.index(group.marker) if group else 0,
            format_func=_SYMBOLS.__getitem__,
        )
        size = right.slider("Taille du marqueur", 2, 20, group.size if group else 7)
        add_selection = group is None or st.checkbox(
            "Ajouter la sélection à ce groupe", disabled=not selection
        )
        submitted = st.form_submit_button(
            "Enregistrer le groupe", disabled=group is None and not selection
        )
    if submitted:
        try:
            name = (name or "").strip()
            if group is None and any(name.casefold() == existing.casefold() for existing in names):
                raise ValueError("Choisissez un nom différent des groupes existants.")
            style = ObservationGroup.model_validate(
                {"name": name, "color": color, "marker": marker, "size": size}
            )
            if style.name != editing and not selection:
                raise ValueError("Sélectionnez des observations dans un graphique.")
            current = load_observation_groups(root, key)
            updated = current.assign(style, selection if add_selection else ())
            save_observation_groups(root, key, updated)
        except (PlantEnergyModelerError, ValueError) as exc:
            st.error(str(exc))
        else:
            _clear_selection(key)
            st.rerun()


def observation_controls(
    root: Path, key: str, frame: pd.DataFrame, groups: ObservationGroups, included: pd.Index
) -> ObservationView:
    selected = frozenset(st.session_state.get(_selection_key(key), ()))
    with st.expander("Sélection et groupes", expanded=bool(selected)):
        st.caption(
            "Cliquez sur un point ou utilisez le rectangle ou le lasso dans la barre du graphique."
        )
        selection_label = (
            "observation sélectionnée" if len(selected) == 1 else "observations sélectionnées"
        )
        st.caption(f"{len(selected):,} {selection_label}")
        st.button(
            "Effacer la sélection",
            key=f"observation_clear_{key}",
            disabled=not selected,
            on_click=_clear_selection,
            args=(key,),
        )
        _edit_groups(root, key, groups, selected)

    mask = np.isin(np.arange(len(frame)), included)
    with st.expander("Filtres communs aux graphiques"):
        names = [group.name for group in groups.groups]
        hidden = st.multiselect(
            "Groupes masqués",
            [None, *names],
            format_func=lambda name: "Sans groupe" if name is None else name,
            key=f"observation_hidden_{key}",
        )
        if hidden:
            hidden_rows = {
                row for group in groups.groups if group.name in hidden for row in group.rows
            }
            mask &= ~np.isin(np.arange(len(frame)), list(hidden_rows))
            if None in hidden:
                grouped = {row for group in groups.groups for row in group.rows}
                mask &= np.isin(np.arange(len(frame)), list(grouped))
        if (
            st.checkbox(
                "Afficher uniquement la sélection",
                disabled=not selected,
                key=f"observation_filter_selection_{key}",
            )
            and selected
        ):
            mask &= np.isin(np.arange(len(frame)), list(selected))
        columns = st.multiselect(
            "Variables à filtrer par valeur",
            frame.select_dtypes(include="number").columns.tolist(),
            key=f"observation_filters_{key}",
        )
        for column in columns:
            left, right = st.columns(2)
            lower = left.number_input(
                f"Minimum de {column}", value=None, key=f"filter_min_{key}_{column}"
            )
            upper = right.number_input(
                f"Maximum de {column}", value=None, key=f"filter_max_{key}_{column}"
            )
            if lower is not None and upper is not None and lower > upper:
                st.error(f"Vérifiez les bornes de {column}. Le minimum dépasse le maximum.")
                continue
            values = frame[column]
            if lower is not None:
                mask &= values.ge(lower).to_numpy(dtype=bool, na_value=False)
            if upper is not None:
                mask &= values.le(upper).to_numpy(dtype=bool, na_value=False)
        st.button(
            "Sélectionner les observations visibles",
            key=f"observation_select_visible_{key}",
            disabled=not mask.any(),
            on_click=set_observation_selection,
            args=(key, tuple(np.flatnonzero(mask).tolist())),
            help="Utilisez ensuite Sélection et groupes pour enregistrer ce sous-ensemble.",
        )
    return ObservationView(
        key,
        groups,
        selected,
        pd.Index(np.flatnonzero(mask)),
        st.session_state.get(f"observation_revision_{key}", 0),
    )


def add_observation_points(
    figure: go.Figure,
    points: pd.DataFrame,
    view: ObservationView,
    *,
    name: str,
    color: str = _BASE_COLOR,
    heat: pd.Series | None = None,
    heat_title: str = "",
) -> None:
    """Draw points indexed by zero-based source row and retain that identity in selection events."""

    labels = view.labels(points.index)

    def trace(data: pd.DataFrame, label: str, marker: dict[str, object]) -> None:
        if data.empty:
            return
        selected = np.flatnonzero(data.index.isin(view.selection)).tolist()
        show_legend = not any(trace.name == label and trace.showlegend for trace in figure.data)
        figure.add_trace(
            go.Scattergl(
                x=data["x"],
                y=data["y"],
                mode="markers",
                name=label,
                legendgroup=label,
                showlegend=show_legend,
                customdata=data.index.to_numpy().reshape(-1, 1),
                text=data["info"],
                hovertemplate="%{text}<extra>%{fullData.name}</extra>",
                marker=marker,
                selectedpoints=selected if view.selection else None,
                selected={"marker": {"opacity": 1}},
                unselected={"marker": {"opacity": 0.35}},
            )
        )

    base = points.loc[labels.isna()]
    marker = {"color": color, "size": 5, "symbol": "circle", "opacity": 0.7}
    if heat is None:
        trace(base, name, marker)
    else:
        values = heat.reindex(base.index)
        finite = np.isfinite(values.to_numpy(dtype=float, na_value=np.nan))
        trace(
            base.loc[finite],
            name,
            {
                **marker,
                "color": values.loc[finite].tolist(),
                "colorscale": "RdYlGn",
                "colorbar": {"title": heat_title},
                "showscale": True,
            },
        )
        trace(base.loc[~finite], name, {**marker, "color": "#8495a0"})
    for group in view.groups.groups:
        trace(
            points.loc[labels.eq(group.name).fillna(False)],
            group.name,
            {
                "color": group.color,
                "symbol": group.marker,
                "size": group.size,
                "opacity": 0.82,
            },
        )


def draw_selectable(figure: go.Figure, view: ObservationView, *, key: str) -> None:
    chart_key = f"observation_chart_{view.key}_{key}"

    def receive_selection() -> None:
        event = st.session_state[chart_key]
        rows = set()
        for point in event["selection"]["points"]:
            data = point.get("customdata")
            if isinstance(data, list) and data and isinstance(data[0], int):
                rows.add(data[0])
                continue
            curve = point.get("curve_number")
            index = point.get("point_number", point.get("point_index"))
            if not isinstance(curve, int) or not 0 <= curve < len(figure.data):
                continue
            positions = figure.data[curve].customdata
            if positions is not None and isinstance(index, int) and 0 <= index < len(positions):
                rows.add(int(positions[index][0]))
        if rows:
            set_observation_selection(view.key, tuple(sorted(rows.intersection(view.visible))))

    figure.update_layout(
        template="plotly_white",
        dragmode="select",
        clickmode="event+select",
        margin={"l": 18, "r": 18, "t": 20, "b": 20},
        selectionrevision=view.revision,
        legend={"orientation": "h", "y": -0.18},
    )
    st.plotly_chart(
        figure,
        key=chart_key,
        on_select=receive_selection,
        selection_mode=("points", "box", "lasso"),
        config={"displaylogo": False, "displayModeBar": True},
        width="stretch",
    )
