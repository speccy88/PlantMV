# ruff: noqa: RUF001
"""Controls and point rendering shared by the exploratory charts."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from name_suggestions import available_name, refresh_name
from plant_energy_modeler.display_filters import (
    DisplayFilters,
    load_display_filters,
    update_display_filters,
)
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups
from plant_energy_modeler.workbench import update_observation_groups
from plantmv_ui import st
from plot_view import remember_plot_view, scoped_chart_key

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
GROUP_NAME_DRAFT_PREFIX = "observation_group_draft_"
_GROUP_ACTIONS = {
    "move": "Déplacer les points vers ce groupe",
    "keep": "Ajouter les points et conserver leurs groupes actuels",
}


@dataclass(frozen=True)
class ObservationView:
    key: str
    groups: ObservationGroups
    selection: frozenset[int]
    visible: pd.Index
    revision: int
    hidden: frozenset[str | None] = frozenset()

    selection_scope: str | None = None
    svg_points: bool = False
    model_scope: str | None = None

    @property
    def model_key(self) -> str:
        """Identify shared fitted-model settings independently of the active chart."""
        return self.selection_key if self.model_scope is None else self.model_scope

    @property
    def selection_key(self) -> str:
        """All charts of the analysis publish to the same source-row selection."""
        return self.key if self.selection_scope is None else self.selection_scope

    @cached_property
    def memberships(self) -> dict[int, list[str]]:
        names: dict[int, list[str]] = defaultdict(list)
        for group in self.groups.groups:
            for row in group.rows:
                names[row].append(group.name)
        return dict(names)

    def labels(self, rows: pd.Index) -> pd.Series:
        names = [" · ".join(self.memberships.get(row, ())) or pd.NA for row in rows]
        return pd.Series(names, index=rows, dtype="string")

    def rows_by_group(self, rows: pd.Index) -> dict[str | None, pd.Index]:
        """Sample each shown group independently, retaining the order of the source rows."""
        samples: dict[str | None, pd.Index] = {
            group.name: rows[rows.isin(group.rows)]
            for group in self.groups.groups
            if group.name not in self.hidden
        }
        if None not in self.hidden:
            samples[None] = rows[~rows.isin(self.memberships)]
        return samples


@dataclass(frozen=True)
class _ChartSelection:
    key: str
    fingerprint: bytes
    initial_rows: frozenset[int]
    revision: int


def _selection_key(key: str) -> str:
    return f"observation_selection_{key}"


def _clear_selection(key: str) -> None:
    set_observation_selection(key, ())


def set_observation_selection(
    key: str, rows: tuple[int, ...], *, origin: _ChartSelection | None = None
) -> None:
    st.session_state[_selection_key(key)] = rows
    st.session_state[f"observation_pending_selection_{key}"] = True
    st.session_state[f"observation_chart_origin_{key}"] = origin
    revision_key = f"observation_revision_{key}"
    st.session_state[revision_key] = st.session_state.get(revision_key, 0) + 1


@st.fragment
def _new_group_name(name_input: str, draft_key: str, suggested: str) -> None:
    # Commit the draft on blur or Enter without rerendering the chart the user
    # is about to select. The separate session value survives a hidden editor.
    def remember_name() -> None:
        value = st.session_state.get(name_input)
        if value is not None and value.strip() and value != suggested:
            st.session_state[draft_key] = value
        else:
            st.session_state.pop(draft_key, None)

    if name_input not in st.session_state and draft_key in st.session_state:
        st.session_state[name_input] = st.session_state[draft_key]
    refresh_name(name_input, suggested)
    st.text_input(
        "Nom du nouveau groupe",
        max_chars=80,
        key=name_input,
        on_change=remember_name,
        help="Conservez le nom proposé ou donnez au groupe un nom décrivant la sélection.",
    )


def _edit_groups(root: Path, view: ObservationView) -> None:
    key, groups, selection = view.key, view.groups, view.selection
    names = {group.name: group for group in groups.groups}
    editor_key = f"observation_group_edit_{key}"
    confirmation_key = f"observation_group_confirm_{key}"
    editing = st.selectbox(
        "Groupe à modifier",
        list(names),
        index=None,
        placeholder="Nouveau groupe",
        key=editor_key,
        on_change=lambda: st.session_state.pop(confirmation_key, None),
    )
    group = names.get(editing)
    default_color = group.color if group else _GROUP_COLORS[len(names) % len(_GROUP_COLORS)]
    form_variant = f"edit_{group.name}" if group else f"new_{len(names)}"
    form_key = f"observation_group_style_{key}_{form_variant}"
    error_key = f"observation_group_error_{key}"
    created_key = f"observation_group_created_{key}"
    draft_key = f"{GROUP_NAME_DRAFT_PREFIX}{key}"
    name_input = f"observation_group_name_{key}"
    overlap = groups.rows_in_other_groups(selection, editing)
    action_key = f"{form_key}_membership_{view.revision}"

    suggested = available_name("Groupe", names, numbered=True)
    if group is None:
        _new_group_name(name_input, draft_key, suggested)

    def save_group() -> None:
        try:
            entered = st.session_state.get(name_input, st.session_state.get(draft_key, "")).strip()
            automatic = group is None and (not entered or entered == suggested)
            name = editing or entered or suggested
            style = ObservationGroup(
                name=name,
                color=st.session_state[f"{form_key}_color"],
                marker=st.session_state[f"{form_key}_marker"],
                size=st.session_state[f"{form_key}_size"],
            )
            if style.name != editing and not selection:
                raise ValueError("Sélectionnez des observations dans un graphique.")
            add_selection = group is None or st.session_state[f"{form_key}_add_selection"]
            rows = selection if add_selection else frozenset()
            action = st.session_state.get(action_key)

            def assign_group(current: ObservationGroups) -> ObservationGroups:
                nonlocal name
                existing_names = [item.name for item in current.groups]
                if automatic:
                    name = available_name("Groupe", existing_names, numbered=True)
                elif group is None and any(
                    name.casefold() == existing.casefold() for existing in existing_names
                ):
                    raise ValueError("Choisissez un nom différent des groupes existants.")
                if action is None and current.rows_in_other_groups(rows, editing):
                    raise ValueError(
                        "Choisissez une action pour les observations déjà affectées à un groupe."
                    )
                return current.assign(
                    style.model_copy(update={"name": name}), rows, keep_memberships=action == "keep"
                )

            update_observation_groups(root, key, assign_group)
        except (PlantEnergyModelerError, OSError, ValueError) as exc:
            st.session_state[error_key] = str(exc)
        else:
            if group is None:
                st.session_state.pop(name_input, None)
                st.session_state.pop(draft_key, None)
                st.session_state[created_key] = name
            _clear_selection(key)

    with st.form(form_key):
        left, middle, right = st.columns([0.7, 1.2, 1])
        left.color_picker("Couleur", value=default_color, key=f"{form_key}_color")
        symbols = list(_SYMBOLS)
        middle.selectbox(
            "Symbole",
            symbols,
            index=symbols.index(group.marker) if group else 0,
            format_func=_SYMBOLS.__getitem__,
            key=f"{form_key}_marker",
        )
        right.slider(
            "Taille du marqueur", 2, 20, group.size if group else 7, key=f"{form_key}_size"
        )
        if group is not None:
            st.checkbox(
                "Ajouter la sélection à ce groupe",
                disabled=not selection,
                key=f"{form_key}_add_selection",
            )
        if overlap:
            label = (
                "observation sélectionnée est déjà affectée"
                if len(overlap) == 1
                else "observations sélectionnées sont déjà affectées"
            )
            st.caption(f"{len(overlap):,} {label} à un autre groupe.")
            st.radio(
                "Observations déjà dans un groupe",
                list(_GROUP_ACTIONS),
                index=None,
                format_func=_GROUP_ACTIONS.__getitem__,
                key=action_key,
                help="Ce choix s’applique aux observations ajoutées à ce groupe."
                if group is not None
                else None,
            )
        st.form_submit_button(
            "Enregistrer le groupe",
            disabled=group is None and not selection,
            on_click=save_group,
        )
    if group is not None:
        _group_removal(root, key, group.name, editor_key, confirmation_key, error_key)
    if error := st.session_state.pop(error_key, None):
        st.error(error)


def _group_removal(
    root: Path, key: str, name: str, editor_key: str, confirmation_key: str, error_key: str
) -> None:
    if st.session_state.get(confirmation_key) != name:
        st.button(
            "Supprimer le groupe",
            key=f"observation_group_remove_{key}",
            on_click=st.session_state.__setitem__,
            args=(confirmation_key, name),
        )
        return

    def delete_group() -> None:
        try:
            update_observation_groups(root, key, lambda current: current.remove_group(name))
        except (PlantEnergyModelerError, OSError, ValueError) as exc:
            st.session_state[error_key] = str(exc)
            return
        st.session_state.pop(confirmation_key, None)
        st.session_state.pop(editor_key, None)
        st.session_state.pop(f"observation_hidden_{key}", None)
        st.session_state[f"observation_group_deleted_{key}"] = name
        try:
            update_display_filters(
                root,
                key,
                lambda current: current.model_copy(
                    update={"hidden": [group for group in current.hidden if group != name]}
                ),
            )
        except (PlantEnergyModelerError, OSError, ValueError) as exc:
            st.session_state[f"observation_group_filter_error_{key}"] = str(exc)

    st.warning(
        f"Supprimer le groupe « {name} » dans toutes les feuilles de cette analyse ? "
        "Les observations de ce groupe conservent leurs autres appartenances. "
        "Les rognages enregistrés s’appliquent "
        "selon leur état dans Prétraitement."
    )
    confirm, cancel = st.columns(2, gap="small")
    confirm.button(
        "Confirmer la suppression", key=f"observation_group_delete_{key}", on_click=delete_group
    )
    cancel.button(
        "Annuler",
        key=f"observation_group_cancel_{key}",
        on_click=lambda: st.session_state.pop(confirmation_key, None),
    )


def render_observation_groups(
    root: Path, view: ObservationView, *, beside_scores: bool = False
) -> None:
    selected = view.selection
    selection_label = (
        "observation sélectionnée" if len(selected) == 1 else "observations sélectionnées"
    )
    st.caption(f"{len(selected):,} {selection_label}")
    with st.expander("Sélection et groupes", expanded=beside_scores and bool(selected)):
        st.caption(
            "Cliquez sur un point ou utilisez le rectangle ou le lasso dans la barre du graphique."
        )
        st.button(
            "Effacer la sélection",
            key=f"observation_clear_{view.key}",
            disabled=not selected,
            on_click=_clear_selection,
            args=(view.key,),
        )
        _edit_groups(root, view)
    if created := st.session_state.pop(f"observation_group_created_{view.key}", None):
        st.success(f"Groupe « {created} » enregistré.")
    if deleted := st.session_state.pop(f"observation_group_deleted_{view.key}", None):
        st.success(f"Groupe « {deleted} » supprimé.")
    if error := st.session_state.pop(f"observation_group_filter_error_{view.key}", None):
        st.warning(f"La mise à jour des groupes masqués a échoué. {error}")
    if beside_scores and view.groups.groups:
        from sheet_view import render_group_grid_link

        render_group_grid_link(root, key=view.key)


def _current_selection(key: str, stored: DisplayFilters) -> frozenset[int]:
    rows = st.session_state.setdefault(_selection_key(key), tuple(stored.selection))
    return frozenset(rows)


def _persist_selection(root: Path | None, key: str, selected: frozenset[int]) -> None:
    if st.session_state.pop(f"observation_pending_selection_{key}", False) and root is not None:
        update_display_filters(
            root,
            key,
            lambda current: current.model_copy(
                update={
                    "selection": sorted(selected),
                    "only_selected": bool(selected) and current.only_selected,
                }
            ),
        )


def preparation_observations(
    root: Path, key: str, groups: ObservationGroups, included: pd.Index
) -> ObservationView:
    """Use the shared selection and all retained rows when editing the preparation."""
    selected = _current_selection(key, load_display_filters(root, key))
    _persist_selection(root, key, selected)
    return ObservationView(
        key, groups, selected, included, st.session_state.get(f"observation_revision_{key}", 0)
    )


def observation_controls(
    key: str,
    frame: pd.DataFrame,
    groups: ObservationGroups,
    included: pd.Index,
    *,
    root: Path | None = None,
) -> ObservationView:
    stored = load_display_filters(root, key) if root is not None else DisplayFilters()
    selected = _current_selection(key, stored)
    pending_key = f"observation_pending_selection_{key}"
    if st.session_state.get(pending_key) and not selected:
        st.session_state[f"observation_filter_selection_{key}"] = False
        stored = stored.model_copy(update={"only_selected": False})

    def save_control(control: str, widget: str) -> None:
        if root is not None:
            update_display_filters(
                root,
                key,
                lambda current: current.model_copy(update={control: st.session_state[widget]}),
            )

    numeric = frame.select_dtypes(include="number").columns.tolist()

    def save_columns() -> None:
        if root is None:
            return
        chosen = st.session_state[f"observation_filters_{key}"]

        def change(current: DisplayFilters) -> DisplayFilters:
            ranges = {c: value for c, value in current.ranges.items() if c not in numeric}
            ranges.update({c: current.ranges.get(c, (None, None)) for c in chosen})
            return current.model_copy(update={"ranges": ranges})

        update_display_filters(root, key, change)

    def save_bounds(column: str) -> None:
        if root is None:
            return
        lower = st.session_state.get(f"filter_min_{key}_{column}")
        upper = st.session_state.get(f"filter_max_{key}_{column}")
        if lower is None or upper is None or lower <= upper:
            update_display_filters(
                root,
                key,
                lambda current: current.model_copy(
                    update={"ranges": {**current.ranges, column: (lower, upper)}}
                ),
            )

    def reset_filters() -> None:
        if root is not None:
            update_display_filters(
                root,
                key,
                lambda current: current.model_copy(
                    update={"hidden": [], "ranges": {}, "only_selected": False}
                ),
            )
        st.session_state[f"observation_hidden_{key}"] = []
        st.session_state[f"observation_filters_{key}"] = []
        st.session_state[f"observation_filter_selection_{key}"] = False
        for state_key in list(st.session_state):
            if state_key.startswith((f"filter_min_{key}_", f"filter_max_{key}_")):
                st.session_state.pop(state_key)

    mask = np.isin(np.arange(len(frame)), included)
    criteria = []
    with st.expander("Filtres d’affichage de l’analyse"):
        st.caption(
            "Les feuilles de cette analyse partagent ces critères. Chaque observation affichée "
            "doit les respecter tous après l’étape de préparation choisie. Les statistiques des "
            "variables utilisent les observations visibles. Dans l’ACP simple, les filtres "
            "masquent des points et conservent les axes calculés. Pour exclure des lignes ou "
            "des cellules du calcul, ouvrez Prétraitement et choisissez Rognage."
        )
        names = [group.name for group in groups.groups]
        hidden = st.multiselect(
            "Groupes masqués",
            [None, *names],
            format_func=lambda name: "Sans groupe" if name is None else name,
            default=None
            if f"observation_hidden_{key}" in st.session_state
            else [group for group in stored.hidden if group is None or group in names],
            key=f"observation_hidden_{key}",
            on_change=save_control,
            args=("hidden", f"observation_hidden_{key}"),
            help="Une observation reste visible si au moins un de ses groupes est affiché.",
        )
        if hidden:
            criteria.append(
                "Groupes masqués · " + ", ".join(name or "Sans groupe" for name in hidden)
            )
            shown = {
                row for group in groups.groups if group.name not in hidden for row in group.rows
            }
            if None in hidden:
                mask &= np.isin(np.arange(len(frame)), list(shown))
            else:
                blocked = {
                    row for group in groups.groups if group.name in hidden for row in group.rows
                }
                mask &= ~np.isin(np.arange(len(frame)), list(blocked - shown))
        only_selected = st.checkbox(
            "Afficher uniquement la sélection",
            disabled=not selected,
            value=stored.only_selected and bool(selected),
            key=f"observation_filter_selection_{key}",
            on_change=save_control,
            args=("only_selected", f"observation_filter_selection_{key}"),
            help="Affiche les points sélectionnés qui respectent les autres critères.",
        )
        if only_selected and selected:
            criteria.append("Sélection active uniquement")
            mask &= np.isin(np.arange(len(frame)), list(selected))
        columns = st.multiselect(
            "Variables à filtrer par valeur",
            numeric,
            default=[name for name in stored.ranges if name in numeric],
            key=f"observation_filters_{key}",
            on_change=save_columns,
            help="Les bornes sont incluses. Avec une borne active, une valeur manquante "
            "pour cette variable écarte la ligne de l’affichage.",
        )
        for column in columns:
            left, right = st.columns(2)
            lower_default, upper_default = stored.ranges.get(column, (None, None))
            lower = left.number_input(
                f"Minimum de {column}",
                value=lower_default,
                key=f"filter_min_{key}_{column}",
                on_change=save_bounds,
                args=(column,),
            )
            upper = right.number_input(
                f"Maximum de {column}",
                value=upper_default,
                key=f"filter_max_{key}_{column}",
                on_change=save_bounds,
                args=(column,),
            )
            if lower is not None and upper is not None and lower > upper:
                st.error(
                    f"Le minimum de {column} dépasse le maximum. "
                    "Les dernières bornes valides restent appliquées."
                )
                lower, upper = stored.ranges.get(column, (None, None))
            values = frame[column]
            if lower is not None:
                mask &= values.ge(lower).to_numpy(dtype=bool, na_value=False)
            if upper is not None:
                mask &= values.le(upper).to_numpy(dtype=bool, na_value=False)
            if lower is not None and upper is not None:
                criteria.append(f"{lower:g} ≤ {column} ≤ {upper:g}")
            elif lower is not None:
                criteria.append(f"{column} ≥ {lower:g}")
            elif upper is not None:
                criteria.append(f"{column} ≤ {upper:g}")
        visible_count = int(mask.sum())
        label = "observation visible" if visible_count == 1 else "observations visibles"
        st.text(f"{visible_count} {label} sur {len(included)} à cette étape")
        st.text(" · ".join(criteria) if criteria else "Aucun critère d’affichage actif.")
        unavailable = [
            name
            for name, bounds in stored.ranges.items()
            if name not in numeric and any(limit is not None for limit in bounds)
        ]
        if unavailable:
            st.caption(
                "Filtres suspendus sur cette feuille car ces variables sont absentes à l’étape "
                "choisie ou de la sélection de variables · " + ", ".join(unavailable)
            )
        st.button(
            "Réinitialiser les filtres",
            key=f"observation_reset_filters_{key}",
            on_click=reset_filters,
            disabled=not (hidden or only_selected or columns or stored.ranges),
            help="Rétablit l’affichage de tous les groupes et efface les bornes de cette analyse. "
            "Les points sélectionnés et les étapes de prétraitement sont conservés.",
        )
        selected_by_button = st.button(
            "Sélectionner les observations visibles",
            key=f"observation_select_visible_{key}",
            disabled=not mask.any(),
            help="Utilisez ensuite Sélection et groupes pour enregistrer ce sous-ensemble.",
        )
        if selected_by_button:
            # Use this run's filter values even if the last bound and click arrive together.
            rows = tuple(np.flatnonzero(mask).tolist())
            set_observation_selection(key, rows)
            selected = frozenset(rows)
    _persist_selection(root, key, selected)
    if selected_by_button:
        st.rerun()
    return ObservationView(
        key,
        groups,
        selected,
        pd.Index(np.flatnonzero(mask)),
        st.session_state.get(f"observation_revision_{key}", 0),
        frozenset(hidden),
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
    trace_type: type[go.Scatter] | type[go.Scattergl] = go.Scattergl,
) -> None:
    """Draw points indexed by zero-based source row and retain that identity in selection events."""

    # Browsers have a limited number of simultaneous WebGL contexts. Long sheets
    # keep all linked points selectable when Plotly redraws them after a selection.
    if view.svg_points:
        trace_type = go.Scatter
    samples = view.rows_by_group(points.index)
    info = points["info"]
    shared = {
        row: "<br>Groupes · " + escape(" · ".join(names))
        for row, names in view.memberships.items()
        if len(names) > 1
    }
    if shared:
        membership_info = pd.Series(points.index.map(shared), index=points.index, dtype="string")
        info = info + membership_info.fillna("")
    visible_heat = None
    gradient = False
    if heat is not None:
        measurements = pd.to_numeric(heat, errors="coerce").replace([np.inf, -np.inf], np.nan)
        visible_heat = measurements.reindex(points.index)
        title = escape(heat_title or "Mesure")
        info = info + "<br>" + title + " · " + visible_heat.astype("string").fillna("Indisponible")
        if visible_heat.notna().any():
            # Use all projected rows to keep a value's color stable as filters change.
            low, high = measurements.min(), measurements.max()
            gradient = low < high
            if gradient:
                figure.update_layout(
                    coloraxis={
                        "cmin": low,
                        "cmax": high,
                        "cauto": False,
                        "colorscale": "RdYlGn",
                        "colorbar": {"title": {"text": title}},
                        "showscale": True,
                    }
                )

    def trace(rows: pd.Index, label: str, marker: dict[str, object]) -> None:
        data = points.loc[rows]
        if data.empty:
            return
        show_legend = not any(trace.name == label and trace.showlegend for trace in figure.data)
        figure.add_trace(
            trace_type(
                x=data["x"],
                y=data["y"],
                mode="markers",
                name=label,
                legendgroup=label,
                showlegend=show_legend,
                customdata=data.index.to_numpy().reshape(-1, 1),
                text=info.loc[data.index],
                hovertemplate="%{text}<extra>%{fullData.name}</extra>",
                marker=marker,
                selected={"marker": {"opacity": 1}},
                unselected={"marker": {"opacity": 0.35}},
            )
        )

    def draw_group(rows: pd.Index, label: str, marker: dict[str, object]) -> None:
        if visible_heat is None:
            trace(rows, label, marker)
            return
        available = visible_heat.loc[rows].notna().to_numpy()
        measured = rows[available]
        if gradient:
            style = {"color": visible_heat.loc[measured].tolist(), "coloraxis": "coloraxis"}
        else:
            # A constant measure has one midpoint color with a border for visibility.
            style = {"color": "#ffffbf", "line": {"width": 1, "color": "#756b48"}}
        trace(measured, label, {**marker, **style})
        trace(rows[~available], label, {**marker, "color": "#657480"})

    if None in samples:
        while name in samples:
            name += " (sans affectation)"
        draw_group(
            samples[None], name, {"color": color, "size": 5, "symbol": "circle", "opacity": 0.7}
        )
    for group in view.groups.groups:
        if group.name not in samples:
            continue
        draw_group(
            samples[group.name],
            group.name,
            {
                "color": group.color,
                "symbol": group.marker,
                "size": group.size,
                "opacity": 0.82,
            },
        )


def draw_selectable(
    figure: go.Figure, view: ObservationView, *, key: str, panel_chart_key: str | None = None
) -> None:
    chart_key = scoped_chart_key(f"observation_chart_{view.key}_{key}")
    fingerprint = hashlib.sha256(figure.to_json().encode()).digest()
    origin_key = f"observation_chart_origin_{view.selection_key}"
    origin = st.session_state.get(origin_key)
    # Streamlit includes the figure in the widget identity. Preserve the specification
    # of the initiating chart so Plotly keeps the user's outline, zoom and active tool.
    if (
        origin is not None
        and origin.key == chart_key
        and origin.fingerprint == fingerprint
        and chart_key in st.session_state
    ):
        rendered = origin
    else:
        if origin is not None and origin.key == chart_key:
            st.session_state.pop(origin_key, None)
        rendered = _ChartSelection(chart_key, fingerprint, view.selection, view.revision)
    if rendered.initial_rows:
        selected = list(rendered.initial_rows)
        for trace in figure.data:
            if trace.customdata is not None:
                rows = np.asarray(trace.customdata)[:, 0]
                trace.selectedpoints = np.flatnonzero(np.isin(rows, selected)).tolist()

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
        selected_rows = rows.intersection(view.visible)
        if selected_rows:
            set_observation_selection(
                view.selection_key, tuple(sorted(selected_rows)), origin=rendered
            )

    figure.update_layout(
        template="plotly_white",
        dragmode="select",
        clickmode="event+select",
        margin={"l": 18, "r": 18, "t": 20, "b": 20, **figure.layout.margin.to_plotly_json()},
        selectionrevision=rendered.revision,
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.30,
            **figure.layout.legend.to_plotly_json(),
        },
    )
    with remember_plot_view(figure, key, panel_chart_key=panel_chart_key):
        st.plotly_chart(
            figure,
            key=chart_key,
            on_select=receive_selection,
            selection_mode=("points", "box", "lasso"),
            config={"displaylogo": False, "displayModeBar": True},
            width="stretch",
        )
