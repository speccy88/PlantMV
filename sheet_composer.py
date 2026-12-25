"""Composition controls for the graphs, tables and analyses on one sheet."""

from __future__ import annotations

import hashlib
from itertools import cycle
from pathlib import Path

from streamlit.delta_generator import DeltaGenerator

from analysis_display import AnalysisDisplayStore
from plant_energy_modeler.analysis_sheets import AnalysisSheet
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.sheet_layout import (
    ScoreStyle,
    SheetBlock,
    SheetLayout,
    load_layout,
    save_layout,
)
from plantmv_ui import st
from sheet_help_content import PANEL_HELP, PANEL_SECTIONS

SCORE_KIND = "pca_scores"


def _score_options(
    key: str, style: ScoreStyle, variables: list[str], groups: list[str]
) -> ScoreStyle:
    mode = st.radio(
        "Coloration",
        ["group", "value"],
        index=0 if style.color_mode == "group" else 1,
        format_func={"group": "Par groupe", "value": "Par valeur de variable"}.__getitem__,
        horizontal=True,
        key=f"{key}_color",
    )
    variable = st.selectbox(
        "Variable de coloration de la projection",
        variables,
        index=variables.index(style.color_variable) if style.color_variable in variables else 0,
        help="Utilisée avec la coloration par valeur de variable.",
        key=f"{key}_variable",
    )
    all_groups = st.checkbox(
        "Tous les groupes de l'analyse",
        value=style.groups is None,
        help="Inclut les observations sans groupe et les groupes créés ultérieurement.",
        key=f"{key}_all_groups",
    )
    group_options = ["", *groups]
    chosen = st.multiselect(
        "Groupes à afficher",
        group_options,
        default=[name for name in style.groups or [] if name in group_options],
        format_func=lambda name: name or "Sans groupe",
        help="Pour limiter les observations, décochez « Tous les groupes de l'analyse ».",
        key=f"{key}_groups",
    )
    return ScoreStyle(
        color_mode="group" if mode == "group" else "value",
        color_variable=variable,
        groups=None if all_groups else chosen,
    )


def _save(workspace: Path, sheet_id: str, layout: SheetLayout) -> None:
    save_layout(workspace, sheet_id, layout)
    st.rerun()


def _catalog(
    workspace: Path,
    sheet_id: str,
    source_key: str,
    layout: SheetLayout,
    catalog: dict[str, str],
    variables: list[str],
    groups: list[str],
    key: str,
) -> None:
    with st.form(f"{key}_catalog"):
        st.markdown("**Éléments à afficher**")
        sections = dict(PANEL_SECTIONS)
        classified = {kind for kinds in sections.values() for kind in kinds}
        others = tuple(kind for kind in catalog if kind not in classified)
        if others:
            sections["Autres éléments"] = others
        columns_by_kind: dict[str, cycle[DeltaGenerator]] = {}
        for section, kinds in sections.items():
            available = [kind for kind in kinds if kind in catalog]
            if available:
                st.markdown(f"**{section}**")
                columns = cycle(st.columns(3))
                columns_by_kind.update(dict.fromkeys(available, columns))
        choices: list[tuple[str, SheetBlock | None, bool]] = []
        for kind, label in catalog.items():
            instances: list[SheetBlock | None] = [b for b in layout.blocks if b.kind == kind]
            if not instances:
                instances.append(None)
            for block in instances:
                title = block.title if block else label
                identifier = block.id if block else kind
                description = PANEL_HELP.get(kind, label)
                checked = next(columns_by_kind[kind]).checkbox(
                    title,
                    value=block.enabled if block else False,
                    key=f"{key}_show_{identifier}",
                    help=f"{label}. {description}" if title != label else description,
                )
                choices.append((kind, block, checked))
        score_styles: dict[str, ScoreStyle] = {}
        for kind, block, _ in choices:
            if kind != SCORE_KIND or (block is not None and block.enabled):
                continue
            identifier = block.id if block is not None else kind
            previous = block.score_style(source_key) if block is not None else ScoreStyle()
            label = "Réglages à l'ajout d'une projection des observations"
            if block is not None:
                label += f" · {block.title}"
            with st.expander(label):
                score_styles[identifier] = _score_options(
                    f"{key}_add_{identifier}", previous, variables, groups
                )
        applied = st.form_submit_button("Appliquer à la feuille", type="primary")
    if applied:
        for kind, block, checked in choices:
            if block is None:
                if not checked:
                    continue
                block = SheetBlock(kind=kind, title=catalog[kind])
                layout.blocks.append(block)
                identifier = kind
            else:
                identifier = block.id
            block.enabled = checked
            if checked and identifier in score_styles:
                block.score_styles[source_key] = score_styles[identifier]
        _save(workspace, sheet_id, layout)


def _order_and_settings(
    sheet_display: AnalysisDisplayStore | None,
    workspace: Path,
    sheet_id: str,
    source_key: str,
    layout: SheetLayout,
    variables: list[str],
    groups: list[str],
    scope: str,
    key: str,
) -> None:
    visible_indices = [i for i, item in enumerate(layout.blocks) if item.visible_in_sheet]
    if not visible_indices:
        return
    st.markdown("**Ordre et disposition**")
    labels = {
        layout.blocks[i].id: f"{position}. {layout.blocks[i].title}"
        for position, i in enumerate(visible_indices, 1)
    }
    selector = f"{scope}_element"
    pending = st.session_state.pop(f"{scope}_select_next", None)
    if pending in labels:
        st.session_state[selector] = pending
    elif st.session_state.get(selector) not in labels:
        st.session_state[selector] = next(iter(labels))
    selected = st.selectbox(
        "Élément à modifier", list(labels), format_func=labels.__getitem__, key=selector
    )
    position = list(labels).index(selected)
    index = visible_indices[position]
    block = layout.blocks[index]
    item_key = f"{key}_{block.id}"
    up, down = st.columns(2)
    move_up = up.button("Monter", key=f"{item_key}_up", disabled=position == 0)
    move_down = down.button(
        "Descendre", key=f"{item_key}_down", disabled=position == len(visible_indices) - 1
    )
    if move_up or move_down:
        other = visible_indices[position + (1 if move_down else -1)]
        layout.blocks[index], layout.blocks[other] = layout.blocks[other], block
        st.session_state[f"{scope}_select_next"] = selected
        _save(workspace, sheet_id, layout)

    with st.form(f"{item_key}_settings"):
        title = st.text_input(
            "Titre dans la feuille", value=block.title, max_chars=150, key=f"{item_key}_title"
        )
        visible = st.checkbox(
            "Afficher cet élément", value=block.enabled, key=f"{item_key}_visible"
        )
        beside = st.checkbox(
            "Placer à côté de l'élément précédent",
            value=block.beside_previous,
            key=f"{item_key}_beside",
            help="Deux éléments visibles peuvent partager une ligne, dans l'ordre de la feuille.",
        )
        style = None
        if block.kind == SCORE_KIND:
            style = _score_options(item_key, block.score_style(source_key), variables, groups)
        apply, duplicate = st.columns(2)
        changed = apply.form_submit_button("Enregistrer les réglages")
        copied = duplicate.form_submit_button(
            "Dupliquer",
            help=(
                "Copie les variables, la coloration et les zooms enregistrés. "
                "Les réglages des deux vues sont ensuite indépendants."
            ),
        )
    if changed or copied:
        if not title.strip():
            st.error("Saisissez un titre pour cet élément.")
            return
        updated = layout.duplicate(index) if copied else block
        if not copied or title.strip() != block.title:
            updated.title = title.strip()
        updated.enabled = visible if not copied else True
        updated.beside_previous = beside
        if style is not None:
            updated.score_styles[source_key] = style
        if copied and sheet_display is not None:
            sheet_display.copy_panel_settings(block.id, updated.id)
        st.session_state[f"{scope}_select_next"] = updated.id
        _save(workspace, sheet_id, layout)


def render_sheet_composer(
    workspace: Path,
    sheet: AnalysisSheet,
    source_key: str,
    *,
    catalog: dict[str, str],
    variables: list[str],
    groups: list[str],
    default_kinds: list[str],
    sheet_display: AnalysisDisplayStore | None = None,
) -> SheetLayout | None:
    """Return None only for a legacy sheet whose initial composition has not been applied."""
    scope = hashlib.sha256(f"{workspace.resolve()}/{sheet.id}/{source_key}".encode()).hexdigest()[
        :16
    ]
    try:
        saved = load_layout(workspace, sheet.id)
    except PlantEnergyModelerError as exc:
        st.error(str(exc))
        return SheetLayout()
    layout = (
        saved.model_copy(deep=True)
        if saved is not None
        else SheetLayout.from_defaults(sheet.id, default_kinds, catalog)
    )
    if any(block.belongs_to_workspace for block in layout.blocks):
        st.caption(
            "Les anciens éléments de prédiction et de surveillance sont accessibles "
            "depuis les espaces Modélisation prédictive et Surveillance dans la barre latérale."
        )
    if saved is None and sheet_display is not None:
        settings = sheet_display.settings
        variable = settings.pca_color
        by_value = settings.pca_color_mode == "Par valeur de variable" or (
            settings.pca_color_mode is None and variable in variables
        )
        for block in layout.blocks:
            if block.kind == SCORE_KIND:
                block.score_styles[source_key] = ScoreStyle(
                    color_mode="value" if by_value else "group",
                    color_variable=variable
                    if variable in variables
                    else next(iter(variables), None),
                )
    key = f"compose_{scope}_{layout.revision}"
    with st.expander(
        "Composer la feuille", expanded=not any(block.visible_in_sheet for block in layout.blocks)
    ):
        try:
            _catalog(workspace, sheet.id, source_key, layout, catalog, variables, groups, key)
            _order_and_settings(
                sheet_display,
                workspace,
                sheet.id,
                source_key,
                layout,
                variables,
                groups,
                scope,
                key,
            )
        except (PlantEnergyModelerError, ValueError, OSError) as exc:
            st.error(str(exc))
            return saved if saved is not None or sheet.kind != "custom" else SheetLayout()
    return layout if saved is not None or sheet.kind == "custom" else None
