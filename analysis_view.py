# ruff: noqa: RUF001
"""Select named process analyses and their variables within the shared project source."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from analysis_display import time_columns
from name_suggestions import available_name
from plant_energy_modeler.analysis_catalog import (
    ProjectAnalysis,
    configure_analysis,
    create_analysis,
    get_active_analysis,
    legacy_analysis,
    list_analyses,
    set_active_analysis,
)
from plant_energy_modeler.config import SourceFormat
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.ingestion import read_source_frame
from plant_energy_modeler.variable_catalog import variable_catalog
from plantmv_ui import st, translate
from variable_selector import select_from_catalog

_PAGE_SIZE = 6
_ERRORS = (PlantEnergyModelerError, ValueError, OSError)
_CARD_STYLE = """
<style>
.st-key-project_analysis_cards [data-testid="stButton"] button {
    justify-content: flex-start;
    min-height: 6.6rem;
    padding: .65rem .9rem;
    text-align: left;
    border-radius: .4rem;
}
.st-key-project_analysis_cards [data-testid="stButton"] button > div,
.st-key-project_analysis_cards [data-testid="stButton"] button > div > span,
.st-key-project_analysis_cards [data-testid="stMarkdownContainer"] {
    width: 100%;
    justify-content: flex-start;
}
.st-key-project_analysis_cards [data-testid="stButton"] button p {
    text-align: left;
    line-height: 1.45;
}
.st-key-project_analysis_cards button[data-testid="stBaseButton-primary"] {
    background: #e1f0fa;
    border: 2px solid #3283ad;
    color: #163d55;
}
.st-key-project_analysis_cards button[data-testid="stBaseButton-primary"]:hover {
    background: #d6ebf8;
    border-color: #215f84;
    color: #163d55;
}
.st-key-project_analysis_cards [data-testid="stButton"] button:focus-visible {
    outline: 3px solid #276b96;
    outline-offset: 3px;
}
</style>
"""


def active_analysis_id(root: Path) -> str:
    active = get_active_analysis(root)
    return active.id if active is not None else "historique"


def activate_analysis(root: Path, analysis_id: str) -> None:
    if active_analysis_id(root) != analysis_id:
        set_active_analysis(root, analysis_id)


def _metadata(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    clocks = time_columns(frame, None)
    return [str(column) for column in frame.columns if column not in clocks], clocks


@st.cache_data(max_entries=32, show_spinner=False)
def _sheet_metadata(
    path: Path, sheet: str, revision: tuple[int, int]
) -> tuple[list[str], list[str]]:
    return _metadata(read_source_frame(path, SourceFormat.XLSX, sheet=sheet))


def _card_caption(analysis: ProjectAnalysis, measures: list[str], clocks: list[str]) -> str:
    chosen = set(analysis.columns) if analysis.columns is not None else set([*measures, *clocks])
    count = sum(name in chosen for name in measures)
    kind = "Basée sur le temps" if clocks else "Basée sur les observations"
    noun = "variable" if count < 2 else "variables"
    return f"{translate(kind)} · {count} {noun}"


def _choose_variables(
    measures: list[str],
    clocks: list[str],
    current: list[str] | None,
    key: str,
    *,
    frame: pd.DataFrame,
    source_key: str,
) -> list[str] | None:
    mode = st.radio(
        "Variables disponibles",
        ["Toutes les variables", "Choisir les variables"],
        index=int(current is not None),
        horizontal=True,
        key=f"{key}_mode",
    )
    if mode == "Toutes les variables":
        return None
    cached = st.session_state.get("_analysis_variable_catalog")
    if cached is None or cached[0] != source_key:
        catalog = variable_catalog(frame.loc[:, measures])
        st.session_state["_analysis_variable_catalog"] = (source_key, catalog)
    else:
        catalog = cached[1]
    chosen = select_from_catalog(
        catalog,
        key=f"{key}_selector",
        widget_key=f"{key}_columns",
        label="Variables à inclure",
        defaults=[var for var in (current or []) if var in measures],
    )
    if clocks:
        st.caption("Horodatage conservé pour les graphiques temporels · " + ", ".join(clocks))
    return [*clocks, *chosen] if chosen else []


def _catalog(
    root: Path,
    records: list[ProjectAnalysis],
    active: ProjectAnalysis,
    source: Path,
    sheet: str | None,
    measures: list[str],
    clocks: list[str],
    key: str,
    on_switch_source: Callable[[Path, str | None], None],
) -> None:
    records = sorted(records, key=lambda record: record.id != active.id)
    if len(records) > _PAGE_SIZE:
        search = st.text_input("Rechercher une analyse", key=f"{key}_search").strip().casefold()
        records = [a for a in records if search in a.name.casefold()]
    if not records:
        st.caption("Aucune analyse ne correspond à cette recherche.")
        return
    pages = (len(records) + _PAGE_SIZE - 1) // _PAGE_SIZE
    page = (
        st.selectbox("Page des analyses", list(range(1, pages + 1)), key=f"{key}_page")
        if pages > 1
        else 1
    )
    choices = records[(page - 1) * _PAGE_SIZE : page * _PAGE_SIZE]
    if not any(record.id == active.id for record in choices):
        st.caption(f"Analyse ouverte · {active.name}")
    for start in range(0, len(choices), 3):
        columns = st.columns(3)
        for column, entry in zip(columns, choices[start : start + 3], strict=False):
            is_active = entry.id == active.id
            entry_measures, entry_clocks = measures, clocks
            caption = None
            if (
                entry.sheet is not None
                and entry.sheet != sheet
                and source.suffix.lower() == ".xlsx"
            ):
                try:
                    stat = source.stat()
                    entry_measures, entry_clocks = _sheet_metadata(
                        source, entry.sheet, (stat.st_size, stat.st_mtime_ns)
                    )
                except _ERRORS:
                    caption = f"Feuille inaccessible · {entry.sheet}"
            summary = caption or _card_caption(entry, entry_measures, entry_clocks)
            name = re.sub(r"([\\`*_{}\[\]()<>#!|])", r"\\\1", translate(entry.name))
            lines = summary.replace(" · ", "  \n", 1)
            label = f"**{name}**" + (" · Active" if is_active else "") + f"  \n{lines}"
            if (
                column.button(
                    label,
                    key=f"{key}_open_{entry.id}",
                    width="stretch",
                    type="primary" if is_active else "secondary",
                    help=f"{translate(entry.name)} · {summary}",
                )
                and not is_active
            ):
                activate_analysis(root, entry.id)
                st.session_state[f"{key}_reset_page"] = True
                if entry.sheet is not None and entry.sheet != sheet:
                    on_switch_source(source, entry.sheet)
                st.rerun()


def render_analysis_picker(
    root: Path,
    source: Path,
    sheet: str | None,
    raw_frame: pd.DataFrame,
    source_key: str,
    *,
    on_switch_source: Callable[[Path, str | None], None],
) -> ProjectAnalysis:
    active = get_active_analysis(root) or legacy_analysis(root)
    records = list_analyses(root)
    if not any(r.id == "historique" for r in records):
        records.insert(0, legacy_analysis(root))
    metadata_key = f"_analysis_metadata_{source_key}"
    if metadata_key not in st.session_state:
        st.session_state[metadata_key] = _metadata(raw_frame)
    measures, clocks = st.session_state[metadata_key]
    key = "analysis_catalog_" + hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:16]
    if st.session_state.pop(f"{key}_reset_page", False):
        st.session_state.pop(f"{key}_page", None)
    if st.session_state.pop(f"{key}_created", False):
        for suffix in ("_name", "_search", f"_new_{source_key}_mode", f"_new_{source_key}_columns"):
            st.session_state.pop(key + suffix, None)
    st.html(_CARD_STYLE)
    with st.container(key="project_analysis_cards"):
        _catalog(root, records, active, source, sheet, measures, clocks, key, on_switch_source)
    with st.expander("Nouvelle analyse"):
        st.caption("La nouvelle analyse utilise la source du projet et démarre sans groupe.")
        suggested = available_name(
            translate("Analyse"), (entry.name for entry in records), numbered=True
        )
        name = st.text_input("Nom de l’analyse", value=suggested, max_chars=96, key=f"{key}_name")
        subset = _choose_variables(
            measures,
            clocks,
            None,
            f"{key}_new_{source_key}",
            frame=raw_frame,
            source_key=source_key,
        )
        if st.button("Créer l’analyse", key=f"{key}_create"):
            try:
                if subset == []:
                    raise ValueError("Choisissez au moins une variable à inclure.")
                created = create_analysis(
                    root,
                    name.strip() or suggested,
                    source=source,
                    sheet=sheet,
                    columns=subset,
                    available_columns=raw_frame.columns,
                )
                activate_analysis(root, created.id)
                st.session_state[f"{key}_created"] = True
                st.session_state[f"{key}_reset_page"] = True
            except _ERRORS as exc:
                st.error(str(exc))
            else:
                st.rerun()
    with st.expander("Variables de l’analyse"):
        st.caption(f"Analyse · {active.name}")
        subset = _choose_variables(
            measures,
            clocks,
            active.columns,
            f"{key}_{active.id}_{active.revision}_{source_key}",
            frame=raw_frame,
            source_key=source_key,
        )
        if st.button("Enregistrer les variables", key=f"{key}_configure_{active.id}"):
            try:
                if subset == []:
                    raise ValueError("Choisissez au moins une variable à inclure.")
                configure_analysis(
                    root,
                    active.id,
                    source=source,
                    sheet=sheet,
                    columns=subset,
                    available_columns=raw_frame.columns,
                    expected_revision=active.revision,
                )
            except _ERRORS as exc:
                st.error(str(exc))
            else:
                st.rerun()
    return active
