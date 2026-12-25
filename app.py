# ruff: noqa: RUF001
"""French-first Streamlit presentation for the PlantMV P0 workbench."""

from __future__ import annotations

import hashlib
import os
from datetime import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from name_suggestions import available_name, refresh_name
from observation_view import (
    GROUP_NAME_DRAFT_PREFIX,
    ObservationView,
    add_observation_points,
    draw_selectable,
    observation_controls,
    render_observation_groups,
)
from plant_energy_modeler import __version__
from plant_energy_modeler.analysis_catalog import (
    get_project_source,
    legacy_analysis,
    set_active_analysis,
    set_project_source,
)
from plant_energy_modeler.config import (
    CsvOptions,
    Frequency,
    ProcessAggregation,
    QualityPolicy,
    TargetConfig,
    TimeConfig,
)
from plant_energy_modeler.dataset_library import (
    data_directory,
    import_dataset,
    library_catalog,
    library_reference,
)
from plant_energy_modeler.dataset_validation import SQLITE_FORMATS, check_dataset, require_dataset
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.exploration_transforms import FillMissing, TimeShift
from plant_energy_modeler.frozen_energy_archive import saved_energy_archive
from plant_energy_modeler.ingestion import read_source_frame, read_xlsx_variables
from plant_energy_modeler.model_config import ChronologicalSplit
from plant_energy_modeler.modeling import split_reference_issues
from plant_energy_modeler.multivariate import COMPONENTS, PcaProjection, project_pca
from plant_energy_modeler.preprocessing import TrimRule, preparation_signature
from plant_energy_modeler.project_catalog import (
    create_project,
    list_projects,
    open_project_directory,
)
from plant_energy_modeler.recipes import (
    FeatureDefinition,
    FilterDefinition,
    OutlierFlagDefinition,
    ReferencePopulation,
)
from plant_energy_modeler.reporting import (
    KNOWN_LIMITATIONS_FR,
    WorkbenchWarning,
    build_report_tables,
    correlation_long_frame,
    render_html_report,
    render_xlsx_report,
)
from plant_energy_modeler.workbench import (
    ProjectState,
    build_preparation_recipe,
    compare_saved_candidates,
    discover_project,
    inspect_source,
    list_source_snapshots,
    load_feature_artifacts,
    load_observation_groups,
    load_prepared_table,
    load_saved_candidate,
    observation_source_key,
    run_features_and_filters,
    run_preparation,
    save_candidate,
    source_format_from_path,
)
from plantmv_ui import english, language, language_selector, st
from preprocessing_view import render_preprocessing, render_summary
from sheet_help_content import PANEL_HELP
from timeseries_view import render_time_series
from training_view import render_training
from tutorial_window import TUTORIAL_ROUTE, render_tutorial_link

st.set_page_config(
    page_title=(
        "Tutoriel PlantMV"
        if st.query_params.get("vue") == TUTORIAL_ROUTE
        else "PlantMV — Analyse des données de procédé"
    ),
    page_icon="⚡",
    layout="wide",
)

st.markdown(
    """
<style>
[data-testid="stMetric"] {border:1px solid #d9e5e2; border-radius:10px; padding:12px;}
</style>
""",
    unsafe_allow_html=True,
)


PROCESS_WORKSPACE = "Analyse multivariée"
PREDICTION_WORKSPACE = "Modélisation prédictive"
MONITOR_WORKSPACE = "Surveillance"
ENERGY_WORKSPACE = "Analyse énergétique"
ENERGY_DATA = "Données et préparation"
ENERGY_MODELS = "Modèles OLS et PLS"
ENERGY_RESULTS = "Résultats et export"
ENERGY_FROZEN = "Modèle énergétique figé"
ENERGY_STEPS = (ENERGY_DATA, ENERGY_MODELS, ENERGY_RESULTS, ENERGY_FROZEN)

_PENDING_PROJECT_ROOT = "_pending_project_root"
_PENDING_WORKSPACE = "_pending_workspace"
_PROJECT_ACTIVATION_ERROR = "_project_activation_error"


def _projects_directory() -> Path:
    configured = os.environ.get("PLANTMV_PROJECTS_DIR")
    return (
        Path(configured).expanduser().absolute()
        if configured
        else Path(__file__).resolve().parent / "projects"
    )


def _project_root() -> Path:
    return Path(st.session_state["active_project_root"])


def _opening_workspace(root: Path, state: ProjectState) -> str:
    if state.preparation_recipe is not None:
        return ENERGY_DATA
    if saved_energy_archive(root) is not None:
        return ENERGY_FROZEN
    return PROCESS_WORKSPACE


def _reset_recipe_state(state: ProjectState) -> None:
    st.session_state["feature_definitions"] = (
        []
        if state.feature_recipe is None
        else [item.model_dump(mode="json") for item in state.feature_recipe.ordered_features()]
    )
    st.session_state["flag_definitions"] = (
        []
        if state.filter_recipe is None
        else [item.model_dump(mode="json") for item in state.filter_recipe.ordered_flags()]
    )
    st.session_state["filter_definitions"] = (
        []
        if state.filter_recipe is None
        else [item.model_dump(mode="json") for item in state.filter_recipe.ordered_filters()]
    )


def _queue_project_activation(
    root: Path,
    *,
    source_path: Path | None = None,
    workspace: str | None = None,
) -> None:
    """Defer project/widget state changes until the next run starts."""

    if source_path is not None:
        set_project_source(root, source_path)
    st.session_state[_PENDING_PROJECT_ROOT] = str(root.resolve())
    if workspace is not None:
        st.session_state[_PENDING_WORKSPACE] = workspace


def _activate_pending_project(*, preserve: tuple[str, ...] = ()) -> None:
    """Hydrate the chosen project before rendering any of its widgets."""

    pending = st.session_state.pop(_PENDING_PROJECT_ROOT, None)
    if pending is None:
        return
    root = Path(pending)
    workspace = st.session_state.pop(_PENDING_WORKSPACE, None)
    try:
        state = discover_project(root)
    except (PlantEnergyModelerError, OSError, ValueError, KeyError) as exc:
        st.session_state[_PROJECT_ACTIVATION_ERROR] = (
            f"Impossible d’ouvrir le projet {root} ({exc}). "
            "Réparez project.json ou choisissez un autre dossier dans Ouvrir."
        )
        return

    switching = st.session_state.get("active_project_root") != str(root)
    keep = {
        "_project_session_initialized",
        "_plantmv_language",
        "_plantmv_language_selector",
        *preserve,
    }
    if not switching:
        keep.update({"workspace_radio", "energy_step"})
        keep.update(key for key in st.session_state if key.startswith(GROUP_NAME_DRAFT_PREFIX))
    for key in list(st.session_state):
        if key not in keep:
            del st.session_state[key]
    st.session_state["active_project_root"] = str(root)
    _reset_recipe_state(state)
    if switching and workspace is None:
        workspace = _opening_workspace(root, state)
    if workspace in ENERGY_STEPS:
        st.session_state["workspace_radio"] = ENERGY_WORKSPACE
        st.session_state["energy_step"] = workspace
    elif workspace is not None:
        st.session_state["workspace_radio"] = workspace


def _initialize_project_session() -> None:
    if "_project_session_initialized" not in st.session_state:
        st.session_state["_project_session_initialized"] = True
        configured = os.environ.get("PLANTMV_PROJECT_PATH")
        if configured:
            root = Path(configured).expanduser()
            _queue_project_activation(
                root, workspace=None if saved_energy_archive(root) else ENERGY_DATA
            )
    _activate_pending_project()


def _safe_action(action: object) -> bool:
    try:
        assert callable(action)
        action()
    except (PlantEnergyModelerError, OSError, ValueError, KeyError, AssertionError) as exc:
        st.error(
            f"Impossible de terminer l'action. Corrigez le point indiqué puis réessayez : {exc}"
        )
        return False
    return True


def _index(options: list[str], selected: str | None, default: int = 0) -> int:
    try:
        return options.index(selected) if selected is not None else default
    except ValueError:
        return default


def _column_widget_key(prefix: str, column: str) -> str:
    digest = hashlib.sha256(column.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _definitions_frame(items: list[dict[str, object]]) -> pd.DataFrame:
    if not items:
        return pd.DataFrame()
    return pd.DataFrame(items).map(
        lambda value: str(value) if isinstance(value, (dict, list)) else value
    )


def _close_project_dialog() -> None:
    st.session_state.pop("project_dialog", None)


@st.dialog("Nouveau projet", on_dismiss=_close_project_dialog)
def _new_project_dialog() -> None:
    directory = _projects_directory()
    try:
        existing = (
            [path.name for path in directory.expanduser().iterdir()] if directory.exists() else []
        )
    except OSError as exc:
        st.error(f"Impossible de lire le répertoire des projets ({exc}).")
        return
    suggested = available_name("Projet", existing, numbered=True)
    with st.form("new_project_form"):
        name = st.text_input("Nom du projet", value=suggested, key="new_project_name")
        st.caption(f"Le dossier du projet sera créé dans `{directory}`.")
        create, cancel = st.columns(2)
        submitted = create.form_submit_button(
            "Créer", type="primary", key="confirm_create_project", width="stretch"
        )
        cancelled = cancel.form_submit_button("Annuler", width="stretch")
    if cancelled:
        _close_project_dialog()
        st.rerun()
    if submitted:
        try:
            root = create_project(directory, name if name.strip() else suggested)
        except (PlantEnergyModelerError, OSError, ValueError) as exc:
            st.error(str(exc))
            return
        _queue_project_activation(root, workspace=PROCESS_WORKSPACE)
        st.rerun()


@st.dialog("Ouvrir un projet", on_dismiss=_close_project_dialog)
def _open_project_dialog() -> None:
    directory = _projects_directory()
    try:
        names = [path.name for path in list_projects(directory)]
    except (PlantEnergyModelerError, OSError, ValueError) as exc:
        st.error(str(exc))
        return
    if not names:
        st.info("Aucun projet dans ce dossier. Cliquez sur Nouveau pour en créer un.")
    with st.form("open_project_form"):
        name = st.selectbox(
            "Projet à ouvrir",
            names,
            index=None,
            key="project_to_open",
            placeholder="Choisissez un projet",
            disabled=not names,
        )
        left, right = st.columns(2)
        submitted = left.form_submit_button(
            "Ouvrir le projet",
            type="primary",
            key="confirm_open_project",
            disabled=not names,
            width="stretch",
        )
        cancelled = right.form_submit_button("Annuler", width="stretch")
    if cancelled:
        _close_project_dialog()
        st.rerun()
    if submitted:
        if name is None:
            st.error("Choisissez le projet à ouvrir.")
            return
        try:
            root = open_project_directory(directory, name)
            state = discover_project(root)
        except (PlantEnergyModelerError, OSError, ValueError, KeyError) as exc:
            st.error(f"Impossible d’ouvrir ce projet ({exc}).")
            return
        _queue_project_activation(root, workspace=_opening_workspace(root, state))
        st.rerun()


def _sidebar() -> str | None:
    with st.sidebar:
        st.header("PlantMV")
        active = st.session_state.get("active_project_root")
        st.caption("Projet actif")
        if active:
            st.text(Path(active).name)
        else:
            st.text("Aucun projet ouvert")
        left, right = st.columns(2)
        new = left.button("Nouveau", key="create_project_button", width="stretch")
        opening = right.button("Ouvrir", key="open_project_button", width="stretch")
        destination = None
        if active:
            st.divider()
            workspace = st.radio(
                "Espace de travail",
                (PROCESS_WORKSPACE, PREDICTION_WORKSPACE, MONITOR_WORKSPACE, ENERGY_WORKSPACE),
                key="workspace_radio",
            )
            destination = workspace
            if workspace == ENERGY_WORKSPACE:
                destination = st.radio("Étape", ENERGY_STEPS, key="energy_step")
            with st.expander("Détails du projet", on_change="rerun") as details:
                if details.open:
                    st.caption("Dossier du projet")
                    st.text(active)
                    state = discover_project(Path(active))
                    st.caption("Les jeux de données communs se trouvent dans PlantMV/data.")
                    candidate_count = len({item.candidate_id for item in state.history})
                    st.write(f"Candidats énergétiques · {candidate_count}")
                    st.caption(f"PlantMV {__version__}")
            if workspace == ENERGY_WORKSPACE:
                with st.expander("Aide rapide"):
                    st.markdown(
                        "**MW et MWh.** Le MW mesure la puissance. Le MWh mesure l’énergie "
                        "intégrée sur une durée.\n\n"
                        "**Décalage.** Un retard positif utilise une valeur antérieure "
                        "à la période cible.\n\n"
                        "**VIF.** Cet indicateur mesure la multicolinéarité en OLS. Les seuils "
                        "5 et 10 sont des repères de l’application.\n\n"
                        "**VIP.** Cet indicateur mesure l’importance d’une variable en PLS.\n\n"
                        "**Validation.** Les périodes de validation suivent l’apprentissage. "
                        "Pour exclure un drapeau, fixez ses deux bornes dans l’entraînement. "
                        "Indiquez si la validation a servi au choix du modèle. Dans les "
                        "résultats, comparez les corrélations de chaque période séparément."
                    )
        with st.expander("Bibliothèque de données"):
            _render_source_import()
        render_tutorial_link()
    if new:
        st.session_state["project_dialog"] = "new"
    elif opening:
        st.session_state["project_dialog"] = "open"
    if st.session_state.get("project_dialog") == "new":
        _new_project_dialog()
    elif st.session_state.get("project_dialog") == "open":
        _open_project_dialog()
    return destination


def _render_quality(root: Path) -> None:
    state = discover_project(root)
    if state.quality is None:
        return
    quality = state.quality
    metrics = st.columns(5)
    metrics[0].metric("Lignes source", int(quality.get("source_rows", 0)))
    metrics[1].metric("Périodes produites", int(quality.get("output_periods", 0)))
    metrics[2].metric("Doublons", int(quality.get("duplicate_timestamp_count", 0)))
    metrics[3].metric("Lacunes", int(quality.get("gap_count", 0)))
    metrics[4].metric("Périodes incomplètes", int(quality.get("incomplete_periods_before_drop", 0)))
    warnings = quality.get("warnings", [])
    if isinstance(warnings, list):
        for warning in warnings:
            st.warning(str(warning))
    with st.expander("Résumé qualité complet", expanded=False):
        st.json(quality)


def _render_preparation_form(root: Path, source_path: Path) -> str | None:
    existing = discover_project(root).preparation_recipe
    if existing is not None and existing.data.path != source_path:
        existing = None
    source_format = source_path.suffix.lower()
    st.markdown("### 1.2 Mapper et préparer")
    if source_format == ".csv":
        saved_csv = existing.data.csv_options if existing is not None else None
        saved_csv = saved_csv or require_dataset(source_path).csv_options()
        csv_columns = st.columns(4)
        delimiter = csv_columns[0].text_input(
            "Séparateur CSV",
            value=saved_csv.delimiter if saved_csv is not None else ",",
            key="csv_delimiter",
        )
        decimal_options = [".", ","]
        decimal = csv_columns[1].selectbox(
            "Décimales",
            decimal_options,
            index=_index(decimal_options, saved_csv.decimal if saved_csv is not None else None),
            key="csv_decimal",
        )
        encoding = csv_columns[2].text_input(
            "Encodage",
            value=saved_csv.encoding if saved_csv is not None else "utf-8",
            key="csv_encoding",
        )
        header_row = csv_columns[3].number_input(
            "Ligne d’en-tête",
            min_value=0,
            value=saved_csv.header_row if saved_csv is not None else 0,
            step=1,
            key="csv_header_row",
        )
        csv_options = CsvOptions(
            delimiter=delimiter,
            decimal=decimal,
            encoding=encoding,
            header_row=int(header_row),
        )
    else:
        csv_options = None
    sheet = None
    if source_format == ".xlsx":
        sheet_options = list(require_dataset(source_path).sheets)
        sheet = st.selectbox(
            "Feuille XLSX",
            sheet_options,
            index=_index(sheet_options, existing.data.sheet if existing is not None else "Data"),
            key="source_sheet",
        )
        if existing is not None and existing.data.sheet != sheet:
            existing = None
    preview = inspect_source(source_path, sheet=sheet, csv_options=csv_options)
    st.caption(
        f"{preview.total_row_count:,} lignes · {len(preview.columns)} colonnes · aperçu de "
        f"{len(preview.sample)} lignes"
    )
    st.dataframe(preview.sample, width="stretch", height=240)
    columns = list(preview.columns)
    if len(columns) < 2 or (sheet == "Variables" and {"Nom", "Name", "Units"}.issubset(columns)):
        return sheet
    if preview.variables:
        with st.expander("Noms et unités des variables du classeur"):
            st.dataframe(
                pd.DataFrame(
                    [
                        (item.column, item.alias, item.description, item.unit)
                        for item in preview.variables
                    ],
                    columns=pd.Index(["Colonne", "Nom anglais", "Description", "Unité"]),
                ),
                hide_index=True,
                width="stretch",
            )
    units = {item.column: item.unit for item in preview.variables if item.unit}
    default_timestamp = existing.data.timestamp_column if existing else "Time"
    default_target = existing.data.target_column if existing else None
    mapping = st.columns(2)
    timestamp_column = mapping[0].selectbox(
        "Colonne temps",
        columns,
        index=_index(columns, default_timestamp),
        key="timestamp_column",
    )
    target_options = [
        column
        for column in columns
        if column != timestamp_column
        and (column not in units or units[column].casefold() in {"kw", "mw", "kwh", "mwh"})
    ]
    if not target_options:
        st.info("Pour explorer ces mesures de procédé, ouvrez **Analyse multivariée**.")
        return sheet
    target_column = mapping[1].selectbox(
        "Colonne cible",
        target_options,
        index=_index(target_options, default_target),
        key="target_column",
    )
    process_defaults = existing.data.process_columns if existing else []
    process_options = [item for item in columns if item not in {timestamp_column, target_column}]
    process_columns = st.multiselect(
        "Colonnes de procédé",
        process_options,
        default=[item for item in process_defaults if item in process_options],
        key="process_columns",
    )
    process_aggregations: list[ProcessAggregation] = []
    if process_columns:
        st.caption("Agrégation et unité de chaque variable de procédé")
    saved_aggregations = (
        {item.column: item for item in existing.aggregation.process_aggregations}
        if existing is not None
        else {}
    )
    operation_options = ["time_weighted_mean", "mean", "sum", "min", "max", "first", "last"]
    for column in process_columns:
        aggregate_col, unit_col = st.columns([2, 1])
        saved_aggregation = saved_aggregations.get(column)
        operation = aggregate_col.selectbox(
            f"Agrégation · {column}",
            operation_options,
            index=_index(
                operation_options,
                saved_aggregation.operation.value if saved_aggregation is not None else "mean",
            ),
            key=_column_widget_key("process_operation", column),
        )
        unit = unit_col.text_input(
            f"Unité · {column}",
            value=(saved_aggregation.unit_label or "")
            if saved_aggregation is not None
            else units.get(column, ""),
            key=_column_widget_key("process_unit", column),
        )
        process_aggregations.append(
            ProcessAggregation(column=column, operation=operation, unit_label=unit or None)
        )
    semantics = st.columns(3)
    quantity_labels = {
        "Puissance moyenne d’intervalle": "interval_average_power",
        "Échantillon de puissance instantanée": "instantaneous_power",
        "Énergie déjà intégrée par intervalle": "interval_energy",
    }
    saved_quantity = existing.target.quantity_kind.value if existing is not None else None
    saved_quantity_label = next(
        (label for label, value in quantity_labels.items() if value == saved_quantity),
        None,
    )
    quantity_label = semantics[0].selectbox(
        "Sémantique de la cible",
        list(quantity_labels),
        index=_index(list(quantity_labels), saved_quantity_label),
        key="quantity_kind",
        help=(
            "Ce choix détermine comment les valeurs sont intégrées; il ne doit jamais être deviné."
        ),
    )
    quantity_kind = quantity_labels[quantity_label]
    if quantity_kind == "instantaneous_power":
        timestamp_role = "sample_time"
        semantics[1].text_input("Rôle du temps", value="sample_time", disabled=True)
        unit_options = ["MW", "kW"]
    else:
        role_options = ["interval_start", "interval_end"]
        timestamp_role = semantics[1].selectbox(
            "Rôle du temps",
            role_options,
            index=_index(
                role_options,
                existing.target.timestamp_role.value if existing is not None else None,
            ),
            key="timestamp_role",
        )
        unit_options = ["MWh", "kWh"] if quantity_kind == "interval_energy" else ["MW", "kW"]
    source_unit = semantics[2].selectbox(
        "Unité source",
        unit_options,
        index=_index(
            unit_options,
            existing.target.source_unit.value if existing is not None else None,
        ),
        key="source_unit",
    )
    interval_end_column = None
    if quantity_kind != "instantaneous_power" and timestamp_role == "interval_start":
        interval_end_options = [
            "Aucune",
            *[
                item
                for item in columns
                if item not in {timestamp_column, target_column, *process_columns}
            ],
        ]
        selected_interval_end = st.selectbox(
            "Colonne de fin d'intervalle explicite (facultative)",
            interval_end_options,
            index=_index(
                interval_end_options,
                existing.target.interval_end_column
                if existing is not None and existing.target.interval_end_column is not None
                else "Aucune",
            ),
            key="interval_end_column",
        )
        interval_end_column = None if selected_interval_end == "Aucune" else selected_interval_end
    with st.expander("Temps, couverture et politiques avancées", expanded=False):
        time_cols = st.columns(4)
        source_timezone = time_cols[0].text_input(
            "Fuseau source IANA",
            value=(existing.time.source_timezone or "") if existing is not None else "UTC",
            key="source_timezone",
        )
        plant_timezone = time_cols[1].text_input(
            "Fuseau usine IANA",
            value=existing.time.plant_timezone if existing is not None else "America/Toronto",
            key="plant_timezone",
        )
        day_start = time_cols[2].time_input(
            "Début du jour usine",
            value=existing.time.plant_day_start if existing is not None else time(0, 0),
            key="plant_day_start",
        )
        frequency_options = ["Quotidienne", "Horaire"]
        saved_frequency = (
            "Quotidienne"
            if existing is not None and existing.aggregation.frequency == Frequency.DAILY
            else "Horaire"
            if existing is not None
            else None
        )
        frequency_label = time_cols[3].selectbox(
            "Fréquence",
            frequency_options,
            index=_index(frequency_options, saved_frequency),
            key="prepared_frequency",
        )
        localization_cols = st.columns(2)
        ambiguous_options = ["raise", "infer", "first", "second", "nat"]
        ambiguous_policy = localization_cols[0].selectbox(
            "Heure locale ambiguë",
            ambiguous_options,
            index=_index(
                ambiguous_options,
                existing.time.ambiguous_time_policy.value if existing is not None else None,
            ),
            key="ambiguous_time_policy",
        )
        nonexistent_options = ["raise", "shift_forward", "shift_backward", "nat"]
        nonexistent_policy = localization_cols[1].selectbox(
            "Heure locale inexistante",
            nonexistent_options,
            index=_index(
                nonexistent_options,
                existing.time.nonexistent_time_policy.value if existing is not None else None,
            ),
            key="nonexistent_time_policy",
        )
        quality_cols = st.columns(4)
        completeness = quality_cols[0].slider(
            "Couverture minimale",
            min_value=0.0,
            max_value=1.0,
            value=(
                float(existing.aggregation.completeness_threshold) if existing is not None else 0.95
            ),
            step=0.01,
            key="completeness_threshold",
        )
        saved_nominal = existing.target.nominal_interval_minutes if existing is not None else 60.0
        nominal_enabled = quality_cols[1].checkbox(
            "Durée nominale connue",
            value=saved_nominal is not None,
            key="use_nominal_interval",
        )
        nominal_value = quality_cols[1].number_input(
            "Durée nominale (min)",
            min_value=0.01,
            value=float(saved_nominal if saved_nominal is not None else 60.0),
            disabled=not nominal_enabled,
            key="nominal_interval_minutes",
        )
        saved_gap = existing.quality.maximum_gap_minutes if existing is not None else 120.0
        gap_enabled = quality_cols[2].checkbox(
            "Lacune maximale déclarée",
            value=saved_gap is not None,
            key="use_maximum_gap",
        )
        maximum_gap_value = quality_cols[2].number_input(
            "Lacune maximale (min)",
            min_value=0.01,
            value=float(saved_gap if saved_gap is not None else 120.0),
            disabled=not gap_enabled,
            key="maximum_gap_minutes",
        )
        duplicate_options = ["error", "keep_first", "keep_last", "aggregate"]
        duplicate_policy = quality_cols[3].selectbox(
            "Doublons",
            duplicate_options,
            index=_index(
                duplicate_options,
                existing.quality.duplicate_policy.value if existing is not None else None,
            ),
            key="duplicate_policy",
        )
        duplicate_aggregation = None
        if duplicate_policy == "aggregate":
            duplicate_aggregation_options = ["mean", "sum", "min", "max"]
            duplicate_aggregation = st.selectbox(
                "Agrégation des doublons",
                duplicate_aggregation_options,
                index=_index(
                    duplicate_aggregation_options,
                    existing.quality.duplicate_aggregation.value
                    if existing is not None and existing.quality.duplicate_aggregation is not None
                    else None,
                ),
                key="duplicate_aggregation",
            )
        policy_cols = st.columns(2)
        negative_options = ["flag", "error"]
        negative_policy = policy_cols[0].selectbox(
            "Énergie négative",
            negative_options,
            index=_index(
                negative_options,
                existing.quality.negative_energy_policy.value if existing is not None else None,
            ),
            key="negative_energy_policy",
        )
        if quantity_kind == "instantaneous_power":
            last_interval_policy = "exclude"
            policy_cols[1].text_input("Politique de bord", value="exclude", disabled=True)
        else:
            edge_options = ["exclude"]
            if nominal_enabled:
                edge_options.append("use_nominal_if_configured")
            if interval_end_column is not None:
                edge_options.append("use_explicit_end")
            last_interval_policy = policy_cols[1].selectbox(
                "Politique de bord d'intervalle",
                edge_options,
                index=_index(
                    edge_options,
                    existing.target.last_interval_policy.value
                    if existing is not None
                    else "use_nominal_if_configured",
                ),
                key="last_interval_policy",
            )
        drop_incomplete = st.checkbox(
            "Retirer explicitement les périodes sous le seuil de couverture",
            value=existing.quality.drop_incomplete_periods if existing is not None else False,
            key="drop_incomplete_periods",
        )
    nominal = float(nominal_value) if nominal_enabled else None
    maximum_gap = float(maximum_gap_value) if gap_enabled else None
    project_name = st.text_input(
        "Nom du projet",
        value=existing.project_name if existing else root.name,
        key="project_name",
    )
    description = st.text_area(
        "Description",
        value=(existing.description or "") if existing else "",
        key="project_description",
    )
    if st.button(
        "Préparer et enregistrer le projet",
        key="run_preparation_button",
        type="primary",
    ):

        def execute() -> None:
            declared_unit = units.get(target_column)
            if declared_unit and declared_unit.casefold() != source_unit.casefold():
                raise ValueError(f"Le classeur indique {declared_unit} pour {target_column}.")
            target = TargetConfig(
                quantity_kind=quantity_kind,
                timestamp_role=timestamp_role,
                source_unit=source_unit,
                interval_end_column=interval_end_column,
                nominal_interval_minutes=nominal,
                last_interval_policy=last_interval_policy,
            )
            recipe = build_preparation_recipe(
                project_name=project_name,
                description=description or None,
                source_path=source_path,
                sheet=sheet,
                csv_options=csv_options,
                timestamp_column=timestamp_column,
                target_column=target_column,
                process_aggregations=process_aggregations,
                time=TimeConfig(
                    source_timezone=source_timezone or None,
                    plant_timezone=plant_timezone,
                    plant_day_start=day_start,
                    ambiguous_time_policy=ambiguous_policy,
                    nonexistent_time_policy=nonexistent_policy,
                ),
                target=target,
                frequency=Frequency.DAILY if frequency_label == "Quotidienne" else Frequency.HOURLY,
                completeness_threshold=float(completeness),
                quality=QualityPolicy(
                    duplicate_policy=duplicate_policy,
                    duplicate_aggregation=duplicate_aggregation,
                    negative_energy_policy=negative_policy,
                    maximum_gap_minutes=maximum_gap,
                    drop_incomplete_periods=drop_incomplete,
                ),
            )
            with st.spinner("Normalisation du temps et intégration de l'énergie…"):
                run_preparation(root, recipe)
            _queue_project_activation(root)

        if _safe_action(execute):
            st.success("Préparation terminée; le projet et les Parquet ont été enregistrés.")
            st.rerun()
    return sheet


def _add_feature_builder(available_columns: list[str]) -> None:
    definitions: list[dict[str, object]] = st.session_state.setdefault("feature_definitions", [])
    st.markdown("#### Variable structurée")
    operation_labels = {
        "Addition": "add",
        "Soustraction": "subtract",
        "Interaction / multiplication": "multiply",
        "Ratio / division": "divide",
        "Retard fixe": "lag",
        "Moyenne mobile arrière": "rolling_mean",
    }
    operation_label = st.selectbox(
        "Opération",
        list(operation_labels),
        key="new_feature_operation",
    )
    operation = operation_labels[operation_label]
    known = [*available_columns, *[str(item["name"]) for item in definitions]]
    suggested = available_name(operation_label, known)
    refresh_name("new_feature_name", suggested)
    feature_name = st.text_input("Nom stable", key="new_feature_name")
    unit_label = st.text_input("Étiquette d’unité", value="sans unité", key="new_feature_unit")
    rationale = st.text_area("Raison procédé (obligatoire)", key="new_feature_rationale", height=80)
    payload: dict[str, object] = {
        "name": feature_name.strip() or suggested,
        "operation": operation,
        "unit_label": unit_label,
        "rationale": rationale,
        "order": len(definitions),
    }
    if operation in {"add", "subtract", "multiply", "divide"}:
        left, right = st.columns(2)
        payload["inputs"] = [
            left.selectbox("Entrée 1", known, key="new_feature_input_1"),
            right.selectbox("Entrée 2", known, key="new_feature_input_2"),
        ]
        if operation == "divide":
            payload["zero_denominator_policy"] = st.selectbox(
                "Division par zéro",
                ["missing_with_warning", "error"],
                key="new_feature_zero_policy",
            )
    else:
        payload["inputs"] = [st.selectbox("Entrée", known, key="new_feature_input_1_temporal")]
        if operation == "lag":
            payload["periods"] = int(
                st.number_input(
                    "Nombre de périodes", min_value=1, value=1, key="new_feature_periods"
                )
            )
        else:
            roll = st.columns(2)
            payload["window"] = int(
                roll[0].number_input("Fenêtre", min_value=1, value=3, key="new_feature_window")
            )
            payload["min_periods"] = int(
                roll[1].number_input(
                    "Minimum valide", min_value=1, value=2, key="new_feature_min_periods"
                )
            )
            payload["include_current"] = st.checkbox(
                "Inclure la période courante", value=True, key="new_feature_include_current"
            )
    if st.button("Ajouter la variable", key="add_feature_button"):

        def add() -> None:
            definition = FeatureDefinition.model_validate(payload)
            definitions.append(definition.model_dump(mode="json"))

        if _safe_action(add):
            st.session_state.pop("new_feature_name", None)
            st.rerun()


def _add_flag_builder(available_columns: list[str], timestamps: list[pd.Timestamp]) -> None:
    flags: list[dict[str, object]] = st.session_state.setdefault("flag_definitions", [])
    st.markdown("#### Drapeau d’anomalie — aperçu seulement")
    flag_cols = st.columns(3)
    column = flag_cols[1].selectbox("Variable", available_columns, key="new_flag_column")
    method_label = flag_cols[2].selectbox(
        "Méthode", ["IQR", "Écart-type échantillon"], key="new_flag_method"
    )
    suggested = available_name(f"Drapeau · {column}", (str(item["name"]) for item in flags))
    refresh_name("new_flag_name", suggested)
    name = flag_cols[0].text_input("Nom du drapeau", key="new_flag_name")
    multiplier = st.number_input(
        "Multiplicateur",
        min_value=0.01,
        value=1.5 if method_label == "IQR" else 3.0,
        key="new_flag_multiplier",
    )
    tail = st.selectbox("Côté", ["both", "lower", "upper"], key="new_flag_tail")
    scope = st.radio(
        "Référence des seuils",
        ["Plage d’entraînement", "Toutes les valeurs disponibles (exploration)"],
        key="new_flag_scope",
        horizontal=True,
    )
    reference = ReferencePopulation()
    if scope == "Plage d’entraînement":
        if len(timestamps) < 2:
            st.info("Il faut au moins deux périodes pour séparer référence et validation.")
            return
        dates = st.columns(2)
        start = dates[0].selectbox(
            "Début de référence inclus (UTC)",
            timestamps[:-1],
            format_func=lambda item: item.isoformat(),
            key="new_flag_start",
        )
        end_options = [item for item in timestamps if item > start]
        proposed = timestamps[int(len(timestamps) * 0.75)]
        end = dates[1].selectbox(
            "Fin de référence exclue (UTC)",
            end_options,
            index=end_options.index(proposed) if proposed > start else 0,
            format_func=lambda item: item.isoformat(),
            key="new_flag_end",
        )
        reference = ReferencePopulation.model_validate(
            {"kind": "date_range", "start_utc": start, "end_utc": end}
        )
        st.caption(
            "Les seuils utilisent les valeurs disponibles de cette plage avant filtrage. "
            "Les mêmes bornes s’appliquent aux deux périodes. Pour exclure ce drapeau, "
            "la plage entière doit rester dans la période d’entraînement."
        )
        if flags:
            with st.expander("Réviser la référence d’un drapeau existant"):
                names = [str(flag["name"]) for flag in flags]
                selected = st.selectbox("Drapeau à réviser", names, key="flag_to_revise")
                st.caption(
                    "Seules les dates seront modifiées. Appliquez et enregistrez ensuite "
                    "les variables et filtres, puis vérifiez les exclusions recalculées."
                )
                if st.button("Affecter cette plage au drapeau", key="revise_flag_dates"):
                    flags[names.index(selected)]["reference"] = reference.model_dump(mode="json")
                    st.rerun()
    else:
        st.warning(
            "Ce calcul peut inclure la validation. Un drapeau exploratoire peut servir "
            "à la revue des mesures mais ne peut pas exclure de lignes d’un nouveau modèle."
        )
    rationale = st.text_area("Raison du repérage", key="new_flag_rationale", height=70)
    if st.button("Ajouter le drapeau", key="add_flag_button"):

        def add() -> None:
            definition = OutlierFlagDefinition(
                name=name.strip() or suggested,
                column=column,
                method="iqr" if method_label == "IQR" else "standard_deviation",
                multiplier=float(multiplier),
                tail=tail,
                reference=reference,
                rationale=rationale,
                order=len(flags),
            )
            flags.append(definition.model_dump(mode="json"))

        if _safe_action(add):
            st.session_state.pop("new_flag_name", None)
            st.rerun()


def _add_filter_builder(
    available_columns: list[str],
    timestamps: list[pd.Timestamp],
    final_period_end: pd.Timestamp,
    reviewed_flag_names: list[str],
) -> None:
    filters: list[dict[str, object]] = st.session_state.setdefault("filter_definitions", [])
    st.markdown("#### Filtre ordonné")
    operation_labels = {
        "Plage de dates": "date_range",
        "Valeur non manquante": "require_nonmissing",
        "Minimum": "minimum",
        "Maximum": "maximum",
        "Arrêt de production": "production_stop",
        "Exclure un drapeau revu": "exclude_flagged",
        "Exclusion manuelle exacte": "manual_exclusion",
    }
    operation_label = st.selectbox(
        "Type de filtre", list(operation_labels), key="new_filter_operation"
    )
    operation = operation_labels[operation_label]
    suggested = available_name(operation_label, (str(item["name"]) for item in filters))
    refresh_name("new_filter_name", suggested)
    name = st.text_input("Nom du filtre", key="new_filter_name")
    reason = st.text_area("Raison de l’exclusion (obligatoire)", key="new_filter_reason", height=70)
    active = st.checkbox("Actif", value=True, key="new_filter_active")
    payload: dict[str, object] = {
        "name": name.strip() or suggested,
        "operation": operation,
        "reason": reason,
        "active": active,
        "order": len(filters),
    }
    if operation == "date_range":
        boundaries = [item.isoformat() for item in timestamps]
        if boundaries:
            dates = st.columns(2)
            payload["start_utc"] = dates[0].selectbox(
                "Début inclusif UTC", boundaries, key="new_filter_start"
            )
            end_boundaries = [
                *[item.isoformat() for item in timestamps[1:]],
                final_period_end.isoformat(),
            ]
            payload["end_utc"] = dates[1].selectbox(
                "Fin exclusive UTC",
                end_boundaries,
                index=max(0, len(end_boundaries) - 1),
                key="new_filter_end",
            )
    elif operation in {"require_nonmissing", "minimum", "maximum", "production_stop"}:
        payload["column"] = st.selectbox(
            "Variable du filtre", available_columns, key="new_filter_column"
        )
        if operation != "require_nonmissing":
            payload["threshold"] = st.number_input("Seuil", value=0.0, key="new_filter_threshold")
    elif operation == "exclude_flagged":
        if reviewed_flag_names:
            payload["flag_name"] = st.selectbox(
                "Drapeau revu et persisté",
                reviewed_flag_names,
                key="new_filter_flag",
            )
        else:
            st.warning(
                "Exécutez d'abord la recette de drapeau, examinez son seuil et ses lignes "
                "repérées, puis revenez ajouter ce filtre."
            )
    else:
        payload["timestamps"] = st.multiselect(
            "Horodatages UTC exacts",
            [item.isoformat() for item in timestamps],
            key="new_filter_timestamps",
        )
    can_add = operation != "exclude_flagged" or bool(reviewed_flag_names)
    if st.button("Ajouter le filtre", key="add_filter_button", disabled=not can_add):

        def add() -> None:
            definition = FilterDefinition.model_validate(payload)
            filters.append(definition.model_dump(mode="json"))

        if _safe_action(add):
            st.session_state.pop("new_filter_name", None)
            st.rerun()


def _render_feature_workbench(root: Path) -> None:
    state = discover_project(root)
    if (
        state.preparation_recipe is None
        or not (state.layout.prepared / "prepared_data.parquet").is_file()
    ):
        return
    prepared = load_prepared_table(root)
    numeric = [
        column
        for column in prepared.columns
        if pd.api.types.is_numeric_dtype(prepared[column])
        and not pd.api.types.is_bool_dtype(prepared[column])
    ]
    feature_inputs = [column for column in numeric if column != "target_energy_mwh"]
    timestamps = list(pd.DatetimeIndex(prepared["period_start_utc"]))
    final_period_end = pd.Timestamp(prepared["period_end_utc"].iloc[-1])
    saved_view = (
        load_feature_artifacts(root)
        if (state.layout.features / "included_rows.parquet").is_file()
        else None
    )
    outlier_audits: list[dict[str, object]] = []
    if saved_view is not None:
        saved_result = saved_view.feature_manifest.get("result", {})
        saved_audits = (
            saved_result.get("outlier_flag_audits", []) if isinstance(saved_result, dict) else []
        )
        if isinstance(saved_audits, list):
            outlier_audits = [item for item in saved_audits if isinstance(item, dict)]
    draft_flags = st.session_state.get("flag_definitions", [])
    draft_flag_names = {
        definition.name
        for definition in (state.filter_recipe.flags if state.filter_recipe else [])
        if definition.active and definition.model_dump(mode="json") in draft_flags
    }
    reviewed_flag_names = [
        str(item.get("name"))
        for item in outlier_audits
        if str(item.get("name")) in draft_flag_names
    ]
    st.markdown("### 1.4 Variables, anomalies et filtres")
    st.caption(
        "La détection reste séparée de l'exclusion. Chaque filtre actif conserve sa raison et son "
        "compte avant/après."
    )
    builders = st.tabs(["Variables", "Drapeaux", "Filtres"])
    with builders[0]:
        _add_feature_builder(feature_inputs)
    with builders[1]:
        all_columns = [
            *numeric,
            *[str(item.get("name")) for item in st.session_state.get("feature_definitions", [])],
        ]
        _add_flag_builder(all_columns, timestamps)
    with builders[2]:
        all_columns = [
            *numeric,
            *[str(item.get("name")) for item in st.session_state.get("feature_definitions", [])],
        ]
        _add_filter_builder(
            all_columns,
            timestamps,
            final_period_end,
            reviewed_flag_names,
        )
    definitions = st.session_state.get("feature_definitions", [])
    flags = st.session_state.get("flag_definitions", [])
    filters = st.session_state.get("filter_definitions", [])
    list_cols = st.columns(3)
    list_cols[0].markdown(f"**Variables ({len(definitions)})**")
    list_cols[0].dataframe(_definitions_frame(definitions), width="stretch", height=220)
    list_cols[1].markdown(f"**Drapeaux ({len(flags)})**")
    list_cols[1].dataframe(_definitions_frame(flags), width="stretch", height=220)
    list_cols[2].markdown(f"**Filtres ({len(filters)})**")
    list_cols[2].dataframe(_definitions_frame(filters), width="stretch", height=220)
    remove_cols = st.columns(3)
    if (
        remove_cols[0].button("Retirer la dernière variable", key="remove_feature_button")
        and definitions
    ):
        definitions.pop()
        st.rerun()
    if remove_cols[1].button("Retirer le dernier drapeau", key="remove_flag_button") and flags:
        flags.pop()
        st.rerun()
    if remove_cols[2].button("Retirer le dernier filtre", key="remove_filter_button") and filters:
        filters.pop()
        st.rerun()
    if st.button(
        "Appliquer et enregistrer les variables/filtres",
        key="run_features_button",
        type="primary",
    ):

        def execute() -> None:
            with st.spinner("Application des recettes et construction du masque inclus/exclus…"):
                run_features_and_filters(
                    root,
                    [FeatureDefinition.model_validate(item) for item in definitions],
                    [OutlierFlagDefinition.model_validate(item) for item in flags],
                    [FilterDefinition.model_validate(item) for item in filters],
                )
            _reset_recipe_state(discover_project(root))

        if _safe_action(execute):
            st.success("Recettes et masque enregistrés.")
            st.rerun()
    if saved_view is not None:
        view = saved_view
        st.markdown("#### Revue distincte des drapeaux persistés")
        st.caption(
            "Ces seuils et lignes ont été calculés et sauvegardés. Un filtre "
            "d'exclusion ne peut référencer que l'un de ces drapeaux revus."
        )
        st.dataframe(_definitions_frame(outlier_audits), width="stretch", hide_index=True)
        flag_columns = [name for name in reviewed_flag_names if name in view.prepared_features]
        if flag_columns:
            flagged_mask = view.prepared_features[flag_columns].astype(bool).any(axis=1)
            audit_source_columns = [
                str(item.get("column"))
                for item in outlier_audits
                if str(item.get("column")) in view.prepared_features
            ]
            preview_columns = list(
                dict.fromkeys(["period_start_utc", *audit_source_columns, *flag_columns])
            )
            st.markdown("**Lignes repérées — aucune exclusion implicite**")
            st.dataframe(
                view.prepared_features.loc[flagged_mask, preview_columns],
                width="stretch",
                hide_index=True,
            )
        included_count = int(view.included_rows["included"].sum())
        excluded_count = len(view.included_rows) - included_count
        audit_cols = st.columns(3)
        audit_cols[0].metric("Lignes avant filtres", len(view.included_rows))
        audit_cols[1].metric("Incluses", included_count)
        audit_cols[2].metric("Exclues", excluded_count)
        result = view.filter_manifest.get("result", {})
        audits = result.get("filter_audits", []) if isinstance(result, dict) else []
        st.markdown("**Audit avant/après par filtre**")
        st.dataframe(pd.DataFrame(audits), width="stretch")
        mask_preview = view.included_rows.merge(
            view.prepared_features,
            on="period_start_utc",
            how="left",
            validate="one_to_one",
        )
        st.markdown("**Aperçu du masque persistant et des périodes**")
        st.dataframe(mask_preview, width="stretch", height=300)
        chart = view.prepared_features.set_index("period_start_utc")
        chart_columns = [item for item in ["target_energy_mwh", *numeric[:2]] if item in chart]
        st.line_chart(chart[chart_columns], height=280)


def _render_source_import() -> None:
    st.caption("Les fichiers validés dans PlantMV/data sont disponibles pour tous les projets.")
    upload = st.file_uploader(
        "Fichier à importer",
        type=["csv", "xlsx", "parquet", "db", "sqlite", "sqlite3"],
        key="source_upload",
    )
    if st.button(
        "Valider et importer dans data", key="save_source_button", disabled=upload is None
    ):
        assert upload is not None
        try:
            source = import_dataset(upload.name, upload.getvalue())
        except (PlantEnergyModelerError, OSError, ValueError) as exc:
            st.error(str(exc))
        else:
            st.success(
                f"Disponible dans la liste des sources · {source.relative_to(data_directory())}"
            )
            for notice in require_dataset(source).notices:
                st.warning(notice)


def _select_source(root: Path, saved_source: Path | None, *, key: str) -> Path | None:
    with st.spinner("Vérification des jeux de données dans la bibliothèque…"):
        sources, rejected = library_catalog()
    if rejected:
        with st.expander(f"Fichiers à corriger dans data ({len(rejected)})"):
            for path, reason in rejected.items():
                st.warning(f"{path.relative_to(data_directory())} — {reason}")
    try:
        current = get_project_source(root)
    except PlantEnergyModelerError as exc:
        st.warning(str(exc))
        current = None
    else:
        if current is None:
            # Older projects can predate the explicit source pointer.
            current = saved_source or next(iter(list_source_snapshots(root)), None)
    options = [str(p) for p in sources]
    if current is not None and current not in sources:
        result = check_dataset(current)
        if result.error:
            st.warning(f"Source précédente « {current.name} » indisponible. {result.error}")
            current = None
        elif library_reference(current) is None:
            st.caption(f"Source historique en cours · {current.name}")

    def choose() -> None:
        if selected := st.session_state.get(key):
            try:
                path = Path(selected)
                if library_reference(path) is None:
                    raise ValueError("Choisissez un fichier dans PlantMV/data.")
                require_dataset(path)
                _queue_project_activation(root, source_path=path)
            except (PlantEnergyModelerError, OSError, ValueError) as exc:
                st.session_state[key] = None
                st.session_state["project_source_error"] = str(exc)
        elif str(current) in options:
            st.session_state[key] = str(current)

    st.selectbox(
        "Source du projet",
        options,
        index=options.index(str(current)) if str(current) in options else None,
        placeholder="Choisir un jeu de données dans PlantMV/data",
        format_func=lambda value: str(Path(value).relative_to(data_directory())),
        key=key,
        on_change=choose,
        help=(
            "Toutes les analyses du projet utilisent cette source. "
            "Pour ajouter un fichier, ouvrez Bibliothèque de données."
        ),
    )
    if error := st.session_state.pop("project_source_error", None):
        st.error(error)
    if current is not None and current.suffix.lower() == ".xlsx":
        notes = check_dataset(current).notices
        if notes:
            with st.expander("Onglets écartés du classeur"):
                for note in notes:
                    st.write(note)
    return current


def _working_source(root: Path, source: Path) -> Path | None:
    if source.suffix.lower() not in SQLITE_FORMATS:
        return source
    from plant_energy_modeler.exercise_sqlite import current_extract
    from sqlite_view import render_sqlite_import

    extracted = render_sqlite_import(root, source, expanded=current_extract(root, source) is None)
    if extracted is None:
        st.info(
            "Choisissez une table ou configurez une extraction temporelle pour lire cette base."
        )
    return extracted


def _data_workspace() -> None:
    root = _project_root()
    st.title("Données et préparation")
    st.markdown("### 1.1 Choisir la source du projet")
    state = discover_project(root)
    recipe = state.preparation_recipe
    source_path = _select_source(
        root, recipe.data.path if recipe else None, key="preparation_source"
    )
    if source_path is None:
        st.info("Importez une source pour préparer les données énergétiques du projet.")
        return
    st.caption(f"Source active · `{source_path.name}`")
    source_path = _working_source(root, source_path)
    if source_path is None:
        return
    try:
        sheet = _render_preparation_form(root, source_path)
    except (PlantEnergyModelerError, OSError, ValueError, KeyError) as exc:
        st.error(
            "Impossible de lire ou mapper la source. Les choix sont conservés; "
            f"corrigez le fichier ou les options d'import : {exc}"
        )
        return
    if recipe is None or recipe.data.path != source_path or recipe.data.sheet != sheet:
        return
    if (state.layout.prepared / "prepared_data.parquet").is_file():
        st.markdown("### 1.3 Qualité et série préparée")
        _render_quality(root)
        prepared = load_prepared_table(root)
        st.dataframe(prepared, width="stretch", height=280)
        chart_columns = [
            column
            for column in prepared.columns
            if column not in {"period_start_utc", "period_end_utc", "period_start_local"}
            and pd.api.types.is_numeric_dtype(prepared[column])
        ][:4]
        st.line_chart(prepared.set_index("period_start_utc")[chart_columns], height=300)
        with st.expander("Configuration effective enregistrée", expanded=False):
            assert state.preparation_recipe is not None
            st.json(state.preparation_recipe.model_dump(mode="json"))
    _render_feature_workbench(root)


def _render_pca_plots(
    projection: PcaProjection,
    frame: pd.DataFrame,
    color_column: str | None,
    view: ObservationView,
    workspace: Path,
) -> None:
    from pca_score_view import score_color_title
    from plot_view import display_plotly

    cp1, cp2 = COMPONENTS
    variance1, variance2 = projection.explained_variance_percent[:2]
    x_title = f"{cp1} ({variance1:.1f} %)"
    y_title = f"{cp2} ({variance2:.1f} %)"
    scores = projection.scores.loc[projection.scores.index.isin(view.visible)]
    score_plot = go.Figure()
    score_plot.update_layout(
        xaxis={"title": x_title, "zeroline": True},
        yaxis={"title": y_title, "zeroline": True, "scaleanchor": "x"},
        height=420,
    )
    if not projection.ellipse.empty:
        score_plot.add_trace(
            go.Scatter(
                x=projection.ellipse[cp1],
                y=projection.ellipse[cp2],
                mode="lines",
                line={"color": "#64717a", "width": 1.5},
                name="Ellipse à 95 %",
                hoverinfo="skip",
                showlegend=False,
            )
        )
    points = pd.DataFrame(
        {
            "x": scores[cp1],
            "y": scores[cp2],
            "info": [
                f"Observation {row + 1}<br>{cp1} {x:.4g}<br>{cp2} {y:.4g}"
                for row, x, y in zip(scores.index, scores[cp1], scores[cp2], strict=True)
            ],
        },
        index=scores.index,
    )
    heat = None
    if color_column is not None:
        heat = frame[color_column].iloc[projection.scores.index].set_axis(projection.scores.index)
    color_title = score_color_title(frame, color_column) if color_column is not None else ""
    add_observation_points(
        score_plot, points, view, name="Sans groupe", heat=heat, heat_title=color_title
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Projection des observations (scores)", help=PANEL_HELP["pca_scores"])
        if scores.empty:
            st.info("Aucun score visible avec les filtres actuels.")
        else:
            draw_selectable(score_plot, view, key="scores")
        if not scores.empty and not projection.ellipse.empty:
            st.caption("Ellipse délimitée par le 95e percentile des distances des scores.")
        render_observation_groups(workspace, view, beside_scores=True)
    with right:
        st.subheader("Projection des variables (loadings)", help=PANEL_HELP["pca_loadings"])
        loadings = projection.loadings
        extent = 1.2 * float(np.abs(loadings[[cp1, cp2]].to_numpy()).max())
        loading_plot = go.Figure(
            go.Scatter(
                x=loadings[cp1].tolist(),
                y=loadings[cp2].tolist(),
                text=loadings.index.tolist(),
                mode="markers+text",
                marker={"color": "#25628d", "size": 8},
                textfont={"size": 11},
                textposition=["top right" if x <= 0 else "top left" for x in loadings[cp1]],
                hovertemplate=f"%{{text}}<br>{cp1} %{{x:.6g}}<br>{cp2} %{{y:.6g}}<extra></extra>",
                showlegend=False,
            )
        )
        axis = {"range": [-extent, extent], "zeroline": False}
        loading_plot.update_layout(
            xaxis={**axis, "title": x_title},
            yaxis={**axis, "title": y_title},
            height=420,
            margin={"l": 45, "r": 20, "t": 20, "b": 45},
        )
        origin = {"color": "#58697a", "width": 2}
        loading_plot.add_hline(y=0, line=origin, layer="below")
        loading_plot.add_vline(x=0, line=origin, layer="below")
        display_plotly(loading_plot, key="pca_loadings", numeric_axes=(cp1, cp2))
        st.caption("Les coordonnées sont les coefficients des variables sur CP1 et CP2.")


def _render_score_contributions(projection: PcaProjection, view: ObservationView) -> None:
    names = {group.name: group.rows for group in view.groups.groups}
    options = [None, *names] if view.selection else list(names)
    if not options:
        return
    with st.expander("Contributions au score moyen", expanded=bool(view.selection)):
        group = st.selectbox(
            "Observations à comparer",
            options,
            format_func=lambda name: "Sélection active" if name is None else name,
            key=f"pca_contribution_{view.key}",
        )
        rows = view.selection if group is None else names[group]
        contributions = projection.mean_score_contributions(rows)
        if contributions.empty:
            st.info("Aucune observation de ce profil n’a de score pour les variables de l’ACP.")
            return
        st.caption(
            "La somme des contributions d’un axe donne le score moyen du profil sur cet axe."
        )
        st.dataframe(
            contributions.rename_axis("Variable").reset_index(), hide_index=True, width="stretch"
        )


def _process_workspace(destination: str = PROCESS_WORKSPACE) -> None:
    from analysis_display import (
        AnalysisDisplay,
        AnalysisDisplayStore,
        enter_analysis,
        time_columns,
        visible_preparation,
    )
    from analysis_view import render_analysis_picker
    from composed_sheet_view import PANEL_CATALOG, legacy_panel_kinds, render_composed_sheet
    from plant_energy_modeler.analysis_catalog import (
        analysis_observation_key,
        configure_analysis,
        get_active_analysis,
        legacy_analysis,
    )
    from plant_energy_modeler.analysis_sheets import SHEET_LABELS, get_active_sheet
    from plot_view import bind_plot_view
    from preparation_stage_view import (
        PREPARED,
        explain_stage,
        prepared_prefix,
        select_stage,
        stage_options,
    )
    from sheet_composer import render_sheet_composer
    from sheet_view import render_sheet_picker

    root = _project_root()
    st.title(destination)
    if destination == PREDICTION_WORKSPACE:
        from predictive_guidance import choose_prediction_goal

        task = choose_prediction_goal()
        if task == "energy":
            st.button(
                "Ouvrir l’analyse énergétique",
                type="primary",
                on_click=lambda: st.session_state.update(
                    workspace_radio=ENERGY_WORKSPACE, energy_step=ENERGY_DATA
                ),
            )
            return
    source_info = st.empty()
    project_source = st.container()
    series_navigation = st.container()
    sheet_navigation = st.container()
    stage_panel = st.container()
    series_content = st.container()
    recipe = discover_project(root).preparation_recipe
    try:
        has_source = get_project_source(root) is not None
    except PlantEnergyModelerError:
        has_source = False
    has_source = has_source or bool(list_source_snapshots(root)) or recipe is not None
    import_area = (
        project_source.expander("Changer la source du projet") if has_source else project_source
    )
    with import_area:
        project_input = _select_source(root, recipe.data.path if recipe else None, key="pca_source")
    if project_input is None:
        if destination == MONITOR_WORKSPACE:
            from monitoring_formula_view import render_monitoring_formulas

            active = get_active_analysis(root) or legacy_analysis(root)
            workspace = active.workspace_root(root)
            enter_analysis(workspace, "sans_source")
            render_monitoring_formulas(
                workspace,
                "sans_source",
                on_open_pca=lambda: st.session_state.update(workspace_radio=PROCESS_WORKSPACE),
                has_source=False,
            )
            return
        st.info(
            "Choisissez une source dans la liste. Pour ajouter un fichier, "
            "ouvrez Bibliothèque de données."
        )
        return
    source_info.caption(f"Source active `{project_input.name}`")
    with project_source:
        source = _working_source(root, project_input)
    if source is None:
        return
    try:
        active = get_active_analysis(root) or legacy_analysis(root)
        source_format = source_format_from_path(source)
        saved_source = recipe.data if recipe is not None and recipe.data.path == source else None
        sheet = None
        if source_format.value == "xlsx":
            sheets = list(require_dataset(source).sheets)
            default_sheet = active.sheet or (saved_source.sheet if saved_source else None) or "Data"
            sheet_key = (
                "pca_sheet" if active.id == "historique" else f"pca_sheet_{active.id}_{source}"
            )
            sheet_changed = f"_selected_sheet_{sheet_key}"
            if st.session_state.get("_xlsx_source") != str(source):
                st.session_state.pop(sheet_key, None)
            st.session_state["_xlsx_source"] = str(source)
            sheet = import_area.selectbox(
                "Feuille XLSX",
                sheets,
                index=_index(sheets, default_sheet),
                key=sheet_key,
                on_change=lambda: st.session_state.update({sheet_changed: True}),
            )
        csv_options = saved_source.csv_options if saved_source is not None else None
        if source.suffix.lower() == ".csv" and csv_options is None:
            detected = require_dataset(source)
            if detected.delimiter != "," or detected.decimal != ".":
                csv_options = detected.csv_options()
        file_stat = source.stat()
        cache_key = (source, sheet, csv_options, file_stat.st_size, file_stat.st_mtime_ns)
        cached = st.session_state.get("analysis_loaded_source")
        if cached is not None and cached[0] == cache_key:
            _, raw_frame, source_key = cached
        else:
            raw_frame = read_source_frame(
                source, source_format, sheet=sheet, csv_options=csv_options
            )
            raw_frame.columns = raw_frame.columns.map(str)
            source_key = observation_source_key(source, sheet, csv_options)
            st.session_state["analysis_loaded_source"] = (cache_key, raw_frame, source_key)
    except (PlantEnergyModelerError, OSError, ValueError) as exc:
        st.error(f"Erreur de lecture de la source ({exc})")
        return

    try:
        # The source snapshot and live connection belong to the project. All analysis
        # artifacts below this point belong to the selected analysis.
        full_frame = raw_frame
        if (
            sheet is not None
            and st.session_state.pop(sheet_changed, False)
            and (source.resolve().is_relative_to(root) or library_reference(source) is not None)
        ):
            if get_project_source(root) is None:
                set_project_source(root, source)
                active = get_active_analysis(root) or legacy_analysis(root)
            keep = [c for c in active.columns or [] if c in full_frame.columns]
            active = configure_analysis(
                root,
                active.id,
                source=source,
                sheet=sheet,
                columns=keep or None,
                expected_revision=active.revision,
                available_columns=full_frame.columns,
            )

        def restore_sheet(_source: Path, _sheet: str | None) -> None:
            # The newly active analysis has its own sheet widget on the next run.
            st.rerun()

        workbook_key = source_key
        workspace = active.workspace_root(root)
        source_key = analysis_observation_key(active, workbook_key)
        variable_key = (
            hashlib.sha256((source_key + repr(tuple(active.columns))).encode()).hexdigest()
            if active.columns is not None
            else source_key
        )
        with series_navigation.expander("Analyses du projet"):
            render_analysis_picker(
                root, project_input, sheet, full_frame, workbook_key, on_switch_source=restore_sheet
            )
        if destination == MONITOR_WORKSPACE:
            from monitoring_formula_view import render_monitoring_formulas

            enter_analysis(workspace, f"formulas_{variable_key}", observation_key=source_key)
            source_info.caption(f"Projet « {root.name} » · Analyse « {active.name} »")
            numeric = active.select_columns(full_frame).select_dtypes(include="number")

            def open_pca_from_monitoring() -> None:
                from pca_navigation_view import open_monitoring_pca_sheet

                try:
                    pca_sheet = open_monitoring_pca_sheet(workspace)
                except (PlantEnergyModelerError, OSError, ValueError) as exc:
                    st.session_state["monitor_open_pca_error"] = str(exc)
                    return
                st.session_state["workspace_radio"] = PROCESS_WORKSPACE
                st.session_state[_column_widget_key("analysis_section", str(workspace))] = (
                    "Feuilles"
                )
                presentation = pca_sheet.presentation_identity(variable_key)
                st.session_state[f"sheet_pca_setup_{presentation}"] = True

            if error := st.session_state.pop("monitor_open_pca_error", None):
                st.error(f"Impossible d’ouvrir la feuille ACP ({error}).")
            render_monitoring_formulas(
                workspace,
                variable_key,
                numeric.columns.tolist(),
                on_open_pca=open_pca_from_monitoring,
            )
            return

        if destination == PREDICTION_WORKSPACE:
            section = destination
            presentation_id = f"prediction_{variable_key}"
            stage_identity = presentation_id
            enter_analysis(workspace, presentation_id, observation_key=source_key)
            display = AnalysisDisplayStore(
                workspace, presentation_id, observation_key=source_key, named=True
            )
        else:
            section_key = _column_widget_key("analysis_section", str(workspace))
            section = series_navigation.radio(
                "Espace de l’analyse",
                ["Feuilles", "Prétraitement", "Études statistiques"],
                key=section_key,
                horizontal=True,
                help=(
                    "Les feuilles affichent les résultats. Le prétraitement permet de modifier "
                    "les opérations partagées par les feuilles de cette analyse."
                ),
            )
            if section == "Feuilles":
                series_navigation.caption(
                    "L’analyse regroupe variables, groupes et prétraitement. Chaque feuille "
                    "conserve sa composition, la disposition des graphiques et leurs réglages."
                )
                with sheet_navigation:
                    work_sheet = render_sheet_picker(
                        workspace, key=_column_widget_key("sheets", str(workspace))
                    )
            else:
                work_sheet = get_active_sheet(workspace)
            presentation_id = work_sheet.presentation_identity(variable_key)
            bind_plot_view(workspace, presentation_id)
            sheet_layouts = {
                "detail": "Vue détaillée",
                "grid": "Grille des variables",
                "overlay": "Superposer les variables (axe Y commun)",
            }
            if work_sheet.kind in sheet_layouts:
                initial_mode = "Séries temporelles"
            elif work_sheet.kind in {"statistics", "group_statistics"}:
                initial_mode = "Statistiques des variables"
            else:
                initial_mode = SHEET_LABELS.get(work_sheet.kind, "Composition libre")
            enter_analysis(workspace, presentation_id, observation_key=source_key)
            display = AnalysisDisplayStore(
                workspace,
                presentation_id,
                observation_key=source_key,
                named=active.id != "historique" or not work_sheet.is_primary,
                series_key=None if work_sheet.is_primary else presentation_id,
                defaults=AnalysisDisplay(
                    mode=initial_mode,
                    layout=sheet_layouts.get(work_sheet.kind, "Grille des variables"),
                    statistics_by_group=work_sheet.kind == "group_statistics",
                ),
            )
            stage_identity = work_sheet.presentation_identity(source_key)
        clocks = (
            time_columns(full_frame, saved_source.timestamp_column if saved_source else None)
            if active.columns is not None
            else []
        )
        raw_frame = active.select_columns(full_frame, time_columns=clocks)
        if clocks:
            raw_frame = raw_frame.loc[:, list(dict.fromkeys([*clocks, *raw_frame.columns]))]
        groups = load_observation_groups(workspace, source_key)
        pending_stage_key = f"prepared_next_{source_key}"
        project_context = f"Projet « {root.name} »  ›  Analyse « {active.name} »"
        source_label = project_input.name if sheet is None else f"{source.name} · onglet {sheet}"
        if section == "Prétraitement":
            from observation_view import preparation_observations

            source_info.caption(f"{project_context}  ›  Prétraitement · Source {source_label}")
            with series_content:
                heading, action = st.columns([3, 1], vertical_alignment="center")
                heading.subheader("Prétraitement")
                action.button(
                    "Revenir à la feuille",
                    key=f"return_to_sheets_{stage_identity}",
                    on_click=lambda: st.session_state.update({section_key: "Feuilles"}),
                    width="stretch",
                    help=f"Ouvrir la feuille « {work_sheet.name} ».",
                )
                st.caption(
                    "Les opérations de cette analyse s’appliquent dans l’ordre enregistré. "
                    "Chaque feuille choisit jusqu’à quelle étape les utiliser."
                )
                if st.session_state.pop(pending_stage_key, False):
                    display.save(stage=PREPARED, stage_notice=None)
                    # The sheet remounts its radio from this persisted preference on return.
                    st.session_state.pop(f"exploration_stage_{stage_identity}", None)
                    st.success(
                        f"Opération ajoutée. La feuille « {work_sheet.name} » "
                        "utilisera les données préparées à votre retour."
                    )
                try:
                    full_preparation = prepared_prefix(
                        full_frame, source_key, groups.steps, full=True
                    )
                except (PlantEnergyModelerError, ValueError, KeyError) as exc:
                    st.warning(
                        f"Impossible de calculer la préparation complète ({exc}). "
                        "L’aperçu utilise les données brutes. Vérifiez les opérations enregistrées."
                    )
                    full_preparation = prepared_prefix(full_frame, source_key, [], full=False)
                editor_preparation = (
                    visible_preparation(full_preparation, full_frame.columns, raw_frame.columns)
                    if active.columns is not None
                    else full_preparation
                )
                step_view = preparation_observations(
                    workspace, source_key, groups, editor_preparation.rows
                )
                render_preprocessing(workspace, full_frame, editor_preparation, step_view)
            return

        options = stage_options(groups.steps)
        with stage_panel:
            stage, step_count = select_stage(
                options,
                display,
                stage_identity,
                added_step=(
                    destination == PROCESS_WORKSPACE
                    and st.session_state.pop(pending_stage_key, False)
                ),
            )
        selected_steps = groups.steps[:step_count]
        active_steps = [s for s in selected_steps if not isinstance(s, TrimRule) or s.active]
        data_key = (variable_key, preparation_signature(selected_steps))
        try:
            selected_preparation = prepared_prefix(
                full_frame, source_key, selected_steps, full=step_count == len(groups.steps)
            )
        except (PlantEnergyModelerError, ValueError, KeyError) as exc:
            stage_panel.error(
                f"Impossible de calculer les données de cette étape ({exc}). "
                "Choisissez les données brutes ou une étape antérieure pour vérifier la recette."
            )
            return
        project_frame = selected_preparation.frame
        active_preparation = (
            visible_preparation(selected_preparation, full_frame.columns, raw_frame.columns)
            if active.columns is not None
            else selected_preparation
        )
        frame, included = active_preparation.frame, active_preparation.rows
        if destination == PREDICTION_WORKSPACE:
            from predictive_view import render_predictive

            source_info.caption(f"{project_context} · Source {source_label}")
            with stage_panel:
                view = observation_controls(source_key, frame, groups, included, root=workspace)
                explain_stage(stage, options, step_count, selected_preparation, len(view.visible))
            if any(
                (isinstance(op, TimeShift) and op.minutes < 0)
                or (isinstance(op, FillMissing) and op.method == "linear")
                for op in active_steps
            ):
                st.warning(
                    "Cette préparation utilise des mesures futures. Pour évaluer une prévision "
                    "prospective, choisissez une étape qui utilise uniquement le passé."
                )
            if task == "maintenance":
                from maintenance_view import render_maintenance

                render_maintenance(frame, view.visible, key=presentation_id, show_title=True)
            else:
                render_predictive(
                    frame,
                    included,
                    view,
                    data_key=data_key,
                    root=workspace,
                    presentation_id=presentation_id,
                    measured_source=raw_frame,
                    steps=active_steps,
                    section=task,
                )
            return

        if section == "Études statistiques":
            from study_view import render_study

            source_info.caption(f"{project_context} · Source {source_label}")
            with stage_panel:
                view = observation_controls(source_key, frame, groups, included, root=workspace)
                explain_stage(stage, options, step_count, selected_preparation, len(view.visible))
            with series_content:
                render_study(workspace, source_key, frame, view, display, stage)
            return

        analysis = initial_mode
        with sheet_navigation:
            layout = render_sheet_composer(
                workspace,
                work_sheet,
                source_key,
                sheet_display=display,
                catalog=PANEL_CATALOG,
                variables=frame.select_dtypes(include="number").columns.tolist(),
                groups=[group.name for group in groups.groups],
                default_kinds=legacy_panel_kinds(work_sheet.kind, analysis, display),
            )
        sheet_type = analysis if work_sheet.is_primary else SHEET_LABELS[work_sheet.kind]
        sheet_help = PANEL_HELP[work_sheet.kind]
        if layout is not None:
            sheet_type = "Composition libre"
            titles = [block.title for row in layout.rows() for block in row]
            sheet_help = (
                "Éléments affichés dans cette feuille · " + ", ".join(titles)
                if titles
                else "Choisissez les graphiques et tableaux dans « Composer la feuille »."
            )
        source_info.caption(
            f"{project_context}  ›  Feuille « {work_sheet.name} » · {sheet_type}  \n"
            f"Source {source_label} · Groupes de cette analyse : {len(groups.groups)}",
            help=sheet_help,
        )
        if layout is not None and not any(block.visible_in_sheet for block in layout.blocks):
            st.info(
                "Feuille vide. Dans « Composer la feuille », cochez les éléments à afficher "
                "puis cliquez sur « Appliquer à la feuille »."
            )
            return
        with stage_panel:
            view = observation_controls(source_key, frame, groups, included, root=workspace)
            explain_stage(stage, options, step_count, selected_preparation, len(view.visible))
            if layout is None and analysis in {"ACP", "Diagnostics ACP"}:
                st.caption(
                    "L’ACP retient les observations complètes et finies pour ses variables. "
                    "Masquer une cellule peut réduire le nombre de scores sans retirer sa ligne."
                )
        has_inspector = (
            any(b.enabled and b.kind == "pca_inspector" for b in layout.blocks)
            if layout is not None
            else analysis == "Diagnostics ACP"
        )
        if view.selection and not has_inspector:
            from pca_navigation_view import render_inspector_link

            with stage_panel:
                score_variables = None
                if analysis == "ACP":
                    score_variables = display.settings.pca_variables
                    if score_variables is None:
                        score_variables = frame.select_dtypes(include="number").columns[:5].tolist()
                render_inspector_link(workspace, display, variable_key, view, score_variables)
        if layout is None and analysis != "Tableau des données":
            preview = st.expander("Aperçu de la feuille", on_change="rerun")
            if preview.open:
                preview.dataframe(frame.iloc[view.visible[:20]], width="stretch", hide_index=True)
    except (PlantEnergyModelerError, OSError, ValueError, KeyError) as exc:
        st.error(str(exc))
        return
    if (
        layout is not None
        or analysis in {"Séries temporelles", "Synthèse", "Diagnostics ACP", "ACP"}
    ) and sheet is not None:
        dictionary = st.session_state.get("analysis_variable_dictionary")
        if dictionary is None or dictionary[0] != cache_key or len(dictionary) != 3:
            try:
                metadata = read_xlsx_variables(source, sheet, full_frame.columns)
                dictionary = (
                    cache_key,
                    {item.column: item.unit for item in metadata if item.unit},
                    {item.column: item.description for item in metadata if item.description},
                )
                st.session_state["analysis_variable_dictionary"] = dictionary
            except PlantEnergyModelerError as exc:
                dictionary = None
                st.warning(f"Lecture du dictionnaire de variables impossible ({exc})")
        if dictionary is not None:
            frame.attrs["plantmv_units"] = dictionary[1]
            frame.attrs["plantmv_descriptions"] = dictionary[2]
    if layout is not None:
        visible_kinds = {b.kind for row in layout.rows() for b in row}
        with series_content:
            render_composed_sheet(
                layout,
                workspace,
                display,
                view,
                active_preparation,
                project_frame=project_frame,
                raw_frame=raw_frame,
                data_key=data_key,
                source_label=source_label,
                preferred_time=saved_source.timestamp_column if saved_source else None,
            )
        if visible_kinds:
            with stage_panel:
                render_observation_groups(workspace, view)
        return

    if analysis in {"Catalogue des variables", "Tableau des données"}:
        from plant_energy_modeler.variable_catalog import variable_catalog

        with series_content:
            observed = frame.iloc[view.visible]
            if analysis == "Tableau des données":
                st.subheader("Données de l’analyse")
                st.caption(f"{len(observed):,} observations · {len(observed.columns)} colonnes")
                table = observed.copy()
                group_column = "Groupe"
                while group_column in table.columns:
                    group_column += " (analyse)"
                table.insert(0, group_column, view.labels(view.visible).array)
                st.dataframe(
                    table,
                    width="stretch",
                    hide_index=True,
                    height=530,
                    column_config={
                        group_column: st.column_config.TextColumn(
                            pinned=True, help="Les appartenances multiples sont séparées par « · »."
                        )
                    },
                )

            else:
                st.subheader("Catalogue des variables")
                st.dataframe(
                    variable_catalog(observed).reset_index(),
                    width="stretch",
                    hide_index=True,
                    height=530,
                )
        return
    if analysis == "Statistiques des variables":
        from variable_statistics_view import render_variable_statistics

        with series_content:
            render_variable_statistics(frame, view, display)
        return
    if analysis not in {"Séries temporelles", "ACP", "Diagnostics ACP"}:
        render_observation_groups(workspace, view)
    if analysis == "Corrélations":
        from correlation_view import render_correlations

        with series_content:
            render_correlations(frame, view, display, project_frame=project_frame)
        return
    if analysis == "Nuage de points X/Y":
        from scatter_view import render_scatter

        with series_content:
            render_scatter(frame, view, display)
        return
    if analysis == "Diagramme de quartiles":
        from quartiles_view import render_quartiles

        with series_content:
            render_quartiles(frame, view, display, project_frame=project_frame)
        return
    if analysis == "Diagnostics ACP":
        from advanced_pca_view import render_advanced_pca

        render_advanced_pca(
            workspace,
            frame,
            included,
            view,
            data_key=data_key,
            display=display,
            source_label=source_label,
        )
        return
    if analysis == "Synthèse":
        render_summary(workspace, raw_frame, active_preparation, view)
    if analysis in {"Séries temporelles", "Synthèse"}:
        units: dict[str, str] = dict(frame.attrs.get("plantmv_units", {}))

        def render_series() -> None:
            display.series_settings(restore=True)
            render_time_series(
                frame,
                view=view,
                data_key=data_key,
                preferred_time=saved_source.timestamp_column if saved_source is not None else None,
                units=units,
                group_project=workspace if analysis == "Séries temporelles" else None,
                analysis_variables=(list(frame.columns) if active.id != "historique" else None),
                display_store=display,
            )
            display.series_settings(restore=False)

        if analysis == "Synthèse":
            with st.expander("Graphique des mesures"):
                render_series()
        else:
            with series_content:
                render_series()
        return
    numeric = frame.select_dtypes(include="number").columns.tolist()
    if len(numeric) < 2:
        st.info("Choisissez une feuille contenant au moins deux colonnes numériques.")
        render_observation_groups(workspace, view)
        return
    st.subheader("Analyse en composantes principales")
    variables = st.multiselect(
        "Variables de l’ACP",
        numeric,
        default=(
            [v for v in display.settings.pca_variables if v in numeric]
            if display.settings.pca_variables is not None
            else numeric[:5]
        ),
        key=display.widget("pca_variables"),
        help="L’ACP centre et réduit les variables sélectionnées.",
    )
    from pca_score_view import score_color_variable

    color = score_color_variable(frame, display)
    if display.settings.pca_variables is not None or variables != numeric[:5]:
        display.save(pca_variables=variables)
    if len(variables) < 2:
        st.info("Sélectionnez au moins deux variables pour afficher les projections.")
        render_observation_groups(workspace, view)
        return
    components = st.number_input(
        "Nombre de composantes retenues",
        1,
        len(variables),
        value=min(display.settings.pca_components, len(variables)),
        key=display.widget("simple_pca_components"),
    )
    if components != display.settings.pca_components:
        display.save(pca_components=components)
    try:
        projection = project_pca(
            frame.iloc[included], variables, source_rows=included, n_components=components
        )
    except (PlantEnergyModelerError, ValueError) as exc:
        st.error(str(exc))
        render_observation_groups(workspace, view)
        return
    retained = len(projection.scores)
    variance = sum(projection.explained_variance_percent)
    summary = st.columns(3)
    summary[0].metric("Observations analysées", retained)
    summary[1].metric("Lignes exclues", projection.source_rows - retained)
    summary[2].metric("Variance expliquée cumulée", f"{variance:.1f} %")
    st.caption(
        "« Lignes exclues » compte, parmi les observations présentes à l’étape choisie, "
        "celles qui ont une valeur manquante ou non finie pour au moins une variable de l’ACP."
    )
    with st.expander(
        "Résumé du modèle ACP (R² et Q²)", expanded=components == 1, on_change="rerun"
    ) as overview:
        if overview.open:
            from advanced_pca_view import render_variance
            from plant_energy_modeler.exercise_pca import component_curve

            data = frame.iloc[projection.scores.index][variables].to_numpy(dtype=float)
            r2 = np.cumsum(projection.explained_variance_percent) / 100
            render_variance(component_curve(data, r2), f"simple_{view.key}")
    if components >= 2:
        _render_pca_plots(projection, frame, color, view, workspace)
    else:
        st.info("Choisissez au moins deux composantes pour afficher les projections en plan.")
        render_observation_groups(workspace, view)
    _render_score_contributions(projection, view)


def _model_workspace() -> None:
    root = _project_root()
    state = discover_project(root)
    st.title("Modèles OLS et PLS")
    st.caption(
        "Un seul jeu de lignes complètes et une seule séparation chronologique alimentent les deux "
        "méthodes. Le candidat sauvegardé contient toujours la paire OLS + PLS."
    )
    if state.feature_recipe is None:
        st.info("Appliquez les variables et les filtres dans **Données et préparation**.")
        return
    artifacts = load_feature_artifacts(root)
    project = state.preparation_recipe
    assert project is not None
    saved_model: dict[str, object] = {}
    if state.history:
        latest = max(state.history, key=lambda item: item.created_at)
        saved_manifest_recipe = load_saved_candidate(root, latest.candidate_id).manifest.get(
            "recipe", {}
        )
        if isinstance(saved_manifest_recipe, dict):
            saved_model = saved_manifest_recipe
    term_options = [
        *project.data.process_columns,
        *[item.name for item in state.feature_recipe.ordered_features()],
    ]
    term_options = list(dict.fromkeys(item for item in term_options if item != "target_energy_mwh"))
    target_options = [
        column
        for column in artifacts.prepared_features.columns
        if pd.api.types.is_numeric_dtype(artifacts.prepared_features[column])
        and not pd.api.types.is_bool_dtype(artifacts.prepared_features[column])
    ]
    target_column = st.selectbox(
        "Y — cible énergétique",
        target_options,
        index=_index(
            target_options,
            str(saved_model.get("target_column", "target_energy_mwh")),
        ),
        key="model_target",
    )
    saved_terms = saved_model.get("model_terms", [])
    default_terms = (
        [str(item) for item in saved_terms if str(item) in term_options]
        if isinstance(saved_terms, list)
        else []
    ) or term_options[: min(3, len(term_options))]
    model_terms = st.multiselect(
        "Termes X",
        term_options,
        default=default_terms,
        key="model_terms",
        help=(
            "La limite standard est de cinq termes. Les sources brutes distinctes restent visibles."
        ),
    )
    override = st.checkbox(
        "Autoriser explicitement un candidat non standard de plus de 5 termes",
        value=int(saved_model.get("model_term_limit", 5)) > 5,
        key="model_term_override",
    )
    if len(model_terms) > 5:
        st.warning("Candidat non standard >5 termes; l’exception sera enregistrée et exportée.")
    lineage = []
    for term in model_terms:
        definition = next(
            (item for item in state.feature_recipe.features if item.name == term), None
        )
        lineage.extend(definition.inputs if definition else [term])
    counts = st.columns(2)
    counts[0].metric("Termes sélectionnés", len(model_terms))
    counts[1].metric("Sources brutes directes visibles", len(set(lineage)))
    # The proposed cutoff must not move when a later reading changes inclusion.
    all_times = pd.DatetimeIndex(artifacts.included_rows["period_start_utc"]).sort_values()
    timestamp_options = [item.to_pydatetime() for item in all_times]
    if int(artifacts.included_rows["included"].sum()) < 5:
        st.error("Pas assez de périodes incluses pour entraîner et valider un modèle.")
        return
    saved_split = saved_model.get("split", {})
    if not isinstance(saved_split, dict):
        saved_split = {}
    split_options = ["Une coupure", "Plages explicites"]
    saved_split_label = (
        "Plages explicites" if saved_split.get("kind") == "explicit_ranges" else "Une coupure"
    )
    split_kind = st.radio(
        "Séparation chronologique",
        split_options,
        index=_index(split_options, saved_split_label),
        horizontal=True,
        key="split_kind",
    )
    if split_kind == "Une coupure":
        saved_cutoff = pd.to_datetime(saved_split.get("cutoff_utc"), utc=True, errors="coerce")
        default_cutoff = timestamp_options[max(2, int(len(timestamp_options) * 0.75))]
        if not pd.isna(saved_cutoff):
            matching = next(
                (
                    item
                    for item in timestamp_options[1:]
                    if pd.Timestamp(item) == pd.Timestamp(saved_cutoff)
                ),
                None,
            )
            default_cutoff = matching or default_cutoff
        cutoff = st.select_slider(
            "Première période de validation UTC",
            options=timestamp_options[1:],
            value=default_cutoff,
            format_func=lambda value: value.isoformat(),
            key="split_cutoff",
        )
        split = ChronologicalSplit(kind="cutoff", cutoff_utc=cutoff)
    else:
        ranges = st.columns(4)
        saved_train_start = pd.to_datetime(
            saved_split.get("train_start_utc"), utc=True, errors="coerce"
        )
        saved_train_end = pd.to_datetime(
            saved_split.get("train_end_utc"), utc=True, errors="coerce"
        )
        saved_validation_start = pd.to_datetime(
            saved_split.get("validation_start_utc"), utc=True, errors="coerce"
        )
        saved_validation_end = pd.to_datetime(
            saved_split.get("validation_end_utc"), utc=True, errors="coerce"
        )

        def timestamp_index(options: list[object], value: object, default: int) -> int:
            if pd.isna(value):
                return default
            return next(
                (
                    index
                    for index, item in enumerate(options)
                    if pd.Timestamp(item) == pd.Timestamp(value)
                ),
                default,
            )

        train_start = ranges[0].selectbox(
            "Début entraînement",
            timestamp_options,
            index=timestamp_index(timestamp_options, saved_train_start, 0),
            key="train_start",
        )
        train_end = ranges[1].selectbox(
            "Fin entraînement",
            timestamp_options,
            index=timestamp_index(
                timestamp_options,
                saved_train_end,
                max(1, len(timestamp_options) // 2),
            ),
            key="train_end",
        )
        validation_start = ranges[2].selectbox(
            "Début validation",
            timestamp_options,
            index=timestamp_index(
                timestamp_options,
                saved_validation_start,
                max(2, len(timestamp_options) // 2),
            ),
            key="validation_start",
        )
        validation_end_options = [
            *timestamp_options[1:],
            artifacts.prepared_features["period_end_utc"].iloc[-1].to_pydatetime(),
        ]
        validation_end = ranges[3].selectbox(
            "Fin validation",
            validation_end_options,
            index=timestamp_index(
                validation_end_options,
                saved_validation_end,
                len(timestamp_options) - 1,
            ),
            key="validation_end",
        )
        if not (train_start < train_end <= validation_start < validation_end):
            st.error("Les plages doivent être ordonnées, non vides et sans chevauchement.")
            return
        split = ChronologicalSplit(
            kind="explicit_ranges",
            train_start_utc=train_start,
            train_end_utc=train_end,
            validation_start_utc=validation_start,
            validation_end_utc=validation_end,
        )
    issues = split_reference_issues(state.filter_recipe, split) if state.filter_recipe else []
    if issues:
        st.error(
            " ".join(issues)
            + " Dans Drapeaux, révisez la plage puis appliquez et enregistrez les filtres."
        )
    model_cols = st.columns(3)
    components = int(
        model_cols[0].number_input(
            "Composantes PLS",
            min_value=1,
            max_value=max(1, len(model_terms)),
            value=min(
                int(saved_model.get("pls_components", 2)),
                max(1, len(model_terms)),
            ),
            key="pls_components",
        )
    )
    reused = model_cols[1].checkbox(
        "Validation réutilisée pour choisir le modèle",
        value=bool(saved_model.get("validation_used_iteratively", False)),
        key="validation_reused",
    )
    suggested = available_name(
        f"OLS et PLS · {target_column}", (item.run_name for item in state.history)
    )
    refresh_name("candidate_name", suggested)
    run_name = model_cols[2].text_input("Nom du candidat", key="candidate_name")
    if reused:
        st.warning("Development validation used for tuning")
    if st.button(
        "Ajuster OLS + PLS et sauvegarder",
        key="fit_models_button",
        disabled=bool(issues),
        type="primary",
    ):

        def execute() -> None:
            if not model_terms:
                raise ValueError("sélectionnez au moins un terme X")
            if len(model_terms) > 5 and not override:
                raise ValueError("activez explicitement l'exception >5 termes")
            with st.spinner("Construction des lignes partagées et ajustement OLS/PLS…"):
                save_candidate(
                    root,
                    run_name=run_name.strip() or suggested,
                    target_column=target_column,
                    model_terms=model_terms,
                    split=split,
                    pls_components=components,
                    validation_used_iteratively=reused,
                    model_term_limit=max(5, len(model_terms)) if override else 5,
                )

        if _safe_action(execute):
            st.success("Candidat OLS + PLS sauvegardé dans l’historique append-only.")
            _queue_project_activation(root, workspace=ENERGY_RESULTS)
            st.rerun()
    if state.history:
        st.markdown("### Historique courant")
        st.dataframe(compare_saved_candidates(root), width="stretch")


def _render_warning(item: WorkbenchWarning) -> None:
    level = item.level
    message = f"**{item.title_fr}** — {item.message_fr}  \n_{item.provenance}_"
    if level == "error":
        st.error(message)
    elif level == "warning":
        st.warning(message)
    else:
        st.info(message)


def _results_workspace() -> None:
    root = _project_root()
    state = discover_project(root)
    st.title("Résultats et export")
    candidate_ids = list(dict.fromkeys(item.candidate_id for item in state.history))
    if not candidate_ids:
        st.info("Enregistrez un candidat dans **Modèles OLS et PLS** pour consulter ses résultats.")
        return
    names = {
        candidate_id: next(
            item.run_name for item in state.history if item.candidate_id == candidate_id
        )
        for candidate_id in candidate_ids
    }
    selected_for_comparison = st.multiselect(
        "Candidats à comparer sans réajustement",
        candidate_ids,
        default=candidate_ids,
        format_func=lambda candidate_id: names[candidate_id],
        key="history_comparison_selection",
    )
    st.dataframe(
        compare_saved_candidates(root, selected_for_comparison),
        width="stretch",
        hide_index=True,
    )
    candidate_id = st.selectbox(
        "Candidat détaillé",
        candidate_ids,
        format_func=lambda item: f"{names[item]} · {item}",
        key="selected_candidate",
    )
    try:
        candidate = load_saved_candidate(root, candidate_id)
        view = build_report_tables(candidate)
    except (PlantEnergyModelerError, OSError, ValueError, KeyError) as exc:
        st.error(
            "Ce candidat ne peut pas être ouvert parce qu'un artefact sauvegardé est absent "
            f"ou invalide : {exc}. Restaurez le dossier du candidat depuis une copie fiable, "
            "ou sélectionnez un autre candidat; aucun réajustement automatique n'a été lancé."
        )
        return
    configured_project_name = str(candidate.report_inputs.project.get("project_name", root.name))
    st.caption(
        f"Projet `{configured_project_name}` · dossier `{root.name}` · "
        f"candidat `{candidate.run_name}` · `{candidate.candidate_id}`"
    )
    status_cols = st.columns(2)
    {
        "error": status_cols[0].error,
        "warning": status_cols[0].warning,
        "success": status_cols[0].success,
        "info": status_cols[0].info,
    }[view.ols_level](view.ols_status_label)
    status_cols[1].warning(view.pls_status_label)
    for warning in view.warnings:
        _render_warning(warning)
    dataset_payload = candidate.manifest.get("dataset", {})
    lineage_payload = (
        dataset_payload.get("lineage", {}) if isinstance(dataset_payload, dict) else {}
    )
    validation_payload = candidate.manifest.get("validation_context", {})
    context_cols = st.columns(2)
    context_cols[0].info(
        str(
            lineage_payload.get("candidate_complexity_label", "Complexité indisponible")
            if isinstance(lineage_payload, dict)
            else "Complexité indisponible"
        )
    )
    context_cols[1].info(
        str(
            validation_payload.get("label", "Contexte de validation indisponible")
            if isinstance(validation_payload, dict)
            else "Contexte de validation indisponible"
        )
    )
    st.markdown("### Comparaison partagée")
    st.dataframe(view.comparison, width="stretch", hide_index=True)
    audit_cols = st.columns(3)
    audit_cols[0].metric("Lignes du modèle", int(view.model_rows["selected_for_model"].sum()))
    audit_cols[1].metric(
        "Entraînement", int((view.model_rows["split"].astype(str) == "train").sum())
    )
    audit_cols[2].metric(
        "Validation", int((view.model_rows["split"].astype(str) == "validation").sum())
    )
    st.markdown("### Réel, prédit et résidus")
    time_chart = view.predictions.set_index("period_start_utc")
    st.line_chart(time_chart[["actual", "ols_predicted", "pls_predicted"]], height=340)
    chart_cols = st.columns(2)
    chart_cols[0].markdown("**Prédit en fonction du réel**")
    chart_cols[0].scatter_chart(
        view.charts.prediction_scatter,
        x="actual",
        y=["ols_predicted", "pls_predicted"],
        color="split",
        height=320,
    )
    chart_cols[1].markdown("**Résidus dans le temps (réel − prédit)**")
    residual_pivot = view.charts.residual_time.pivot(
        index="period_start_utc", columns="method", values="residual_actual_minus_predicted"
    )
    chart_cols[1].line_chart(residual_pivot, height=320)
    from regression_review_view import render_regression_review

    render_regression_review(candidate)
    st.markdown("### Corrélations et PLS")
    scope = st.radio(
        "Population de la matrice de Pearson",
        list(view.correlations),
        format_func=view.correlation_labels.__getitem__,
        horizontal=True,
        key=f"correlation_population_{candidate.candidate_id}",
    )
    if scope == "pooled":
        st.warning("La matrice d’ensemble peut masquer un changement de régime.")
    st.caption(
        "Les cases vides correspondent à des corrélations indéfinies. Les rapports "
        "HTML et Excel présentent les trois populations séparément."
    )
    visual_cols = st.columns(2)
    visual_cols[0].markdown(f"**Pearson · {view.correlation_labels[scope]}**")
    visual_cols[0].vega_lite_chart(
        correlation_long_frame(view.correlations[scope]),
        {
            "mark": "rect",
            "encoding": {
                "x": {"field": "variable_x", "type": "nominal", "title": None},
                "y": {"field": "variable_y", "type": "nominal", "title": None},
                "color": {
                    "field": "correlation",
                    "type": "quantitative",
                    "scale": {"domain": [-1, 1], "scheme": "redblue"},
                },
                "tooltip": ["variable_x", "variable_y", "correlation"],
            },
        },
        width="stretch",
    )
    visual_cols[1].markdown("**VIP PLS (importance, pas une p-value)**")
    visual_cols[1].bar_chart(view.charts.vip.set_index("term")["vip"], height=320)
    with st.expander("Valeurs de la matrice affichée"):
        st.dataframe(view.correlations[scope], width="stretch")
    if not view.reference_limits.empty:
        with st.expander("Références des drapeaux avant filtrage"):
            st.dataframe(view.reference_limits, width="stretch", hide_index=True)
            st.caption("La valeur True indique une mesure utilisée pour le calcul du seuil.")
            st.dataframe(view.reference_membership, width="stretch", hide_index=True)
    from predictor_reduction_view import review_energy_predictors

    review_energy_predictors(view, candidate.candidate_id)
    component_values = sorted(view.charts.loadings["component"].astype(int).unique().tolist())
    selected_component = st.selectbox(
        "Composante PLS pour les chargements",
        component_values,
        key="loading_component",
    )
    loading = view.charts.loadings.loc[
        view.charts.loadings["component"].astype(int) == selected_component,
        ["term", "x_loading"],
    ].set_index("term")
    st.bar_chart(loading, height=300)
    score_columns = [item for item in view.charts.scores if item.startswith("component_")]
    if len(score_columns) >= 2:
        st.markdown("**Scores PLS — composantes 1 et 2**")
        st.scatter_chart(
            view.charts.scores,
            x=score_columns[0],
            y=score_columns[1],
            color="split",
            height=320,
        )
    tables = st.tabs(["OLS", "PLS", "Exclusions et lignes", "Configuration"])
    with tables[0]:
        st.markdown("**Coefficients, Student-t et intervalles à 95 %**")
        st.dataframe(view.ols_coefficients, width="stretch", hide_index=True)
        st.markdown("**Statistiques OLS — régression et prédiction clairement séparées**")
        st.dataframe(view.ols_statistics, width="stretch", hide_index=True)
        vif_col, checks_col = st.columns(2)
        vif_col.dataframe(view.ols_vif, width="stretch", hide_index=True)
        checks_col.dataframe(view.ols_checks, width="stretch", hide_index=True)
    with tables[1]:
        st.markdown(f"**{view.pls_status_label}**")
        st.dataframe(view.pls_terms, width="stretch", hide_index=True)
        st.dataframe(view.pls_scaling, width="stretch", hide_index=True)
        st.dataframe(view.pls_components, width="stretch", hide_index=True)
        st.dataframe(view.pls_scores, width="stretch", hide_index=True)
    with tables[2]:
        st.dataframe(view.exclusions, width="stretch", hide_index=True)
        st.dataframe(view.model_rows, width="stretch", hide_index=True)
    with tables[3]:
        st.dataframe(view.configuration, width="stretch", hide_index=True)
        st.dataframe(view.dataset_context, width="stretch", hide_index=True)
        st.dataframe(view.validation_context, width="stretch", hide_index=True)
        st.dataframe(view.quality, width="stretch", hide_index=True)
    with st.expander("Limites connues du prototype", expanded=False):
        for limitation in KNOWN_LIMITATIONS_FR:
            st.markdown(f"- {limitation}")
    st.markdown("### Exporter ce candidat sauvegardé")
    translator = english if language() == "en" else None
    html_bytes = render_html_report(candidate, view, translate=translator)
    xlsx_bytes = render_xlsx_report(candidate, view, translate=translator)
    downloads = st.columns(2)
    downloads[0].download_button(
        "Télécharger le rapport HTML autonome",
        data=html_bytes,
        file_name=f"plantmv-{candidate.candidate_id}.html",
        mime="text/html",
        key="download_html",
        width="stretch",
    )
    downloads[1].download_button(
        "Télécharger le classeur XLSX",
        data=xlsx_bytes,
        file_name=f"plantmv-{candidate.candidate_id}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key="download_xlsx",
        width="stretch",
    )


def _tutorial_workspace() -> None:
    # This Streamlit session belongs to the auxiliary window. Never activate the
    # configured normal project or resolve a project path supplied through its URL.
    directory_key = "_tutorial_directory"
    if directory_key not in st.session_state:
        st.session_state[directory_key] = TemporaryDirectory(
            prefix="plantmv-formation-", ignore_cleanup_errors=True
        )
    root = Path(st.session_state[directory_key].name)
    st.session_state["active_project_root"] = str(root)
    _activate_pending_project(preserve=(directory_key, "_tutorial_view", "tutorial_navigation"))
    view = st.session_state.get("_tutorial_view", "guide")
    if view == "atelier":
        with st.sidebar:
            st.header("Atelier de formation")
            st.caption("Les données et les résultats de cet atelier sont temporaires.")
            st.button(
                "Retour au tutoriel",
                on_click=lambda: st.session_state.update(_tutorial_view="guide"),
                width="stretch",
            )
        if "workspace_radio" not in st.session_state:
            st.session_state["workspace_radio"] = st.session_state.get(
                "_tutorial_destination", PROCESS_WORKSPACE
            )
        destination = st.sidebar.radio(
            "Espace de travail",
            [PROCESS_WORKSPACE, PREDICTION_WORKSPACE, MONITOR_WORKSPACE, ENERGY_WORKSPACE],
            key="workspace_radio",
        )
        st.session_state["_tutorial_destination"] = destination
        if destination == ENERGY_WORKSPACE:
            energy = st.sidebar.radio("Étape", ENERGY_STEPS, key="energy_step")
            _show_workspace(energy)
        else:
            _process_workspace(destination)
        return
    if "_tutorial_view" in st.session_state:
        st.sidebar.button(
            "Reprendre l’atelier",
            on_click=lambda: st.session_state.update(_tutorial_view="atelier"),
            width="stretch",
        )

    def start_exercise(source: Path | None, mode: str) -> None:
        from plant_energy_modeler.analysis_sheets import (
            create_sheet,
            list_sheets,
            open_sheet,
        )
        from plant_energy_modeler.sheet_layout import load_layout

        analysis = set_active_analysis(root, legacy_analysis(root).id)
        workspace = analysis.workspace_root(root)
        destination = (
            mode if mode in {PREDICTION_WORKSPACE, MONITOR_WORKSPACE} else PROCESS_WORKSPACE
        )
        if destination == PROCESS_WORKSPACE:
            kind = {
                "Séries temporelles": "grid",
                "Diagnostics ACP": "diagnostics",
            }[mode]
            sheets = list_sheets(workspace)
            dest = next(
                (s for s in sheets if s.kind == kind and load_layout(workspace, s.id) is None), None
            )
            if dest:
                open_sheet(workspace, dest.id)
            else:
                names = {s.name.casefold() for s in sheets}
                name = base = f"Atelier · {mode}"
                suffix = 2
                while name.casefold() in names:
                    name = f"{base} ({suffix})"
                    suffix += 1
                create_sheet(workspace, name, kind)
        st.session_state["_tutorial_view"] = "atelier"
        _queue_project_activation(root, source_path=source, workspace=destination)
        st.rerun()

    render_training(root, data_directory(), start_exercise)


def main() -> None:
    language_selector()
    if st.query_params.get("vue") == TUTORIAL_ROUTE:
        _tutorial_workspace()
        return
    _initialize_project_session()
    workspace = _sidebar()
    activation_error = st.session_state.get(_PROJECT_ACTIVATION_ERROR)
    if activation_error is not None:
        st.error(str(activation_error))
    if workspace is None:
        st.title("Projets")
        st.write(
            "Dans la barre latérale, choisissez **Nouveau** pour créer un projet "
            "ou **Ouvrir** pour reprendre un projet existant."
        )
        return
    _show_workspace(workspace)


def _show_workspace(workspace: str) -> None:
    if workspace == ENERGY_DATA:
        _data_workspace()
    elif workspace == ENERGY_MODELS:
        _model_workspace()
    elif workspace == ENERGY_RESULTS:
        _results_workspace()
    elif workspace == ENERGY_FROZEN:
        from frozen_energy_view import render_frozen_energy

        render_frozen_energy(_project_root())
    else:
        _process_workspace(workspace)


if __name__ == "__main__":
    main()
