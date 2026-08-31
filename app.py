# ruff: noqa: RUF001
"""French-first Streamlit presentation for the PlantMV P0 workbench."""

from __future__ import annotations

import hashlib
import os
from datetime import time
from pathlib import Path

import pandas as pd
import streamlit as st

from plant_energy_modeler import __version__
from plant_energy_modeler.config import (
    CsvOptions,
    Frequency,
    ProcessAggregation,
    QualityPolicy,
    TargetConfig,
    TimeConfig,
)
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.model_config import ChronologicalSplit
from plant_energy_modeler.recipes import (
    FeatureDefinition,
    FilterDefinition,
    OutlierFlagDefinition,
)
from plant_energy_modeler.reporting import (
    KNOWN_LIMITATIONS_FR,
    WorkbenchWarning,
    build_report_tables,
    render_html_report,
    render_xlsx_report,
)
from plant_energy_modeler.workbench import (
    ProjectLayout,
    build_preparation_recipe,
    compare_saved_candidates,
    discover_project,
    inspect_source,
    load_feature_artifacts,
    load_prepared_table,
    load_saved_candidate,
    run_features_and_filters,
    run_preparation,
    run_sanitized_walkthrough,
    save_candidate,
    save_source_snapshot,
)

st.set_page_config(
    page_title="PlantMV — Atelier de modélisation énergétique",
    page_icon="⚡",
    layout="wide",
)

st.markdown(
    """
<style>
[data-testid="stMetric"] {border:1px solid #d9e5e2; border-radius:10px; padding:12px;}
.plantmv-stage {font-size:.85rem; letter-spacing:.04em; text-transform:uppercase; color:#0b6e75;}
.plantmv-note {border-left:4px solid #0b6e75; background:#eef8f6; padding:.8rem 1rem;}
</style>
""",
    unsafe_allow_html=True,
)


WORKSPACES = (
    "1 · Données et préparation",
    "2 · Modèles",
    "3 · Résultats et export",
)

_PENDING_PROJECT_ROOT = "_pending_project_root"
_PENDING_SOURCE_PATH = "_pending_source_path"
_PENDING_WORKSPACE = "_pending_workspace"
_PROJECT_ACTIVATION_ERROR = "_project_activation_error"
_GLOBAL_SESSION_KEYS = {
    "project_path_input",
    "workspace_radio",
    _PENDING_PROJECT_ROOT,
    _PENDING_SOURCE_PATH,
    _PENDING_WORKSPACE,
    _PROJECT_ACTIVATION_ERROR,
}


def _default_project_path() -> str:
    return os.environ.get("PLANTMV_PROJECT_PATH", "projects/prototype-demo")


def _project_root() -> Path:
    active = st.session_state.get("active_project_root")
    configured = active or st.session_state.get("project_path_input", _default_project_path())
    return Path(str(configured)).expanduser().resolve()


def _reset_recipe_state(root: Path) -> None:
    state = discover_project(root)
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

    st.session_state[_PENDING_PROJECT_ROOT] = str(root.resolve())
    if source_path is not None:
        st.session_state[_PENDING_SOURCE_PATH] = str(source_path.resolve())
    if workspace is not None:
        st.session_state[_PENDING_WORKSPACE] = workspace


def _activate_pending_project() -> None:
    """Clear project-scoped state, then hydrate one project before widgets exist."""

    pending = st.session_state.get(_PENDING_PROJECT_ROOT)
    if pending is None:
        return
    source_path = st.session_state.get(_PENDING_SOURCE_PATH)
    workspace = st.session_state.get(_PENDING_WORKSPACE)
    root = Path(str(pending)).resolve()
    for key in list(st.session_state):
        if key not in _GLOBAL_SESSION_KEYS:
            del st.session_state[key]
    st.session_state.pop(_PENDING_PROJECT_ROOT, None)
    st.session_state.pop(_PENDING_SOURCE_PATH, None)
    st.session_state.pop(_PENDING_WORKSPACE, None)
    st.session_state["project_path_input"] = str(root)
    st.session_state["active_project_root"] = str(root)
    st.session_state.pop(_PROJECT_ACTIVATION_ERROR, None)
    try:
        _reset_recipe_state(root)
        state = discover_project(root)
    except (PlantEnergyModelerError, OSError, ValueError, KeyError) as exc:
        st.session_state.pop("active_project_root", None)
        st.session_state[_PROJECT_ACTIVATION_ERROR] = (
            f"Impossible d'ouvrir {root / 'project.json'} : {exc}. Le fichier n'a pas été "
            "modifié. Réparez project.json ou choisissez un autre dossier puis utilisez Ouvrir."
        )
        return
    if state.preparation_recipe is not None:
        st.session_state["source_path"] = str(state.preparation_recipe.data.path)
    elif source_path is not None:
        st.session_state["source_path"] = str(source_path)
    if workspace is not None:
        st.session_state["workspace_radio"] = workspace


def _initialize_project_session() -> None:
    _activate_pending_project()
    if "active_project_root" in st.session_state:
        return
    configured = (
        Path(str(st.session_state.get("project_path_input", _default_project_path())))
        .expanduser()
        .resolve()
    )
    if (configured / "project.json").is_file():
        _queue_project_activation(configured)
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


def _sidebar() -> str:
    with st.sidebar:
        st.markdown("## PlantMV")
        st.caption(f"Prototype local {__version__} · P0 terminé à Feature 004")
        st.session_state.setdefault("project_path_input", _default_project_path())
        st.text_input(
            "Dossier du projet",
            key="project_path_input",
            help="Les données et artefacts restent dans ce dossier local ignoré par Git.",
        )
        create_col, open_col = st.columns(2)
        if create_col.button("Nouveau", key="create_project_button", width="stretch"):
            root = Path(st.session_state.project_path_input).expanduser().resolve()

            def create() -> None:
                ProjectLayout.at(root).ensure()
                _queue_project_activation(root)

            if _safe_action(create):
                st.success("Dossier créé. Importez ensuite un fichier source.")
                st.rerun()
        if open_col.button("Ouvrir", key="open_project_button", width="stretch"):
            root = Path(st.session_state.project_path_input).expanduser().resolve()

            def open_project() -> None:
                state = discover_project(root)
                if state.preparation_recipe is None:
                    raise ValueError("project.json est absent dans ce dossier")
                _queue_project_activation(root)

            if _safe_action(open_project):
                st.rerun()
        if st.button(
            "▶ Exécuter l’exemple assaini",
            key="sample_workflow_button",
            type="primary",
            width="stretch",
            help="Crée les données synthétiques, applique les recettes et sauvegarde un candidat.",
        ):
            root = Path(st.session_state.project_path_input).expanduser().resolve()

            def sample() -> None:
                with st.spinner("Parcours complet : énergie → filtres → OLS/PLS → rapports…"):
                    run_sanitized_walkthrough(root)
                _queue_project_activation(root, workspace=WORKSPACES[2])

            if _safe_action(sample):
                st.success("Exemple terminé et sauvegardé.")
                st.rerun()
        workspace = st.radio(
            "Espace de travail",
            WORKSPACES,
            key="workspace_radio",
        )
        root = _project_root()
        try:
            state = discover_project(root)
            st.divider()
            st.caption(f"Projet actif : `{root}`")
            st.markdown(
                f"- Préparation : {'prête' if state.preparation_recipe else 'non préparée'}\n"
                f"- Variables/filtres : {'prêts' if state.feature_recipe else 'non préparés'}\n"
                f"- Candidats : **{len({item.candidate_id for item in state.history})}**"
            )
        except (PlantEnergyModelerError, OSError, ValueError):
            pass
        with st.expander("Aide rapide", expanded=False):
            st.markdown(
                """
**MW et MWh.** Le MW est une puissance instantanée ou moyenne; le MWh est une énergie intégrée
pendant une durée. PlantMV exige la sémantique de la source avant toute conversion.

**Décalage.** Un retard positif aligne une valeur d’une période antérieure sur la période cible
courante; il ne regarde jamais vers le futur.

**VIF.** Il signale la multicolinéarité OLS. Les bandes <5, 5–10 et >10 sont seulement des
heuristiques de l’application.

**VIP.** Il décrit l’importance d’une variable dans PLS. Il ne remplace ni un t ni une p-value.

**Validation.** La séparation est chronologique : les observations plus tardives ne servent pas à
estimer les coefficients. Une validation réutilisée pour choisir le modèle doit être déclarée.
"""
            )
    return workspace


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


def _render_preparation_form(root: Path, source_path: Path) -> None:
    existing = discover_project(root).preparation_recipe
    source_format = source_path.suffix.lower()
    st.markdown("### 1.2 Mapper et préparer")
    if source_format == ".csv":
        saved_csv = existing.data.csv_options if existing is not None else None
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
    initial_preview = inspect_source(source_path, csv_options=csv_options)
    sheet = None
    if source_format == ".xlsx":
        sheet_options = list(initial_preview.sheet_names)
        sheet = st.selectbox(
            "Feuille XLSX",
            sheet_options,
            index=_index(sheet_options, existing.data.sheet if existing is not None else None),
            key="source_sheet",
        )
    preview = inspect_source(source_path, sheet=sheet, csv_options=csv_options)
    st.caption(
        f"{preview.total_row_count:,} lignes · {len(preview.columns)} colonnes · aperçu de "
        f"{len(preview.sample)} lignes"
    )
    st.dataframe(preview.sample, width="stretch", height=240)
    columns = list(preview.columns)
    default_timestamp = existing.data.timestamp_column if existing else None
    default_target = existing.data.target_column if existing else None
    mapping = st.columns(2)
    timestamp_column = mapping[0].selectbox(
        "Colonne temps",
        columns,
        index=_index(columns, default_timestamp),
        key="timestamp_column",
    )
    target_column = mapping[1].selectbox(
        "Colonne cible",
        columns,
        index=_index(columns, default_target, min(1, len(columns) - 1)),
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
            value=(saved_aggregation.unit_label or "") if saved_aggregation is not None else "",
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
    feature_name = st.text_input("Nom stable", key="new_feature_name")
    unit_label = st.text_input("Étiquette d’unité", value="sans unité", key="new_feature_unit")
    rationale = st.text_area("Raison procédé (obligatoire)", key="new_feature_rationale", height=80)
    known = [*available_columns, *[str(item.get("name")) for item in definitions]]
    payload: dict[str, object] = {
        "name": feature_name,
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
            st.rerun()


def _add_flag_builder(available_columns: list[str]) -> None:
    flags: list[dict[str, object]] = st.session_state.setdefault("flag_definitions", [])
    st.markdown("#### Drapeau d’anomalie — aperçu seulement")
    flag_cols = st.columns(3)
    name = flag_cols[0].text_input("Nom du drapeau", key="new_flag_name")
    column = flag_cols[1].selectbox("Variable", available_columns, key="new_flag_column")
    method_label = flag_cols[2].selectbox(
        "Méthode", ["IQR", "Écart-type échantillon"], key="new_flag_method"
    )
    multiplier = st.number_input(
        "Multiplicateur",
        min_value=0.01,
        value=1.5 if method_label == "IQR" else 3.0,
        key="new_flag_multiplier",
    )
    tail = st.selectbox("Côté", ["both", "lower", "upper"], key="new_flag_tail")
    rationale = st.text_area("Raison du repérage", key="new_flag_rationale", height=70)
    if st.button("Ajouter le drapeau", key="add_flag_button"):

        def add() -> None:
            definition = OutlierFlagDefinition(
                name=name,
                column=column,
                method="iqr" if method_label == "IQR" else "standard_deviation",
                multiplier=float(multiplier),
                tail=tail,
                rationale=rationale,
                order=len(flags),
            )
            flags.append(definition.model_dump(mode="json"))

        if _safe_action(add):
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
    name = st.text_input("Nom du filtre", key="new_filter_name")
    reason = st.text_area("Raison de l’exclusion (obligatoire)", key="new_filter_reason", height=70)
    active = st.checkbox("Actif", value=True, key="new_filter_active")
    payload: dict[str, object] = {
        "name": name,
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
    draft_flag_names = {
        str(item.get("name")) for item in st.session_state.get("flag_definitions", [])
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
        _add_flag_builder(all_columns)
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
            _reset_recipe_state(root)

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


def _data_workspace() -> None:
    root = _project_root()
    st.markdown('<div class="plantmv-stage">Espace 1 sur 3</div>', unsafe_allow_html=True)
    st.title("Données et préparation")
    st.markdown(
        '<div class="plantmv-note">Déclarez d’abord ce que représente la cible. Le prototype ne '
        "confond jamais MW et MWh et utilise les durées réelles, y compris les jours de 23 ou 25 "
        "heures.</div>",
        unsafe_allow_html=True,
    )
    st.markdown("### 1.1 Importer une source")
    upload = st.file_uploader(
        "CSV, XLSX ou Parquet",
        type=["csv", "xlsx", "parquet"],
        key="source_upload",
    )
    if upload is not None and st.button("Enregistrer la copie locale", key="save_source_button"):

        def save() -> None:
            source = save_source_snapshot(root, upload.name, upload.getvalue())
            _queue_project_activation(root, source_path=source)

        if _safe_action(save):
            st.success("Source copiée dans le projet; elle sera disponible à la réouverture.")
            st.rerun()
    state = discover_project(root)
    source_path: Path | None = None
    if state.preparation_recipe is not None:
        source_path = state.preparation_recipe.data.path
    elif st.session_state.get("source_path"):
        source_path = Path(st.session_state.source_path)
    if source_path is None:
        st.info(
            "Créez un projet et importez une source, ou exécutez l’exemple assaini "
            "dans la barre latérale."
        )
        return
    st.caption(f"Source active : `{source_path}`")
    try:
        _render_preparation_form(root, source_path)
    except (PlantEnergyModelerError, OSError, ValueError, KeyError) as exc:
        st.error(
            "Impossible de lire ou mapper la source. Les choix sont conservés; "
            f"corrigez le fichier ou les options d'import : {exc}"
        )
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


def _model_workspace() -> None:
    root = _project_root()
    state = discover_project(root)
    st.markdown('<div class="plantmv-stage">Espace 2 sur 3</div>', unsafe_allow_html=True)
    st.title("Modèles OLS et PLS")
    st.caption(
        "Un seul jeu de lignes complètes et une seule séparation chronologique alimentent les deux "
        "méthodes. Le candidat sauvegardé contient toujours la paire OLS + PLS."
    )
    if state.feature_recipe is None:
        st.info("Appliquez d’abord les variables et filtres dans l’espace 1.")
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
    included_times = pd.DatetimeIndex(
        artifacts.included_rows.loc[artifacts.included_rows["included"], "period_start_utc"]
    )
    timestamp_options = [item.to_pydatetime() for item in included_times]
    if len(timestamp_options) < 5:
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
        split = ChronologicalSplit(
            kind="explicit_ranges",
            train_start_utc=train_start,
            train_end_utc=train_end,
            validation_start_utc=validation_start,
            validation_end_utc=validation_end,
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
    run_name = model_cols[2].text_input("Nom du candidat", key="candidate_name")
    if reused:
        st.warning("Development validation used for tuning")
    if st.button(
        "Ajuster OLS + PLS et sauvegarder",
        key="fit_models_button",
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
                    run_name=run_name,
                    target_column=target_column,
                    model_terms=model_terms,
                    split=split,
                    pls_components=components,
                    validation_used_iteratively=reused,
                    model_term_limit=max(5, len(model_terms)) if override else 5,
                )

        if _safe_action(execute):
            st.success("Candidat OLS + PLS sauvegardé dans l’historique append-only.")
            _queue_project_activation(root, workspace=WORKSPACES[2])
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
    st.markdown('<div class="plantmv-stage">Espace 3 sur 3</div>', unsafe_allow_html=True)
    st.title("Résultats et export")
    candidate_ids = list(dict.fromkeys(item.candidate_id for item in state.history))
    if not candidate_ids:
        st.info("Sauvegardez un candidat dans l’espace 2 ou exécutez l’exemple assaini.")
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
    status_cols[0].success(view.ols_status_label)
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
    st.markdown("### Corrélations et PLS")
    visual_cols = st.columns(2)
    visual_cols[0].markdown("**Matrice de corrélation — lignes partagées sélectionnées**")
    visual_cols[0].vega_lite_chart(
        view.charts.correlation_long,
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
    html_bytes = render_html_report(candidate, view)
    xlsx_bytes = render_xlsx_report(candidate, view)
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


def main() -> None:
    _initialize_project_session()
    workspace = _sidebar()
    activation_error = st.session_state.get(_PROJECT_ACTIVATION_ERROR)
    if activation_error is not None:
        st.error(str(activation_error))
        st.info("Le projet reste fermé; aucune préparation ni modélisation n'a été lancée.")
        return
    if workspace == WORKSPACES[0]:
        _data_workspace()
    elif workspace == WORKSPACES[1]:
        _model_workspace()
    else:
        _results_workspace()


if __name__ == "__main__":
    main()
