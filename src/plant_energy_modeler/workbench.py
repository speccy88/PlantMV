"""UI-independent application services for the local Feature 004 workbench."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import Field, field_validator

from plant_energy_modeler import __version__
from plant_energy_modeler.config import (
    SCHEMA_VERSION,
    AggregationConfig,
    CsvOptions,
    DataSourceConfig,
    Frequency,
    LastIntervalPolicy,
    PreparationRecipe,
    ProcessAggregation,
    ProcessOperation,
    QualityPolicy,
    QuantityKind,
    SourceFormat,
    SourceUnit,
    StrictModel,
    TargetConfig,
    TimeConfig,
    TimestampRole,
    load_recipe,
)
from plant_energy_modeler.errors import ConfigurationError, PersistenceError
from plant_energy_modeler.exploration import ObservationGroups
from plant_energy_modeler.ingestion import SourcePreview, preview_source
from plant_energy_modeler.metrics import ComparisonRow, ModelMethod
from plant_energy_modeler.model_config import ChronologicalSplit, ModelRunRecipe, SplitKind
from plant_energy_modeler.modeling import build_lineage
from plant_energy_modeler.project import (
    FEATURE_RECIPE_FILENAME,
    FILTER_RECIPE_FILENAME,
    INCLUDED_ROWS_FILENAME,
    MODEL_ROWS_FILENAME,
    MODEL_RUN_FILENAME,
    PLS_COMPONENTS_FILENAME,
    PLS_SCORES_FILENAME,
    PLS_TERMS_FILENAME,
    PREDICTIONS_FILENAME,
    PREPARED_FEATURES_FILENAME,
    PREPARED_FILENAME,
    QUALITY_FILENAME,
    RESIDUALS_FILENAME,
    FeaturePipelineRun,
    ModelPipelineRun,
    PreparationRun,
    prepare,
    run_feature_pipeline,
    run_model_pipeline,
    source_fingerprint,
)
from plant_energy_modeler.recipes import (
    FeatureDefinition,
    FeatureOperation,
    FeatureSetRecipe,
    FilterDefinition,
    FilterOperation,
    FilterSetRecipe,
    OutlierFlagDefinition,
    OutlierMethod,
    OutlierTail,
    ReferencePopulation,
    ReferencePopulationKind,
    load_feature_recipe,
    load_filter_recipe,
)

PROJECT_FILENAME = "project.json"
HISTORY_FILENAME = "history.jsonl"
SUPPORTED_UPLOAD_SUFFIXES = {".csv", ".xlsx", ".parquet"}
PLS_STATUS = "PLS candidate — Hydro-Québec method review required"
CANDIDATE_REPORT_INPUTS_DIRECTORY = "report_inputs"
REPORT_PROJECT_FILENAME = PROJECT_FILENAME
REPORT_QUALITY_FILENAME = QUALITY_FILENAME
REPORT_FEATURE_RECIPE_FILENAME = FEATURE_RECIPE_FILENAME
REPORT_FILTER_RECIPE_FILENAME = FILTER_RECIPE_FILENAME
REPORT_PREPARED_FEATURES_FILENAME = PREPARED_FEATURES_FILENAME
REPORT_INCLUDED_ROWS_FILENAME = INCLUDED_ROWS_FILENAME


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _nonblank(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError("value must not be blank")
    return stripped


@dataclass(frozen=True)
class ProjectLayout:
    """The deliberately small, inspectable P0 project directory layout."""

    root: Path
    project_json: Path
    source: Path
    prepared: Path
    features: Path
    runs: Path
    reports: Path
    history: Path

    @classmethod
    def at(cls, root: Path) -> ProjectLayout:
        resolved = root.expanduser().resolve()
        runs = resolved / "runs"
        return cls(
            root=resolved,
            project_json=resolved / PROJECT_FILENAME,
            source=resolved / "source",
            prepared=resolved / "prepared",
            features=resolved / "features",
            runs=runs,
            reports=resolved / "reports",
            history=runs / HISTORY_FILENAME,
        )

    def ensure(self) -> None:
        for directory in (
            self.root,
            self.source,
            self.prepared,
            self.features,
            self.runs,
            self.reports,
        ):
            directory.mkdir(parents=True, exist_ok=True)


class CandidateHistoryEntry(StrictModel):
    """One append-only, method-specific summary for a saved paired candidate."""

    schema_version: str = SCHEMA_VERSION
    artifact_kind: Literal["candidate_history_entry"] = "candidate_history_entry"
    candidate_id: str = Field(min_length=1)
    run_name: str = Field(min_length=1)
    created_at: datetime
    application_version: str = __version__
    method: ModelMethod
    relative_directory: Path
    target_column: str = Field(min_length=1)
    model_terms: list[str] = Field(min_length=1)
    split: ChronologicalSplit
    comparison: list[ComparisonRow] = Field(min_length=2, max_length=2)
    status_label: str = Field(min_length=1)

    @field_validator("candidate_id", "run_name", "target_column", "status_label")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator("created_at")
    @classmethod
    def created_at_must_be_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must include a UTC offset")
        return value


@dataclass(frozen=True)
class CandidateReportInputs:
    """Immutable candidate-local inputs used by every saved report view."""

    directory: Path
    project: dict[str, Any]
    quality: dict[str, Any]
    feature_manifest: dict[str, Any]
    filter_manifest: dict[str, Any]
    prepared_features: pd.DataFrame
    included_rows: pd.DataFrame


@dataclass(frozen=True)
class SavedCandidate:
    """A read-only saved run; loading this type never refits a model."""

    project_root: Path
    candidate_id: str
    run_name: str
    directory: Path
    history: tuple[CandidateHistoryEntry, ...]
    manifest: dict[str, Any]
    model_rows: pd.DataFrame
    predictions: pd.DataFrame
    residuals: pd.DataFrame
    pls_terms: pd.DataFrame
    pls_scores: pd.DataFrame
    pls_components: pd.DataFrame
    report_inputs: CandidateReportInputs


@dataclass(frozen=True)
class ProjectState:
    layout: ProjectLayout
    preparation_recipe: PreparationRecipe | None
    feature_recipe: FeatureSetRecipe | None
    filter_recipe: FilterSetRecipe | None
    quality: dict[str, Any] | None
    history: tuple[CandidateHistoryEntry, ...]


@dataclass(frozen=True)
class FeatureArtifactView:
    prepared_features: pd.DataFrame
    included_rows: pd.DataFrame
    feature_manifest: dict[str, Any]
    filter_manifest: dict[str, Any]


@dataclass(frozen=True)
class SanitizedWalkthrough:
    layout: ProjectLayout
    preparation: PreparationRun
    features: FeaturePipelineRun
    model: ModelPipelineRun
    candidate: SavedCandidate


def _json_bytes(payload: object) -> bytes:
    try:
        return (
            json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
                default=str,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise PersistenceError(f"Could not serialize workbench JSON: {exc}") from exc


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{path.name}-", dir=path.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    except OSError as exc:
        raise PersistenceError(f"Could not write {path}: {exc}") from exc


def _safe_source_name(original_name: str, content: bytes) -> str:
    basename = Path(original_name).name.strip()
    suffix = Path(basename).suffix.lower()
    if not basename or suffix not in SUPPORTED_UPLOAD_SUFFIXES:
        raise ConfigurationError(
            "Le fichier doit être un CSV, XLSX ou Parquet avec une extension reconnue."
        )
    ascii_stem = (
        unicodedata.normalize("NFKD", Path(basename).stem).encode("ascii", "ignore").decode("ascii")
    )
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", ascii_stem).strip("-.") or "source"
    digest = hashlib.sha256(content).hexdigest()[:12]
    return f"{stem}-{digest}{suffix}"


def save_source_snapshot(project_root: Path, original_name: str, content: bytes) -> Path:
    """Persist upload bytes under the ignored project directory before core ingestion."""

    if not content:
        raise ConfigurationError("Le fichier téléversé est vide.")
    layout = ProjectLayout.at(project_root)
    layout.ensure()
    destination = layout.source / _safe_source_name(original_name, content)
    if destination.exists():
        try:
            if destination.read_bytes() == content:
                return destination
        except OSError as exc:
            raise PersistenceError(
                f"Could not verify existing source {destination}: {exc}"
            ) from exc
        raise PersistenceError(
            f"Refusing to replace an existing source snapshot with different bytes: {destination}"
        )
    _atomic_write(destination, content)
    return destination


def list_source_snapshots(project_root: Path) -> list[Path]:
    source_dir = ProjectLayout.at(project_root).source
    return sorted(
        path
        for path in source_dir.glob("*")
        if path.suffix.lower() in SUPPORTED_UPLOAD_SUFFIXES and path.is_file()
    )


def observation_source_key(path: Path, sheet: str | None, csv_options: CsvOptions | None) -> str:
    """Identify an immutable sequence of rows independently of its display settings."""

    options = (csv_options or CsvOptions()) if path.suffix.lower() == ".csv" else None
    identity = {
        "sha256": source_fingerprint(path)["sha256"],
        "sheet": sheet,
        "csv_options": options.model_dump(mode="json") if options else None,
    }
    return hashlib.sha256(_json_bytes(identity)).hexdigest()


def _observation_groups_path(project_root: Path, source_key: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{64}", source_key):
        raise ConfigurationError("Identifiant de source invalide.")
    return ProjectLayout.at(project_root).root / "exploration" / f"{source_key}.json"


def load_observation_groups(project_root: Path, source_key: str) -> ObservationGroups:
    path = _observation_groups_path(project_root, source_key)
    try:
        return ObservationGroups.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return ObservationGroups()
    except (OSError, ValueError) as exc:
        raise PersistenceError(f"Impossible de lire les groupes ({path}). {exc}") from exc


def save_observation_groups(project_root: Path, source_key: str, groups: ObservationGroups) -> None:
    _atomic_write(
        _observation_groups_path(project_root, source_key),
        _json_bytes(groups.model_dump(mode="json")),
    )


def update_observation_groups(
    project_root: Path, source_key: str, change: Callable[[ObservationGroups], ObservationGroups]
) -> ObservationGroups:
    """Apply a change to the latest groups, preparation steps and notes in one transaction."""
    from plant_energy_modeler.analysis_catalog import analysis_write_lock

    directory = _observation_groups_path(project_root, source_key).parent
    with analysis_write_lock(directory):
        current = load_observation_groups(project_root, source_key)
        updated = change(current)
        if updated != current:
            save_observation_groups(project_root, source_key, updated)
        return updated


def source_format_from_path(path: Path) -> SourceFormat:
    mapping = {
        ".csv": SourceFormat.CSV,
        ".xlsx": SourceFormat.XLSX,
        ".parquet": SourceFormat.PARQUET,
    }
    try:
        return mapping[path.suffix.lower()]
    except KeyError as exc:
        raise ConfigurationError(f"Unsupported source extension: {path.suffix}") from exc


def inspect_source(
    path: Path,
    *,
    sheet: str | None = None,
    csv_options: CsvOptions | None = None,
    row_limit: int = 50,
) -> SourcePreview:
    """Return the public ingestion preview before timestamp/target mapping exists."""

    return preview_source(
        path,
        source_format_from_path(path),
        sheet=sheet,
        csv_options=csv_options,
        row_limit=row_limit,
    )


def build_preparation_recipe(
    *,
    project_name: str,
    description: str | None,
    source_path: Path,
    sheet: str | None,
    csv_options: CsvOptions | None,
    timestamp_column: str,
    target_column: str,
    process_aggregations: list[ProcessAggregation],
    time: TimeConfig,
    target: TargetConfig,
    frequency: Frequency,
    completeness_threshold: float,
    quality: QualityPolicy,
) -> PreparationRecipe:
    """Build the strict Feature 001 recipe selected by the workbench."""

    process_columns = [item.column for item in process_aggregations]
    return PreparationRecipe(
        project_name=project_name,
        description=description,
        created_at=_utc_now(),
        application_version=__version__,
        data=DataSourceConfig(
            path=source_path,
            format=source_format_from_path(source_path),
            sheet=sheet,
            csv_options=csv_options,
            timestamp_column=timestamp_column,
            target_column=target_column,
            process_columns=process_columns,
        ),
        time=time,
        target=target,
        aggregation=AggregationConfig(
            frequency=frequency,
            process_columns=process_aggregations,
            completeness_threshold=completeness_threshold,
        ),
        quality=quality,
    )


def _recipe_for_storage(recipe: PreparationRecipe, root: Path) -> PreparationRecipe:
    source = recipe.data.path.resolve()
    from plant_energy_modeler.dataset_library import library_reference

    reference = library_reference(source)
    if reference:
        return recipe.model_copy(
            update={"data": recipe.data.model_copy(update={"path": Path(reference)})}
        )
    try:
        stored_source = source.relative_to(root.resolve())
    except ValueError:
        stored_source = source
    return recipe.model_copy(
        update={"data": recipe.data.model_copy(update={"path": stored_source})}
    )


def save_project_recipe(project_root: Path, recipe: PreparationRecipe) -> Path:
    """Write the established schema-v0.1 project JSON without changing its contract."""

    layout = ProjectLayout.at(project_root)
    layout.ensure()
    stored = _recipe_for_storage(recipe, layout.root)
    payload = stored.model_dump(mode="json")
    payload["data"]["path"] = stored.data.path.as_posix()
    _atomic_write(layout.project_json, _json_bytes(payload))
    return layout.project_json


def run_preparation(project_root: Path, recipe: PreparationRecipe) -> PreparationRun:
    """Save effective project configuration, then call the accepted Feature 001 core."""

    layout = ProjectLayout.at(project_root)
    save_project_recipe(layout.root, recipe)
    persisted = load_recipe(layout.project_json)
    return prepare(persisted, layout.prepared)


def run_features_and_filters(
    project_root: Path,
    features: list[FeatureDefinition],
    flags: list[OutlierFlagDefinition],
    filters: list[FilterDefinition],
) -> FeaturePipelineRun:
    """Call Feature 002 with explicit engineer-selected structured recipes."""

    layout = ProjectLayout.at(project_root)
    recipe = load_recipe(layout.project_json)
    prepared_path = layout.prepared / PREPARED_FILENAME
    if not prepared_path.is_file():
        raise PersistenceError("Préparez les données avant de créer des variables ou des filtres.")
    feature_recipe = FeatureSetRecipe(
        project_name=recipe.project_name,
        created_at=_utc_now(),
        application_version=__version__,
        prepared_data_path=prepared_path,
        prepared_frequency=recipe.aggregation.frequency,
        features=features,
    )
    filter_recipe = FilterSetRecipe(
        project_name=recipe.project_name,
        created_at=_utc_now(),
        application_version=__version__,
        flags=flags,
        filters=filters,
    )
    return run_feature_pipeline(feature_recipe, filter_recipe, layout.features)


def load_history(project_root: Path) -> tuple[CandidateHistoryEntry, ...]:
    layout = ProjectLayout.at(project_root)
    if not layout.history.exists():
        return ()
    try:
        lines = layout.history.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise PersistenceError(f"Could not read candidate history {layout.history}: {exc}") from exc
    entries: list[CandidateHistoryEntry] = []
    for line_number, line in enumerate(lines, 1):
        try:
            if not line.strip():
                continue
            payload = json.loads(line)
            entries.append(CandidateHistoryEntry.model_validate(payload))
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            raise PersistenceError(
                f"Historique invalide {layout.history}; ligne {line_number}: {exc}"
            ) from exc
    return tuple(entries)


def _slug(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "-", normalized.casefold()).strip("-") or "candidate"


def _append_history(path: Path, entries: list[CandidateHistoryEntry]) -> None:
    try:
        payload = b"".join(
            (
                json.dumps(
                    entry.model_dump(mode="json"),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            ).encode("utf-8")
            for entry in entries
        )
    except (TypeError, ValueError) as exc:
        raise PersistenceError(f"Could not serialize candidate history: {exc}") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("ab") as history:
            history.write(payload)
            history.flush()
            os.fsync(history.fileno())
    except OSError as exc:
        raise PersistenceError(f"Could not append candidate history {path}: {exc}") from exc


def _save_candidate_report_inputs(layout: ProjectLayout, candidate_directory: Path) -> None:
    """Freeze report inputs beside a candidate before making it visible in history."""

    snapshot = candidate_directory / CANDIDATE_REPORT_INPUTS_DIRECTORY
    if snapshot.exists():
        raise PersistenceError(f"Refusing to overwrite candidate report inputs {snapshot}")
    sources = {
        REPORT_PROJECT_FILENAME: layout.project_json,
        REPORT_QUALITY_FILENAME: layout.prepared / QUALITY_FILENAME,
        REPORT_FEATURE_RECIPE_FILENAME: layout.features / FEATURE_RECIPE_FILENAME,
        REPORT_FILTER_RECIPE_FILENAME: layout.features / FILTER_RECIPE_FILENAME,
        REPORT_PREPARED_FEATURES_FILENAME: layout.features / PREPARED_FEATURES_FILENAME,
        REPORT_INCLUDED_ROWS_FILENAME: layout.features / INCLUDED_ROWS_FILENAME,
    }
    missing = sorted(name for name, path in sources.items() if not path.is_file())
    if missing:
        raise PersistenceError(f"Cannot freeze candidate report inputs; missing: {missing}")
    snapshot.mkdir(parents=True, exist_ok=False)
    try:
        for name, source in sources.items():
            _atomic_write(snapshot / name, source.read_bytes())
    except OSError as exc:
        raise PersistenceError(f"Could not freeze candidate report inputs: {exc}") from exc


def save_candidate(
    project_root: Path,
    *,
    run_name: str,
    target_column: str,
    model_terms: list[str],
    split: ChronologicalSplit,
    pls_components: int,
    validation_used_iteratively: bool,
    model_term_limit: int = 5,
) -> tuple[ModelPipelineRun, SavedCandidate]:
    """Fit the accepted paired core once, persist it, then append two method records."""

    clean_name = _nonblank(run_name)
    layout = ProjectLayout.at(project_root)
    layout.ensure()
    existing = load_history(layout.root)
    if any(item.run_name.casefold() == clean_name.casefold() for item in existing):
        raise PersistenceError(
            f"Le nom de candidat {clean_name!r} existe déjà; choisissez un nouveau nom."
        )
    feature_path = layout.features / FEATURE_RECIPE_FILENAME
    filter_path = layout.features / FILTER_RECIPE_FILENAME
    prepared_features = layout.features / PREPARED_FEATURES_FILENAME
    included_rows = layout.features / INCLUDED_ROWS_FILENAME
    for required in (feature_path, filter_path, prepared_features, included_rows):
        if not required.is_file():
            raise PersistenceError(
                "Exécutez les variables et filtres avant de créer un candidat; "
                f"artefact manquant: {required.name}."
            )
    project = load_recipe(layout.project_json)
    feature_recipe = load_feature_recipe(feature_path)
    target_derived_terms = [
        item.term
        for item in build_lineage(model_terms, feature_recipe).terms
        if target_column in item.raw_source_columns
    ]
    if target_derived_terms:
        raise ConfigurationError(
            "Un terme X ne peut pas dériver de la cible Y dans le prototype P0; "
            f"retirez: {target_derived_terms}. Les modèles autorégressifs ne sont pas inclus."
        )
    created_at = _utc_now()
    candidate_id = f"{created_at:%Y%m%dT%H%M%S%fZ}-{_slug(clean_name)}"
    relative_directory = Path("runs") / candidate_id
    candidate_directory = layout.root / relative_directory
    if candidate_directory.exists():
        raise PersistenceError(f"Refusing to overwrite candidate directory {candidate_directory}")
    recipe = ModelRunRecipe(
        project_name=project.project_name,
        created_at=created_at,
        application_version=__version__,
        prepared_features_path=prepared_features,
        included_rows_path=included_rows,
        feature_recipe_path=feature_path,
        filter_recipe_path=filter_path,
        target_column=target_column,
        model_terms=model_terms,
        prepared_frequency=project.aggregation.frequency,
        model_term_limit=model_term_limit,
        split=split,
        pls_components=pls_components,
        validation_used_iteratively=validation_used_iteratively,
    )
    run = run_model_pipeline(recipe, candidate_directory)
    _save_candidate_report_inputs(layout, candidate_directory)
    status_labels = {
        ModelMethod.OLS: run.ols.summary.hq_assessment.candidate_label,
        ModelMethod.PLS: run.pls.summary.method_acceptance_status,
    }
    entries: list[CandidateHistoryEntry] = []
    for method in (ModelMethod.OLS, ModelMethod.PLS):
        entries.append(
            CandidateHistoryEntry(
                candidate_id=candidate_id,
                run_name=clean_name,
                created_at=created_at,
                application_version=__version__,
                method=method,
                relative_directory=relative_directory,
                target_column=target_column,
                model_terms=model_terms,
                split=split,
                comparison=[item for item in run.comparison if item.method == method],
                status_label=status_labels[method],
            )
        )
    _append_history(layout.history, entries)
    return run, load_saved_candidate(layout.root, candidate_id)


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        payload: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PersistenceError(f"Could not read saved candidate JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise PersistenceError(f"Saved candidate JSON {path} must contain an object")
    return payload


def _read_parquet(path: Path) -> pd.DataFrame:
    try:
        return pd.read_parquet(path, engine="pyarrow")
    except (OSError, ValueError, ImportError) as exc:
        raise PersistenceError(f"Could not read saved candidate table {path}: {exc}") from exc


def load_saved_candidate(project_root: Path, candidate_id: str) -> SavedCandidate:
    """Load persisted model evidence only; deliberately has no fit/replay call."""

    layout = ProjectLayout.at(project_root)
    records = tuple(item for item in load_history(layout.root) if item.candidate_id == candidate_id)
    if not records:
        raise PersistenceError(f"Candidat sauvegardé introuvable: {candidate_id}")
    if {item.method for item in records} != {ModelMethod.OLS, ModelMethod.PLS}:
        raise PersistenceError(f"Candidate {candidate_id} does not have both OLS and PLS records")
    relative_directories = {item.relative_directory for item in records}
    if len(relative_directories) != 1:
        raise PersistenceError(f"Candidate {candidate_id} history has inconsistent directories")
    relative = next(iter(relative_directories))
    directory = (layout.root / relative).resolve()
    if layout.root != directory and layout.root not in directory.parents:
        raise PersistenceError(f"Candidate history escapes its project directory: {relative}")
    required = {
        MODEL_RUN_FILENAME,
        MODEL_ROWS_FILENAME,
        PREDICTIONS_FILENAME,
        RESIDUALS_FILENAME,
        PLS_TERMS_FILENAME,
        PLS_SCORES_FILENAME,
        PLS_COMPONENTS_FILENAME,
    }
    missing = sorted(name for name in required if not (directory / name).is_file())
    if missing:
        raise PersistenceError(f"Candidate {candidate_id} is missing artifacts: {missing}")
    manifest = _read_json_object(directory / MODEL_RUN_FILENAME)
    if manifest.get("artifact_kind") != "model_run":
        raise PersistenceError(f"Candidate {candidate_id} model_run.json has an invalid kind")
    report_directory = directory / CANDIDATE_REPORT_INPUTS_DIRECTORY
    report_required = {
        REPORT_PROJECT_FILENAME,
        REPORT_QUALITY_FILENAME,
        REPORT_FEATURE_RECIPE_FILENAME,
        REPORT_FILTER_RECIPE_FILENAME,
        REPORT_PREPARED_FEATURES_FILENAME,
        REPORT_INCLUDED_ROWS_FILENAME,
    }
    report_missing = sorted(
        name for name in report_required if not (report_directory / name).is_file()
    )
    if report_missing:
        raise PersistenceError(
            f"Candidate {candidate_id} is missing immutable report inputs: {report_missing}"
        )
    report_inputs = CandidateReportInputs(
        directory=report_directory,
        project=_read_json_object(report_directory / REPORT_PROJECT_FILENAME),
        quality=_read_json_object(report_directory / REPORT_QUALITY_FILENAME),
        feature_manifest=_read_json_object(report_directory / REPORT_FEATURE_RECIPE_FILENAME),
        filter_manifest=_read_json_object(report_directory / REPORT_FILTER_RECIPE_FILENAME),
        prepared_features=_read_parquet(report_directory / REPORT_PREPARED_FEATURES_FILENAME),
        included_rows=_read_parquet(report_directory / REPORT_INCLUDED_ROWS_FILENAME),
    )
    return SavedCandidate(
        project_root=layout.root,
        candidate_id=candidate_id,
        run_name=records[0].run_name,
        directory=directory,
        history=records,
        manifest=manifest,
        model_rows=_read_parquet(directory / MODEL_ROWS_FILENAME),
        predictions=_read_parquet(directory / PREDICTIONS_FILENAME),
        residuals=_read_parquet(directory / RESIDUALS_FILENAME),
        pls_terms=_read_parquet(directory / PLS_TERMS_FILENAME),
        pls_scores=_read_parquet(directory / PLS_SCORES_FILENAME),
        pls_components=_read_parquet(directory / PLS_COMPONENTS_FILENAME),
        report_inputs=report_inputs,
    )


def compare_saved_candidates(
    project_root: Path, candidate_ids: list[str] | None = None
) -> pd.DataFrame:
    """Build method/period comparison rows from JSONL only, with no model fitting."""

    selected = None if candidate_ids is None else set(candidate_ids)
    rows: list[dict[str, object]] = []
    for entry in load_history(project_root):
        if selected is not None and entry.candidate_id not in selected:
            continue
        for metric in entry.comparison:
            rows.append(
                {
                    "candidate_id": entry.candidate_id,
                    "run_name": entry.run_name,
                    "created_at": entry.created_at,
                    "method": entry.method.value,
                    "period": metric.period.value,
                    "row_count": metric.row_count,
                    "r_squared": metric.r_squared,
                    "rmse_prediction": metric.rmse_prediction,
                    "cv_rmse_prediction_pct": metric.cv_rmse_prediction_pct,
                    "residual_bias_actual_minus_predicted": (
                        metric.residual_bias_actual_minus_predicted
                    ),
                    "durbin_watson": metric.durbin_watson,
                    "model_terms": ", ".join(entry.model_terms),
                    "split_kind": entry.split.kind.value,
                    "split_cutoff_utc": entry.split.cutoff_utc,
                    "train_start_utc": entry.split.train_start_utc,
                    "train_end_utc": entry.split.train_end_utc,
                    "validation_start_utc": entry.split.validation_start_utc,
                    "validation_end_utc": entry.split.validation_end_utc,
                    "status_label": entry.status_label,
                }
            )
    return pd.DataFrame(rows)


def discover_project(project_root: Path) -> ProjectState:
    layout = ProjectLayout.at(project_root)
    preparation_recipe = load_recipe(layout.project_json) if layout.project_json.is_file() else None
    feature_recipe = (
        load_feature_recipe(layout.features / FEATURE_RECIPE_FILENAME)
        if (layout.features / FEATURE_RECIPE_FILENAME).is_file()
        else None
    )
    filter_recipe = (
        load_filter_recipe(layout.features / FILTER_RECIPE_FILENAME)
        if (layout.features / FILTER_RECIPE_FILENAME).is_file()
        else None
    )
    quality = (
        _read_json_object(layout.prepared / QUALITY_FILENAME)
        if (layout.prepared / QUALITY_FILENAME).is_file()
        else None
    )
    return ProjectState(
        layout=layout,
        preparation_recipe=preparation_recipe,
        feature_recipe=feature_recipe,
        filter_recipe=filter_recipe,
        quality=quality,
        history=load_history(layout.root),
    )


def load_prepared_table(project_root: Path) -> pd.DataFrame:
    """Load the saved Feature 001 table for UI preview without rerunning preparation."""

    return _read_parquet(ProjectLayout.at(project_root).prepared / PREPARED_FILENAME)


def load_feature_artifacts(project_root: Path) -> FeatureArtifactView:
    """Load the four saved Feature 002 artifacts for audit/presentation."""

    layout = ProjectLayout.at(project_root)
    return FeatureArtifactView(
        prepared_features=_read_parquet(layout.features / PREPARED_FEATURES_FILENAME),
        included_rows=_read_parquet(layout.features / INCLUDED_ROWS_FILENAME),
        feature_manifest=_read_json_object(layout.features / FEATURE_RECIPE_FILENAME),
        filter_manifest=_read_json_object(layout.features / FILTER_RECIPE_FILENAME),
    )


def _sanitized_source_frame() -> pd.DataFrame:
    """Create deterministic synthetic hourly process data spanning Toronto spring DST."""

    starts = pd.date_range(
        "2026-01-01T05:00:00Z",
        "2026-04-20T04:00:00Z",
        freq="h",
        inclusive="left",
    )
    local = starts.tz_convert("America/Toronto")
    local_days = local.tz_localize(None).normalize()
    day_index = np.asarray((local_days - local_days.min()).days, dtype=np.float64)
    hour = np.asarray(local.hour, dtype=np.float64)
    production = 900.0 + 170.0 * np.sin(day_index / 7.0) + 18.0 * np.sin(hour / 3.0)
    ambient = -12.0 + 0.34 * day_index + 5.0 * np.sin((hour - 8.0) / 4.0)
    production[day_index == 12.0] = 0.0
    production[day_index == 20.0] = 1900.0
    ambient[day_index == 30.0] = np.nan
    interaction = production * np.nan_to_num(ambient, nan=0.0)
    noise = 0.08 * np.sin(np.arange(len(starts), dtype=np.float64) * 0.37)
    power = 22.0 + 0.013 * production - 0.11 * np.nan_to_num(ambient) + 0.00009 * interaction
    power += noise
    power[day_index == 50.0] += 18.0
    return pd.DataFrame(
        {
            "timestamp": starts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "mill_power_mw": power,
            "production_t_day": production,
            "ambient_temperature_c": ambient,
        }
    )


def run_sanitized_walkthrough(project_root: Path, *, english: bool = False) -> SanitizedWalkthrough:
    """Run the documented no-code sample through every accepted P0 layer."""

    layout = ProjectLayout.at(project_root)
    if layout.project_json.exists() or layout.history.exists():
        raise PersistenceError(
            "Le parcours exemple exige un nouveau dossier afin de ne remplacer aucun projet."
        )
    frame = _sanitized_source_frame()
    source_path = save_source_snapshot(
        layout.root,
        "sanitized_daily_model.csv",
        frame.to_csv(index=False).encode("utf-8"),
    )
    recipe = build_preparation_recipe(
        project_name=("energy-review" if english else "exemple-assaini-plantmv"),
        description=(
            "Generated data with a clock change."
            if english
            else "Données synthétiques sans information d'usine, incluant le changement d'heure."
        ),
        source_path=source_path,
        sheet=None,
        csv_options=CsvOptions(),
        timestamp_column="timestamp",
        target_column="mill_power_mw",
        process_aggregations=[
            ProcessAggregation(
                column="production_t_day",
                operation=ProcessOperation.MEAN,
                unit_label=("t/day" if english else "t/j"),
            ),
            ProcessAggregation(
                column="ambient_temperature_c", operation=ProcessOperation.MEAN, unit_label="°C"
            ),
        ],
        time=TimeConfig(source_timezone="UTC", plant_timezone="America/Toronto"),
        target=TargetConfig(
            quantity_kind=QuantityKind.INTERVAL_AVERAGE_POWER,
            timestamp_role=TimestampRole.INTERVAL_START,
            source_unit=SourceUnit.MW,
            nominal_interval_minutes=60,
            last_interval_policy=LastIntervalPolicy.USE_NOMINAL_IF_CONFIGURED,
        ),
        frequency=Frequency.DAILY,
        completeness_threshold=0.95,
        quality=QualityPolicy(maximum_gap_minutes=120),
    )
    preparation = run_preparation(layout.root, recipe)
    starts = pd.DatetimeIndex(preparation.prepared["period_start_utc"])
    features = [
        FeatureDefinition(
            name="production_x_temperature",
            operation=FeatureOperation.MULTIPLY,
            inputs=["production_t_day", "ambient_temperature_c"],
            unit_label=("t/day·°C" if english else "t/j·°C"),
            rationale=(
                "Combine production load and temperature."
                if english
                else "Représenter un état de procédé combinant charge et température."
            ),
            order=0,
        ),
        FeatureDefinition(
            name="production_lag_1",
            operation=FeatureOperation.LAG,
            inputs=["production_t_day"],
            unit_label=("t/day" if english else "t/j"),
            rationale=(
                "Compare production with the previous day."
                if english
                else "Comparer explicitement la production du jour précédent."
            ),
            order=1,
            periods=1,
        ),
    ]
    cutoff = starts[80].to_pydatetime()
    flags = [
        OutlierFlagDefinition(
            name="target_iqr_flag",
            column="target_energy_mwh",
            reference=ReferencePopulation(
                kind=ReferencePopulationKind.DATE_RANGE,
                start_utc=starts[1].to_pydatetime(),
                end_utc=cutoff,
            ),
            method=OutlierMethod.IQR,
            multiplier=1.5,
            tail=OutlierTail.BOTH,
            rationale=(
                "Flag the generated energy event for review."
                if english
                else "Repérer l'événement énergétique synthétique avant toute exclusion."
            ),
            order=0,
        )
    ]
    filters = [
        FilterDefinition(
            name=("reference_range" if english else "plage_reference"),
            operation=FilterOperation.DATE_RANGE,
            start_utc=starts[1].to_pydatetime(),
            end_utc=starts[-1].to_pydatetime(),
            reason=(
                "Remove deliberately incomplete days at the boundaries."
                if english
                else "Retirer les jours de bord volontairement incomplets du scénario."
            ),
            order=0,
        ),
        FilterDefinition(
            name=("temperature_available" if english else "temperature_disponible"),
            operation=FilterOperation.REQUIRE_NONMISSING,
            column="ambient_temperature_c",
            reason=(
                "The model requires a temperature measurement."
                if english
                else "Le modèle exige une mesure de température."
            ),
            order=1,
        ),
        FilterDefinition(
            name="production_minimum",
            operation=FilterOperation.MINIMUM,
            column="production_t_day",
            threshold=100.0,
            reason=(
                "Exclude load outside normal operation."
                if english
                else "Écarter une charge incompatible avec l'exploitation normale."
            ),
            order=2,
        ),
        FilterDefinition(
            name="production_maximum",
            operation=FilterOperation.MAXIMUM,
            column="production_t_day",
            threshold=1500.0,
            reason=(
                "Exclude the generated value outside the physical range."
                if english
                else "Écarter la valeur synthétique hors plage physique."
            ),
            order=3,
        ),
        FilterDefinition(
            name=("production_stop" if english else "arret_production"),
            operation=FilterOperation.PRODUCTION_STOP,
            column="production_t_day",
            threshold=500.0,
            reason=(
                "Exclude production stops."
                if english
                else "Écarter les périodes d'arrêt de production."
            ),
            order=4,
        ),
        FilterDefinition(
            name=("reviewed_energy_event" if english else "evenement_energie_revu"),
            operation=FilterOperation.EXCLUDE_FLAGGED,
            flag_name="target_iqr_flag",
            reason=(
                "Exclude the generated event after review."
                if english
                else "Exclure l'événement synthétique après revue explicite."
            ),
            order=5,
        ),
        FilterDefinition(
            name=("scheduled_maintenance" if english else "maintenance_synthetique"),
            operation=FilterOperation.MANUAL_EXCLUSION,
            timestamps=[starts[60].to_pydatetime()],
            reason=(
                "Documented maintenance interval."
                if english
                else "Période de maintenance synthétique documentée."
            ),
            order=6,
        ),
    ]
    feature_run = run_features_and_filters(layout.root, features, flags, filters)
    model, candidate = save_candidate(
        layout.root,
        run_name=("Training candidate" if english else "Candidat exemple assaini"),
        target_column="target_energy_mwh",
        model_terms=[
            "production_t_day",
            "ambient_temperature_c",
            "production_x_temperature",
        ],
        split=ChronologicalSplit(kind=SplitKind.CUTOFF, cutoff_utc=cutoff),
        pls_components=2,
        validation_used_iteratively=False,
    )
    return SanitizedWalkthrough(
        layout=layout,
        preparation=preparation,
        features=feature_run,
        model=model,
        candidate=candidate,
    )
