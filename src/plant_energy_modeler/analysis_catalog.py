# ruff: noqa: RUF001
"""Project-wide active source and independent multivariate analyses."""

from __future__ import annotations

import hashlib
import json
import sys
import unicodedata
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Annotated, Literal
from uuid import uuid4

import pandas as pd
import pyarrow.parquet as pq
from pydantic import Field, field_validator, model_validator

from plant_energy_modeler.config import CsvOptions, StrictModel
from plant_energy_modeler.dataset_library import (
    LIBRARY_PREFIX,
    library_reference,
    resolve_reference,
)
from plant_energy_modeler.dataset_validation import SQLITE_FORMATS, require_dataset
from plant_energy_modeler.errors import ConfigurationError, PersistenceError
from plant_energy_modeler.ingestion import list_xlsx_sheets
from plant_energy_modeler.project_catalog import _creation_lock
from plant_energy_modeler.workbench import _atomic_write, source_format_from_path

_HISTORICAL = "historique"
type AnalysisId = Annotated[str, Field(pattern=r"^([0-9a-f]{32}|historique)$")]


def _name_key(value: str) -> str:
    return unicodedata.normalize("NFC", value).casefold()


class _SourceSelection(StrictModel):
    sheet: str | None = Field(default=None, min_length=1)
    columns: list[str] | None = Field(default=None, min_length=1)

    @field_validator("columns")
    @classmethod
    def unique_names(cls, values: list[str] | None) -> list[str] | None:
        if values is not None and (len(set(values)) != len(values) or any(not v for v in values)):
            raise ValueError("Les noms de colonnes doivent être distincts et non vides.")
        return values


class _Entry(StrictModel):
    id: AnalysisId
    name: str = Field(min_length=1, max_length=150)
    revision: int = Field(ge=0)
    selections: dict[str, _SourceSelection] = Field(default_factory=dict)


def _relative_pointer(path: str) -> str:
    parts = PurePosixPath(path).parts
    if (
        not parts
        or PurePosixPath(path).is_absolute()
        or PureWindowsPath(path).drive
        or "\\" in path
        or ".." in parts
        or "." in parts
        or path != "/".join(parts)
    ):
        raise ValueError("Le chemin de la source doit être relatif au projet.")
    return path


class _Catalog(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    revision: int = Field(default=0, ge=0)
    source: str | None = None
    source_revision: int = Field(default=0, ge=0)
    active_id: AnalysisId | None = None
    entries: list[_Entry] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_entries(self) -> _Catalog:
        ids = {entry.id for entry in self.entries}
        names = {_name_key(entry.name) for entry in self.entries}
        if len(ids) != len(self.entries) or len(names) != len(self.entries):
            raise ValueError("Le catalogue contient des analyses en double.")
        if (
            self.active_id is not None
            and self.active_id != _HISTORICAL
            and self.active_id not in ids
        ):
            raise ValueError("L’analyse active manque au catalogue.")
        if self.source:
            _relative_pointer(self.source)
        for entry in self.entries:
            for pointer in entry.selections:
                _relative_pointer(pointer)
        return self


class ProjectAnalysis(_SourceSelection):
    """Current sheet and column selection for the project's shared active source."""

    id: AnalysisId
    name: str
    source: str | None
    revision: int

    def workspace_root(self, project_root: Path) -> Path:
        root = project_root.expanduser().resolve()
        if self.id == _HISTORICAL:
            return root
        workspace = _catalog_dir(root) / self.id
        if workspace.is_symlink() or workspace.is_junction():
            raise ConfigurationError("Le dossier de cette analyse doit appartenir au projet.")
        return workspace

    def source_path(self, project_root: Path) -> Path | None:
        root = project_root.expanduser().resolve()
        current = get_project_source(root)
        if self.id == _HISTORICAL and self.source is None:
            return current
        expected = None if self.source is None else _resolve_source(root, self.source)
        if expected != current:
            raise ConfigurationError("La source du projet a changé. Rouvrez l’analyse.")
        return current

    def select_columns(
        self, frame: pd.DataFrame, *, time_columns: Iterable[str] = ()
    ) -> pd.DataFrame:
        if self.columns is None:
            return frame
        chosen = list(dict.fromkeys([*self.columns, *time_columns]))
        missing = [name for name in chosen if name not in frame.columns]
        if missing:
            raise ConfigurationError("Colonnes absentes de la source (" + ", ".join(missing) + ").")
        return frame.loc[:, chosen]


def _catalog_dir(root: Path) -> Path:
    directory = root.expanduser().resolve() / "analyses"
    if directory.is_symlink() or directory.is_junction():
        raise ConfigurationError("Le dossier des analyses doit appartenir au projet.")
    return directory


def _read(root: Path) -> _Catalog:
    path = _catalog_dir(root) / "catalog.json"
    if path.is_symlink():
        raise PersistenceError("Le fichier catalogue doit appartenir au projet.")
    try:
        return _Catalog.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return _Catalog()
    except (OSError, ValueError) as exc:
        raise PersistenceError(f"Lecture du catalogue des analyses impossible ({exc}).") from exc


def _write(root: Path, catalog: _Catalog) -> None:
    _atomic_write(_catalog_dir(root) / "catalog.json", catalog.model_dump_json(indent=2).encode())


@contextmanager
def analysis_write_lock(directory: Path) -> Iterator[None]:
    """Serialize writers operating on files in the same directory across local processes."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            import msvcrt

            with (directory / ".catalog.lock").open("a+b") as lock:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            with _creation_lock(directory):
                yield
    except OSError as exc:
        raise PersistenceError(f"Mise à jour des fichiers d’analyse impossible ({exc}).") from exc


@contextmanager
def _mutating(root: Path) -> Iterator[_Catalog]:
    with analysis_write_lock(_catalog_dir(root)):
        yield _read(root)


def _resolve_source(root: Path, relative: str) -> Path:
    base = root.expanduser().resolve()
    if relative.startswith(LIBRARY_PREFIX):
        path = resolve_reference(relative)
        if not path.is_file():
            raise ConfigurationError(
                f"Jeu de données introuvable dans data · {relative[len(LIBRARY_PREFIX) :]}"
            )
        return path
    pointer = (base / _relative_pointer(relative)).resolve()
    if not pointer.is_relative_to(base) or not pointer.is_file():
        raise ConfigurationError(f"La source « {relative} » est introuvable dans le projet.")
    return pointer


def _source_pointer(root: Path, source: Path) -> str:
    base = root.expanduser().resolve()
    candidate = source.expanduser()
    if not candidate.is_absolute():
        candidate = base / candidate
    resolved = candidate.resolve()
    reference = library_reference(resolved)
    if reference is not None and resolved.is_file():
        require_dataset(resolved)
        return reference
    if not resolved.is_relative_to(base) or not resolved.is_file():
        raise ConfigurationError(
            "Choisissez un fichier de data ou un fichier déjà importé dans ce projet."
        )
    source_format_from_path(resolved)
    return _relative_pointer(resolved.relative_to(base).as_posix())


def get_project_source(root: Path) -> Path | None:
    pointer = _read(root).source
    return _resolve_source(root, pointer) if pointer else None


def set_project_source(root: Path, source: Path) -> None:
    pointer = _source_pointer(root, source)
    with _mutating(root) as catalog:
        if pointer != catalog.source:
            catalog.revision += 1
            catalog.source_revision = catalog.revision
            catalog.source = pointer
            _write(root, catalog)


def _historical() -> _Entry:
    return _Entry(id=_HISTORICAL, name="Analyse principale", revision=0)


def _entry(catalog: _Catalog, analysis_id: str) -> _Entry:
    for item in catalog.entries:
        if item.id == analysis_id:
            return item
    if analysis_id == _HISTORICAL:
        return _historical()
    raise ConfigurationError("Cette analyse ne figure pas dans le projet.")


def _effective(catalog: _Catalog, entry: _Entry) -> ProjectAnalysis:
    selection = entry.selections.get(catalog.source or "", _SourceSelection())
    return ProjectAnalysis(
        id=entry.id,
        name=entry.name,
        source=catalog.source,
        revision=max(catalog.source_revision, entry.revision),
        sheet=selection.sheet,
        columns=selection.columns,
    )


def legacy_analysis(root: Path | None = None) -> ProjectAnalysis:
    catalog = _read(root) if root is not None else _Catalog()
    return _effective(catalog, _entry(catalog, _HISTORICAL))


def list_analyses(root: Path) -> list[ProjectAnalysis]:
    catalog = _read(root)
    return [_effective(catalog, e) for e in catalog.entries if e.id != _HISTORICAL]


def get_active_analysis(root: Path) -> ProjectAnalysis | None:
    catalog = _read(root)
    return _effective(catalog, _entry(catalog, catalog.active_id)) if catalog.active_id else None


def set_active_analysis(root: Path, analysis_id: str) -> ProjectAnalysis:
    with _mutating(root) as catalog:
        entry = _entry(catalog, analysis_id)
        if catalog.active_id != entry.id:
            catalog.active_id = entry.id
            _write(root, catalog)
        return _effective(catalog, entry)


def _selection(
    root: Path,
    pointer: str | None,
    sheet: str | None,
    columns: list[str] | None,
    available_columns: Iterable[str] | None,
    csv_options: CsvOptions | None,
) -> _SourceSelection:
    if not pointer and (sheet is not None or columns is not None):
        raise ConfigurationError("Importez la source commune avant de choisir des variables.")
    if pointer and (sheet is not None or columns is not None):
        path = _resolve_source(root, pointer)
        if path.suffix.lower() == ".xlsx":
            sheets = (
                require_dataset(path).sheets
                if pointer.startswith(LIBRARY_PREFIX)
                else list_xlsx_sheets(path)
            )
            if not sheets or (sheet is not None and sheet not in sheets):
                raise ConfigurationError("Choisissez une feuille du classeur actif.")
            if sheet is None:
                sheet = "Data" if "Data" in sheets else sheets[0]
        elif sheet is not None:
            raise ConfigurationError("Le choix d’une feuille s’applique à un classeur XLSX.")
    try:
        choice = _SourceSelection(sheet=sheet, columns=columns)
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc
    if columns and available_columns is None and pointer:
        path = _resolve_source(root, pointer)
        try:
            if path.suffix.lower() == ".xlsx":
                header = pd.read_excel(path, sheet_name=sheet if sheet is not None else 0, nrows=0)
                available_columns = header.columns.map(str)
            elif path.suffix.lower() in SQLITE_FORMATS:
                from plant_energy_modeler.exercise_sqlite import current_extract

                extract = current_extract(root, path)
                if extract is None:
                    raise ConfigurationError(
                        "Choisissez la table ou la période à extraire de la base."
                    )
                available_columns = pq.read_schema(extract).names
            elif path.suffix.lower() == ".parquet":
                available_columns = pq.read_schema(path).names
            else:
                options = csv_options or (
                    require_dataset(path).csv_options()
                    if pointer.startswith(LIBRARY_PREFIX)
                    else CsvOptions()
                )
                header = pd.read_csv(
                    path,
                    nrows=0,
                    sep=options.delimiter,
                    header=options.header_row,
                    encoding=options.encoding,
                )
                available_columns = header.columns.map(str)
        except (OSError, ValueError, TypeError) as exc:
            raise ConfigurationError(
                f"Lecture des colonnes de la source impossible ({exc})."
            ) from exc
    if columns is not None and available_columns is not None:
        missing = set(columns).difference(available_columns)
        if missing:
            raise ConfigurationError("Colonnes introuvables (" + ", ".join(sorted(missing)) + ").")
    return choice


def _current_pointer(root: Path, catalog: _Catalog, source: Path | None) -> str | None:
    if source is None:
        return catalog.source
    requested = _source_pointer(root, source)
    if catalog.source is not None and requested != catalog.source:
        raise ConfigurationError("La source active du projet a changé. Vérifiez la sélection.")
    return requested


def create_analysis(
    root: Path,
    name: str,
    *,
    source: Path | None = None,
    sheet: str | None = None,
    columns: list[str] | None = None,
    available_columns: Iterable[str] | None = None,
    csv_options: CsvOptions | None = None,
) -> ProjectAnalysis:
    name = unicodedata.normalize("NFC", name.strip())
    if not name or len(name) > 150 or any(ord(c) < 32 for c in name):
        raise ConfigurationError("Saisissez un nom d’analyse de 1 à 150 caractères.")
    with _mutating(root) as catalog:
        if _name_key(name) in {_name_key(e.name) for e in [*catalog.entries, _historical()]}:
            raise ConfigurationError("Ce nom d’analyse est déjà utilisé.")
        pointer = _current_pointer(root, catalog, source)
        selection = _selection(root, pointer, sheet, columns, available_columns, csv_options)
        catalog.revision += 1
        if catalog.source != pointer:
            catalog.source = pointer
            catalog.source_revision = catalog.revision
        entry = _Entry(
            id=uuid4().hex,
            name=name,
            revision=catalog.revision,
            selections={pointer: selection} if pointer else {},
        )
        catalog.entries.append(entry)
        catalog.active_id = entry.id
        result = _effective(catalog, entry)
        directory = result.workspace_root(root)
        directory.mkdir()
        try:
            _write(root, catalog)
        except PersistenceError:
            directory.rmdir()
            raise
        return result


def configure_analysis(
    root: Path,
    analysis_id: str,
    *,
    source: Path | None = None,
    sheet: str | None,
    columns: list[str] | None,
    expected_revision: int | None = None,
    available_columns: Iterable[str] | None = None,
    csv_options: CsvOptions | None = None,
) -> ProjectAnalysis:
    with _mutating(root) as catalog:
        entry = _entry(catalog, analysis_id)
        current = _effective(catalog, entry)
        if expected_revision is not None and current.revision != expected_revision:
            raise ConfigurationError("Cette analyse a changé. Rouvrez-la avant de sauvegarder.")
        pointer = _current_pointer(root, catalog, source)
        selection = _selection(root, pointer, sheet, columns, available_columns, csv_options)
        if pointer and (
            pointer != catalog.source
            or selection != entry.selections.get(pointer, _SourceSelection())
        ):
            catalog.revision += 1
            if pointer != catalog.source:
                catalog.source = pointer
                catalog.source_revision = catalog.revision
            if catalog.active_id is None:
                catalog.active_id = entry.id
            entry.revision = catalog.revision
            entry.selections[pointer] = selection
            if entry.id == _HISTORICAL and not any(e.id == _HISTORICAL for e in catalog.entries):
                catalog.entries.append(entry)
            _write(root, catalog)
        return _effective(catalog, entry)


def analysis_observation_key(analysis: ProjectAnalysis, source_key: str) -> str:
    """Keep row identities stable across variable edits and isolate other analyses and sheets."""
    if analysis.id == _HISTORICAL:
        return source_key
    identity = json.dumps([analysis.id, source_key], ensure_ascii=False)
    return hashlib.sha256(identity.encode()).hexdigest()
