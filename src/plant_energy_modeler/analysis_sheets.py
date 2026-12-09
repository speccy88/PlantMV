"""Named presentation sheets sharing the observations and models of one analysis."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import Field, field_validator, model_validator

from plant_energy_modeler.analysis_catalog import analysis_write_lock
from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ConfigurationError, PersistenceError
from plant_energy_modeler.workbench import _atomic_write

type SheetKind = Literal[
    "custom",
    "variables",
    "data",
    "detail",
    "grid",
    "overlay",
    "scatter",
    "quartiles",
    "correlations",
    "statistics",
    "group_statistics",
    "pca",
    "summary",
    "diagnostics",
    "predictive",
    "monitoring",
]
type SheetId = Annotated[str, Field(pattern=r"^(main|[0-9a-f]{32})$")]
SHEET_LABELS: dict[SheetKind, str] = {
    "custom": "Composition libre",
    "variables": "Catalogue des variables",
    "data": "Tableau des données",
    "detail": "Série temporelle détaillée",
    "grid": "Grille des variables",
    "overlay": "Superposition de variables",
    "scatter": "Nuage de points X/Y",
    "quartiles": "Diagramme de quartiles",
    "correlations": "Corrélations",
    "statistics": "Statistiques de toutes les variables",
    "group_statistics": "Statistiques par groupe",
    "pca": "ACP",
    "summary": "Synthèse",
    "diagnostics": "Diagnostics ACP",
}
MAIN_SHEET_ID = "main"
_MAIN_NAME = "Feuille principale"


class AnalysisSheet(StrictModel):
    id: SheetId
    name: str = Field(min_length=1, max_length=150)
    kind: SheetKind

    @field_validator("name")
    @classmethod
    def check_name(cls, value: str) -> str:
        value = unicodedata.normalize("NFC", value.strip())
        if not value or any(ord(ch) < 32 for ch in value):
            raise ValueError("Le nom de la feuille doit être non vide et tenir sur une ligne.")
        return value

    @property
    def is_primary(self) -> bool:
        return self.id == MAIN_SHEET_ID

    def presentation_identity(self, source_identity: str) -> str:
        """Key display settings by sheet and source, preserving the primary view."""
        if self.is_primary:
            return source_identity
        encoded = json.dumps(["sheet", self.id, source_identity], ensure_ascii=False).encode()
        return hashlib.sha256(encoded).hexdigest()


def _main() -> AnalysisSheet:
    return AnalysisSheet(id=MAIN_SHEET_ID, name=_MAIN_NAME, kind="custom")


class _SheetCatalog(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    active_id: SheetId = MAIN_SHEET_ID
    sheets: list[AnalysisSheet] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_ids_and_names(self) -> _SheetCatalog:
        entries = [_main(), *self.sheets]
        ids = {item.id for item in entries}
        if self.active_id not in ids or len(ids) != len(entries):
            raise ValueError("Les identifiants des feuilles sont incohérents.")
        if len({item.name.casefold() for item in entries}) != len(entries):
            raise ValueError("Deux feuilles de cette analyse portent le même nom.")
        return self


def _location(workspace: Path) -> Path:
    directory = workspace.expanduser().resolve() / "sheets"
    path = directory / "catalog.json"
    if directory.is_symlink() or directory.is_junction() or path.is_symlink():
        raise PersistenceError(
            "Le catalogue de feuilles doit se trouver dans le dossier de l'analyse."
        )
    return path


def _read(path: Path) -> _SheetCatalog:
    try:
        return _SheetCatalog.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return _SheetCatalog()
    except (OSError, ValueError) as exc:
        raise PersistenceError(f"Lecture du catalogue des feuilles impossible ({exc}).") from exc


def _find(catalog: _SheetCatalog, sheet_id: str) -> AnalysisSheet:
    if sheet_id == MAIN_SHEET_ID:
        return _main()
    for item in catalog.sheets:
        if item.id == sheet_id:
            return item
    raise ConfigurationError("Cette feuille est introuvable dans l'analyse.")


def list_sheets(workspace: Path) -> list[AnalysisSheet]:
    """List sheets in creation order, including the existing primary view."""
    return [_main(), *_read(_location(workspace)).sheets]


def get_active_sheet(workspace: Path) -> AnalysisSheet:
    catalog = _read(_location(workspace))
    return _find(catalog, catalog.active_id)


def create_sheet(workspace: Path, name: str, kind: SheetKind) -> AnalysisSheet:
    """Persist and activate the new sheet together, without copying source data or groups."""
    if kind in {"predictive", "monitoring"}:
        raise ConfigurationError("Choisissez l'espace Modélisation prédictive ou Surveillance.")
    try:
        sheet = AnalysisSheet(id=uuid4().hex, name=name, kind=kind)
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc
    path = _location(workspace)
    with analysis_write_lock(path.parent):
        catalog = _read(path)
        if any(
            item.name.casefold() == sheet.name.casefold() for item in [_main(), *catalog.sheets]
        ):
            raise ConfigurationError("Ce nom de feuille est déjà utilisé dans cette analyse.")
        catalog.sheets.append(sheet)
        catalog.active_id = sheet.id
        _atomic_write(path, catalog.model_dump_json(indent=2).encode())
    return sheet


def open_sheet(workspace: Path, sheet_id: str) -> AnalysisSheet:
    """Activate an existing sheet without rewriting the data or an already-active preference."""
    path = _location(workspace)
    catalog = _read(path)
    if catalog.active_id == sheet_id:
        return _find(catalog, sheet_id)
    with analysis_write_lock(path.parent):
        catalog = _read(path)
        sheet = _find(catalog, sheet_id)
        if catalog.active_id != sheet_id:
            catalog.active_id = sheet.id
            _atomic_write(path, catalog.model_dump_json(indent=2).encode())
    return sheet
