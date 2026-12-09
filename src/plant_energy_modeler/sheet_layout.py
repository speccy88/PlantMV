"""Ordered, individually identifiable displays in an analysis sheet."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Literal
from uuid import NAMESPACE_URL, uuid4, uuid5

from pydantic import Field, field_validator, model_validator

from plant_energy_modeler.analysis_catalog import analysis_write_lock
from plant_energy_modeler.analysis_sheets import AnalysisSheet, SheetKind, list_sheets
from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ConfigurationError, PersistenceError
from plant_energy_modeler.workbench import _atomic_write


class ScoreStyle(StrictModel):
    color_mode: Literal["group", "value"] = "group"
    color_variable: str | None = None
    # None includes future groups as well. The empty string denotes ungrouped observations.
    groups: list[str] | None = None


class SheetBlock(StrictModel):
    id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")] = Field(
        default_factory=lambda: uuid4().hex
    )
    kind: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    title: str = Field(min_length=1, max_length=150)
    enabled: bool = True
    beside_previous: bool = False
    score_styles: dict[str, ScoreStyle] = Field(default_factory=dict)

    @field_validator("title")
    @classmethod
    def single_line_title(cls, value: str) -> str:
        value = value.strip()
        if not value or any(ord(char) < 32 for char in value):
            raise ValueError("Saisissez un titre sur une seule ligne.")
        return value

    @property
    def belongs_to_workspace(self) -> bool:
        return self.kind in {
            "predictive",
            "forecast",
            "monitoring",
            "monitoring_run",
            "maintenance",
        }

    @property
    def visible_in_sheet(self) -> bool:
        return self.enabled and not self.belongs_to_workspace

    def score_style(self, source_key: str) -> ScoreStyle:
        return self.score_styles.get(source_key, ScoreStyle())


class SheetLayout(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    revision: int = Field(ge=0, default=0)
    blocks: list[SheetBlock] = Field(default_factory=list)

    @model_validator(mode="after")
    def unique_block_ids(self) -> SheetLayout:
        if len({block.id for block in self.blocks}) != len(self.blocks):
            raise ValueError("Deux éléments de la feuille portent le même identifiant.")
        return self

    @classmethod
    def from_defaults(cls, sheet_id: str, kinds: list[str], catalog: dict[str, str]) -> SheetLayout:
        """Keep widget and chart identities stable before the first explicit save."""
        return cls(
            blocks=[
                SheetBlock(
                    id=uuid5(NAMESPACE_URL, f"plantmv/sheet/{sheet_id}/{index}/{kind}").hex,
                    kind=kind,
                    title=catalog[kind],
                )
                for index, kind in enumerate(kinds)
                if kind in catalog
            ]
        )

    def rows(self) -> list[list[SheetBlock]]:
        rows: list[list[SheetBlock]] = []
        for block in self.blocks:
            if block.visible_in_sheet:
                if block.beside_previous and rows and len(rows[-1]) == 1:
                    rows[-1].append(block)
                else:
                    rows.append([block])
        return rows

    def duplicate(self, index: int) -> SheetBlock:
        original = self.blocks[index]
        titles = {block.title for block in self.blocks}
        number = 2
        while True:
            suffix = f" ({number})"
            title = original.title[: 150 - len(suffix)] + suffix
            if title not in titles:
                break
            number += 1
        copy = original.model_copy(deep=True, update={"id": uuid4().hex, "title": title})
        copy.enabled = True
        copy.beside_previous = False
        self.blocks.insert(index + 1, copy)
        return copy


def _path(workspace: Path, sheet_id: str) -> Path:
    if not re.fullmatch(r"main|[0-9a-f]{32}", sheet_id):
        raise ConfigurationError("Identifiant de feuille invalide.")
    directory = workspace.expanduser().resolve() / "sheets"
    path = directory / f"layout-{sheet_id}.json"
    if directory.is_symlink() or directory.is_junction() or path.is_symlink():
        raise PersistenceError("La composition doit être enregistrée dans le dossier de l'analyse.")
    return path


def load_layout(workspace: Path, sheet_id: str) -> SheetLayout | None:
    path = _path(workspace, sheet_id)
    try:
        layout = SheetLayout.model_validate_json(path.read_bytes())
        for block in layout.blocks:
            if block.kind == "pca_scores" and block.title == "Projection des observations":
                block.title += " (scores)"
            elif block.kind == "pca_loadings" and block.title == "Projection des variables":
                block.title += " (loadings)"
            elif (
                block.kind == "pca_variance"
                and block.title == "Variance expliquée et validation par composante"
            ):
                block.title = "Résumé du modèle ACP (R² et Q²)"
        return layout
    except FileNotFoundError:
        return None
    except (ValueError, OSError) as exc:
        raise PersistenceError(
            f"Lecture de la composition de la feuille impossible ({exc})."
        ) from exc


def save_layout(workspace: Path, sheet_id: str, layout: SheetLayout) -> SheetLayout:
    path = _path(workspace, sheet_id)
    with analysis_write_lock(path.parent):
        current = load_layout(workspace, sheet_id)
        if (current.revision if current else 0) != layout.revision:
            raise PersistenceError(
                "La composition a été modifiée depuis son ouverture. "
                "Rechargez la feuille avant de réappliquer votre modification."
            )
        data = layout.model_dump()
        data["revision"] += 1
        updated = SheetLayout.model_validate(data)
        _atomic_write(path, updated.model_dump_json(indent=2).encode())
    return updated


def find_panel_sheet(
    workspace: Path, panel_kind: str, classic_kind: SheetKind
) -> AnalysisSheet | None:
    """Find a visible panel, including single-view sheets created before compositions."""
    for sheet in list_sheets(workspace):
        layout = load_layout(workspace, sheet.id)
        if layout is None:
            if sheet.kind == classic_kind:
                return sheet
        elif any(block.enabled and block.kind == panel_kind for block in layout.blocks):
            return sheet
    return None
