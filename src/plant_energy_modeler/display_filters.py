"""Persist the observation display filters without modifying preparation or group assignments."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import Field, FiniteFloat, NonNegativeInt

from plant_energy_modeler.analysis_catalog import analysis_write_lock
from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ConfigurationError, PersistenceError
from plant_energy_modeler.workbench import _atomic_write


class DisplayFilters(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    hidden: list[str | None] = Field(default_factory=list)
    ranges: dict[str, tuple[FiniteFloat | None, FiniteFloat | None]] = Field(default_factory=dict)
    only_selected: bool = False
    selection: list[NonNegativeInt] = Field(default_factory=list)


def _path(root: Path, key: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{64}", key):
        raise ConfigurationError("Identifiant de source invalide.")
    return root / "exploration" / "filtres-affichage" / f"{key}.json"


def load_display_filters(root: Path, key: str) -> DisplayFilters:
    path = _path(root, key)
    try:
        return DisplayFilters.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return DisplayFilters()
    except (OSError, ValueError) as exc:
        raise PersistenceError(f"Lecture des filtres impossible ({path.name}) : {exc}") from exc


def update_display_filters(
    root: Path, key: str, change: Callable[[DisplayFilters], DisplayFilters]
) -> None:
    path = _path(root, key)
    with analysis_write_lock(path.parent):
        current = load_display_filters(root, key)
        value = change(current)
        if value != current:
            _atomic_write(path, value.model_dump_json(indent=2).encode())
