# ruff: noqa: RUF001
"""Typed measurement roles and immutable snapshots of statistical results."""

import hashlib
import json
from pathlib import Path
from typing import Literal, Self

import numpy as np
import pandas as pd
from pydantic import Field, model_validator

from plant_energy_modeler.analysis_catalog import analysis_write_lock
from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.workbench import _atomic_write

Role = Literal[
    "Mesure",
    "Résultat",
    "Code",
    "Identifiant",
    "Horodatage",
    "Qualité",
    "Intervention",
    "Événement",
]
QUANTITATIVE = {"Mesure", "Résultat"}


class Tag(StrictModel):
    role: Role
    unit: str = ""
    origin: str = ""
    basis: str = ""
    aggregation: str = ""
    availability: str = ""
    low: float | None = Field(default=None, allow_inf_nan=False)
    high: float | None = Field(default=None, allow_inf_nan=False)

    @model_validator(mode="after")
    def bounds(self) -> Self:
        if self.low is not None and self.high is not None and self.low > self.high:
            raise ValueError("Le minimum dépasse le maximum.")
        return self


class Dictionary(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    tags: dict[str, Tag] = Field(default_factory=dict)


def source_folder(workspace: Path, source: str) -> Path:
    return workspace / "exploration" / "etudes" / hashlib.sha256(source.encode()).hexdigest()


def load_dictionary(folder: Path) -> Dictionary:
    path = folder / "variables.json"
    return Dictionary.model_validate_json(path.read_bytes()) if path.exists() else Dictionary()


def save_dictionary(folder: Path, current: Dictionary, updated: Dictionary) -> None:
    with analysis_write_lock(folder):
        if load_dictionary(folder) != current:
            raise ValueError("Dictionnaire modifié ailleurs. Rechargez l’analyse.")
        _atomic_write(folder / "variables.json", updated.model_dump_json(indent=2).encode())


def tag_audit(frame: pd.DataFrame, dictionary: Dictionary) -> pd.DataFrame:
    rows = []
    for c, tag in dictionary.tags.items():
        if c not in frame:
            continue
        raw = frame[c]
        quantitative = tag.role in QUANTITATIVE
        values = pd.to_numeric(raw, errors="coerce").astype(float) if quantitative else raw
        valid = np.isfinite(values) if quantitative else raw.notna()
        outside = pd.Series(False, index=raw.index)
        if quantitative:
            if tag.low is not None:
                outside |= values < tag.low
            if tag.high is not None:
                outside |= values > tag.high
        rows.append(
            {
                "Variable": c,
                "Rôle": tag.role,
                "Unité": tag.unit,
                "Présentes": int(valid.sum()),
                "Absentes ou invalides": int((~valid).sum()),
                "Hors limites": int((valid & outside).sum()),
            }
        )
    return pd.DataFrame(rows)


def cohort_key(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256(repr(tuple(frame.columns)).encode())
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def archive_result(folder: Path, snapshot: dict[str, object]) -> Path:
    """Store the displayed result idempotently. Names are independent of input paths."""
    payload = json.dumps(
        snapshot, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2
    ).encode()
    path = folder / ("resultat-" + hashlib.sha256(payload).hexdigest() + ".json")
    with analysis_write_lock(folder):
        if not path.exists():
            _atomic_write(path, payload)
        elif path.read_bytes() != payload:
            raise ValueError("Le fichier existant a changé. Vérifiez son contenu.")
    return path
