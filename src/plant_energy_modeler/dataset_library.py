"""Immutable input files shared between PlantMV projects."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from tempfile import TemporaryDirectory

from plant_energy_modeler.dataset_validation import (
    SQLITE_FORMATS,
    TABLE_FORMATS,
    check_dataset,
    require_dataset,
)
from plant_energy_modeler.errors import ConfigurationError

LIBRARY_PREFIX = "@data/"
DATA_FORMATS = TABLE_FORMATS | SQLITE_FORMATS


def data_directory() -> Path:
    configured = os.environ.get("PLANTMV_DATA_DIR")
    return (
        Path(configured).expanduser()
        if configured
        else Path(__file__).resolve().parents[2] / "data"
    ).resolve()


def library_reference(path: Path) -> str | None:
    try:
        relative = path.resolve().relative_to(data_directory())
    except ValueError:
        return None
    return LIBRARY_PREFIX + relative.as_posix()


def resolve_reference(reference: str) -> Path:
    relative = reference.removeprefix(LIBRARY_PREFIX)
    parts = PurePosixPath(relative).parts
    if (
        not reference.startswith(LIBRARY_PREFIX)
        or not parts
        or ".." in parts
        or relative.startswith("/")
        or "\\" in relative
        or PureWindowsPath(relative).drive
        or relative != "/".join(parts)
    ):
        raise ConfigurationError("Référence de bibliothèque invalide.")
    root = data_directory()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ConfigurationError("Le fichier doit se trouver dans le dossier data.")
    return path


def _files(formats: frozenset[str]) -> list[Path]:
    root = data_directory()
    return sorted(
        (
            p
            for p in root.rglob("*")
            if p.suffix.lower() in formats and p.is_file() and p.resolve().is_relative_to(root)
        ),
        key=lambda p: (p.as_posix().casefold(), p.as_posix()),
    )


def library_catalog() -> tuple[list[Path], dict[Path, str]]:
    valid = []
    invalid = {}
    for path in _files(DATA_FORMATS):
        result = check_dataset(path)
        if result.error:
            invalid[path] = result.error
        else:
            valid.append(path)
    return valid, invalid


def import_dataset(name: str, content: bytes) -> Path:
    """Reuse identical files even under another name. Keep distinct contents as versions."""
    from plant_energy_modeler.analysis_catalog import analysis_write_lock
    from plant_energy_modeler.workbench import _atomic_write

    basename = PureWindowsPath(name).name
    suffix = Path(basename).suffix.lower()
    if not content:
        raise ConfigurationError(
            f"Le fichier « {basename} » est vide. Exportez les données puis réessayez."
        )
    if suffix not in DATA_FORMATS:
        raise ConfigurationError(
            "Format non pris en charge. Choisissez un CSV, XLSX, Parquet ou SQLite."
        )
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "-", Path(basename).stem).strip(" .") or "source"
    if PureWindowsPath(stem).is_reserved():
        stem = "_" + stem
    root = data_directory()
    digest = hashlib.sha256(content).hexdigest()
    with TemporaryDirectory() as staging:
        staged = Path(staging) / f"{stem}{suffix}"
        staged.write_bytes(content)
        require_dataset(staged)
    with analysis_write_lock(root):
        for existing in _files(SQLITE_FORMATS if suffix in SQLITE_FORMATS else frozenset({suffix})):
            if existing.stat().st_size == len(content):
                with existing.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() == digest:
                        return existing
        destination = root / f"{stem}{suffix}"
        number = 0
        while os.path.lexists(destination):
            number += 1
            version = digest[:12] if number == 1 else f"{digest[:12]}-{number}"
            destination = root / f"{stem}-{version}{suffix}"
        _atomic_write(destination, content)
        return destination
