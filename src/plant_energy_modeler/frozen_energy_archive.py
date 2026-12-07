"""Read the declarative daily energy package and keep its data in the chosen project."""

import hashlib
import json
import re
from collections.abc import Collection
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo
from zlib import error as ZlibError

import pandas as pd

from plant_energy_modeler.errors import IngestionError
from plant_energy_modeler.frozen_energy import evaluate_frozen_energy, validate_frozen_definition
from plant_energy_modeler.workbench import _atomic_write

_DEFINITION = "modeles/modeles.json"
_FILTERS = "modeles/filtres.json"
_SAVED_PATH = Path("modele_energetique") / "paquet.zip"
_MAX_MEMBER = 32 * 1024 * 1024


@dataclass(frozen=True)
class FrozenEnergyArchive:
    spec: dict[str, Any]
    filters: dict[str, Any]
    reference: pd.DataFrame
    followup: pd.DataFrame
    comparison: pd.DataFrame | None


def _member_bytes(source: ZipFile, member: ZipInfo) -> bytes:
    if member.file_size > _MAX_MEMBER:
        raise IngestionError(f"Le fichier {member.filename} dépasse 32 Mio.")
    with source.open(member) as stream:
        return stream.read(_MAX_MEMBER + 1)


def _read_members(archive: bytes | Path) -> dict[str, bytes]:
    try:
        with ZipFile(BytesIO(archive) if isinstance(archive, bytes) else archive) as source:
            files = [item for item in source.infolist() if not item.is_dir()]
            roots = [
                item.filename.removesuffix(_DEFINITION)
                for item in files
                if item.filename == _DEFINITION or item.filename.endswith("/" + _DEFINITION)
            ]
            if len(roots) != 1:
                raise IngestionError(f"Le ZIP doit contenir exactement un fichier {_DEFINITION}.")
            root = roots[0]
            entries: dict[str, ZipInfo] = {}
            duplicates = set()
            for item in files:
                if not item.filename.startswith(root):
                    continue
                name = item.filename.removeprefix(root)
                if name in entries:
                    duplicates.add(name)
                entries[name] = item
            reference, followup, comparison = _table_names(entries.keys())
            wanted = [_DEFINITION, _FILTERS, reference, followup]
            wanted.extend(name for name in (comparison, "SHA256SUMS.txt") if name in entries)
            if _FILTERS not in entries:
                raise IngestionError(f"Le fichier {_FILTERS} manque dans le paquet.")
            for name in wanted:
                if name in duplicates:
                    raise IngestionError(f"Le fichier {name} apparaît plusieurs fois dans le ZIP.")
            members = {name: _member_bytes(source, entries[name]) for name in wanted}
    except (BadZipFile, OSError, NotImplementedError, RuntimeError, EOFError, ZlibError) as exc:
        raise IngestionError(f"Impossible de lire le paquet ZIP ({exc}).") from exc
    if "SHA256SUMS.txt" in members:
        try:
            lines = members.pop("SHA256SUMS.txt").decode("utf-8-sig").splitlines()
        except UnicodeError as exc:
            raise IngestionError("Le manifeste SHA256SUMS.txt doit être en UTF-8.") from exc
        checksums = {}
        for line in lines:
            match = re.fullmatch(r"([0-9a-fA-F]{64})\s+\*?(.+)", line)
            if match:
                checksums[match[2]] = match[1].lower()
        for name, content in members.items():
            if checksums.get(name) != hashlib.sha256(content).hexdigest():
                raise IngestionError(
                    f"Empreinte SHA-256 incorrecte ou absente pour {name} dans le manifeste."
                )
    return members


def _table_names(names: Collection[str]) -> tuple[str, str, str]:
    def required(template: str) -> str:
        pattern = re.escape(template).replace("AAAA", "[0-9]{4}")
        matches = [name for name in names if re.fullmatch(pattern, name)]
        if len(matches) != 1:
            raise IngestionError(f"Le paquet doit contenir un seul fichier {template}.")
        return matches[0]

    reference = required("donnees/reference_AAAA_quotidienne.csv")
    followup = required("donnees/suivi_AAAA_quotidien.csv")
    year = followup.split("_")[1]
    return reference, followup, f"resultats/comparatif_suivi_{year}.csv"


def _decode(members: dict[str, bytes]) -> FrozenEnergyArchive:
    reference, followup, comparison = _table_names(members.keys())
    try:
        spec = json.loads(members[_DEFINITION])
        filters = json.loads(members[_FILTERS])
        if not isinstance(spec, dict) or not isinstance(filters, dict):
            raise IngestionError(
                "La définition du modèle et ses filtres doivent être des objets JSON."
            )
        validate_frozen_definition(spec, filters)

        def read_period(name: str, expected: int | None) -> pd.DataFrame:
            table = pd.read_csv(BytesIO(members[name]))
            if table.empty or (expected is not None and len(table) != expected):
                raise IngestionError(f"Nombre de journées incohérent dans {name} ({len(table)}).")
            return table

        return FrozenEnergyArchive(
            spec,
            filters,
            read_period(reference, filters["reference"].get("n_days_calendar")),
            read_period(followup, filters["followup_archive"].get("days")),
            pd.read_csv(BytesIO(members[comparison])) if comparison in members else None,
        )
    except (ValueError, KeyError, UnicodeError) as exc:
        raise IngestionError(
            f"Fichier de données ou de définition illisible dans le paquet ({exc})."
        ) from exc


def load_energy_archive(archive: bytes | Path) -> FrozenEnergyArchive:
    return _decode(_read_members(archive))


def saved_energy_archive(project: Path) -> Path | None:
    path = project / _SAVED_PATH
    return path if path.is_file() else None


def save_energy_archive(project: Path, filename: str, data: bytes) -> Path:
    """Validate both periods before atomically replacing the project's data-only copy."""
    if Path(filename).suffix.lower() != ".zip":
        raise IngestionError("Choisissez un paquet au format ZIP.")
    members = _read_members(data)
    package = _decode(members)
    for model in package.spec["models"]:
        evaluate_frozen_energy(
            package.reference, package.spec, package.filters, model, period="reference"
        )
        evaluate_frozen_energy(
            package.followup, package.spec, package.filters, model, period="followup"
        )
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as destination:
        for name, content in members.items():
            destination.writestr(name, content)
    path = project / _SAVED_PATH
    _atomic_write(path, output.getvalue())
    return path
