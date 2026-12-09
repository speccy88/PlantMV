# ruff: noqa: RUF001
"""Validate project inputs with the readers used by PlantMV, retaining diagnostics."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd

from plant_energy_modeler.config import CsvOptions
from plant_energy_modeler.errors import ConfigurationError

TABLE_FORMATS = frozenset({".csv", ".xlsx", ".parquet"})
SQLITE_FORMATS = frozenset({".db", ".sqlite", ".sqlite3"})


@dataclass(frozen=True)
class DatasetCheck:
    error: str = ""
    sheets: tuple[str, ...] = ()
    notices: tuple[str, ...] = ()
    delimiter: str = ","
    decimal: str = "."

    def csv_options(self) -> CsvOptions:
        return CsvOptions(delimiter=self.delimiter, decimal=self.decimal)


def _header(values: Iterable[object]) -> None:
    seen: dict[str, int] = {}
    for position, value in enumerate(values, 1):
        name = str(value).strip() if pd.notna(value) else ""
        if not name:
            raise ValueError(f"Colonne {position} sans nom. Complétez la ligne d’en-tête.")
        if name in seen:
            raise ValueError(
                f"Les colonnes {seen[name]} et {position} portent le nom « {name} ». "
                "Donnez-leur des noms distincts."
            )
        seen[name] = position
    if not seen:
        raise ValueError("Ajoutez une ligne d’en-tête avec les noms des colonnes.")


def _csv(path: Path) -> DatasetCheck:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        first = next((line for line in stream if line.strip()), "")
        try:
            delimiter = csv.Sniffer().sniff(first, delimiters=",;\t|").delimiter
        except csv.Error:
            delimiter = ","
        stream.seek(0)
        rows = csv.reader(stream, delimiter=delimiter, strict=True)
        header = next((row for row in rows if row), [])
        _header(header)
        count = 0
        for row in rows:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(
                    f"Ligne {rows.line_num} : {len(row)} champs pour {len(header)} colonnes. "
                    "Corrigez les séparateurs ou les guillemets."
                )
            if any("\x00" in value for value in row):
                raise ValueError(f"Ligne {rows.line_num} : caractère nul dans le texte.")
            count += 1
        if not count:
            raise ValueError("Ajoutez au moins une ligne de données sous les en-têtes.")
    decimal = "," if delimiter == ";" else "."
    frame = pd.read_csv(path, sep=delimiter, decimal=decimal)
    if frame.empty:
        raise ValueError("Ajoutez au moins une observation.")
    return DatasetCheck(delimiter=delimiter, decimal=decimal)


def _excel(path: Path) -> DatasetCheck:
    sheets, notices = [], []
    with pd.ExcelFile(path, engine="openpyxl") as book:
        for sheet in book.sheet_names:
            try:
                frame = book.parse(sheet, header=None)
                if len(frame) < 2:
                    raise ValueError("Ajoutez un en-tête et au moins une observation.")
                _header(frame.iloc[0])
                sheets.append(sheet)
            except Exception as exc:
                notices.append(f"Onglet « {sheet} » — {exc}")
    if not sheets:
        raise ValueError("Aucun onglet exploitable. " + " ".join(notices))
    return DatasetCheck(sheets=tuple(sheets), notices=tuple(notices))


def _sqlite(path: Path) -> DatasetCheck:
    from plant_energy_modeler.exercise_sqlite import _quote, _read, _tables

    with _read(path) as db:
        result = db.execute("PRAGMA quick_check").fetchone()
        if result != ("ok",):
            raise ValueError(f"Contrôle d’intégrité SQLite en échec ({result}).")
        tables = tuple(
            name
            for name in _tables(db)
            if db.execute(f"SELECT 1 FROM {_quote(name)} LIMIT 1").fetchone()
        )
    if not tables:
        raise ValueError("Ajoutez au moins une table contenant des observations.")
    return DatasetCheck(sheets=tables)


@lru_cache(maxsize=512)
def _validate(path: Path, revision: tuple[int, ...]) -> DatasetCheck:
    suffix = path.suffix.lower()
    try:
        if path.stat().st_size == 0:
            raise ValueError("Le fichier est vide.")
        if suffix == ".csv":
            return _csv(path)
        if suffix == ".xlsx":
            return _excel(path)
        if suffix in SQLITE_FORMATS:
            return _sqlite(path)
        if suffix != ".parquet":
            raise ValueError("Choisissez un fichier CSV, XLSX, Parquet ou SQLite.")
        frame = pd.read_parquet(path, engine="pyarrow")
        _header(frame.columns)
        if frame.empty:
            raise ValueError("Ajoutez au moins une observation.")
        return DatasetCheck()
    except Exception as exc:
        advice = {
            ".csv": "Enregistrez le tableau en CSV UTF-8 avec un séparateur cohérent.",
            ".xlsx": "Ouvrez le classeur dans Excel ou LibreOffice et réenregistrez-le en XLSX.",
            ".parquet": "Vérifiez le fichier et réexportez le tableau au format Parquet.",
        }.get(suffix, "Exportez une sauvegarde SQLite autonome avec ses tables et ses données.")
        detail = str(exc)
        if isinstance(exc, UnicodeDecodeError):
            detail = f"Le texte contient une séquence invalide pour l’encodage {exc.encoding}."
        elif "openpyxl.styles.fills.Fill" in detail:
            detail = "Le classeur contient un style de remplissage Excel illisible."
        return DatasetCheck(error=f"{detail} {advice}")


def check_dataset(path: Path) -> DatasetCheck:
    from plant_energy_modeler.exercise_sqlite import database_revision

    try:
        revision = (
            database_revision(path)
            if path.suffix.lower() in SQLITE_FORMATS
            else ((stat := path.stat()).st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        )
        return _validate(path.resolve(), revision)
    except OSError as exc:
        return DatasetCheck(error=f"Fichier inaccessible ({exc}). Vérifiez son emplacement.")


def require_dataset(path: Path) -> DatasetCheck:
    check = check_dataset(path)
    if check.error:
        raise ConfigurationError(f"Fichier « {path.name} » inutilisable. {check.error}")
    return check
