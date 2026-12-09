"""Read a two-table SQLite historian and save reproducible, wide observation extracts."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import Field, field_serializer, model_validator

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import IngestionError
from plant_energy_modeler.workbench import _atomic_write, _safe_source_name


class HistorianMapping(StrictModel):
    variables_table: str = "VAR_Description"
    variable_id: str = "ID"
    variable_name: str = "VariableName"
    description: str | None = "Description"
    tag: str | None = "Tag"
    unit: str | None = "Units"
    data_table: str = "Data"
    data_variable: str = "VariableID"
    timestamp: str = "DateTimeValue"
    value: str = "ValueData"


class HistorianQuery(StrictModel):
    schema_version: Literal["0.1"] = "0.1"
    database: Path
    mapping: HistorianMapping = Field(default_factory=HistorianMapping)
    variables: list[str] = Field(min_length=1)
    start: datetime
    end: datetime
    method: Literal["native", "nearest", "mean"] = "nearest"
    position: Literal["before", "after"] = "before"
    minutes: int = Field(default=1, ge=1)

    @field_serializer("database", when_used="json")
    def serialize_database(self, database: Path) -> str:
        return database.as_posix()

    @model_validator(mode="after")
    def validate_selection(self) -> HistorianQuery:
        if self.start.tzinfo is not None or self.end.tzinfo is not None:
            raise ValueError("Utilisez les heures locales enregistrées dans la base.")
        if self.end < self.start:
            raise ValueError("La fin de la période doit suivre son début.")
        if len(set(self.variables)) != len(self.variables):
            raise ValueError("La sélection contient des noms de variables répétés.")
        return self


@dataclass(frozen=True)
class HistorianCatalog:
    variables: pd.DataFrame
    first: datetime
    last: datetime
    separator: str


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


@contextmanager
def _read(path: Path) -> Iterator[sqlite3.Connection]:
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("PRAGMA query_only = ON")
            db.execute("PRAGMA trusted_schema = OFF")
            db.execute("BEGIN")
            yield db
    except (OSError, sqlite3.Error) as exc:
        raise IngestionError(f"Lecture de la base SQLite impossible ({exc}).") from exc


def _tables(db: sqlite3.Connection) -> dict[str, list[str]]:
    tables = db.execute(
        "SELECT name FROM pragma_table_list WHERE schema='main' "
        "AND type='table' AND substr(name,1,7)<>'sqlite_' ORDER BY name"
    )
    return {
        name: [row[0] for row in db.execute("SELECT name FROM pragma_table_info(?)", (name,))]
        for (name,) in tables
    }


def historian_tables(path: Path) -> dict[str, list[str]]:
    with _read(path) as db:
        return _tables(db)


def _catalog(db: sqlite3.Connection, m: HistorianMapping) -> HistorianCatalog:
    tables = _tables(db)
    for table, fields in (
        (m.variables_table, [m.variable_id, m.variable_name, m.description, m.tag, m.unit]),
        (m.data_table, [m.data_variable, m.timestamp, m.value]),
    ):
        if table not in tables or any(f not in tables[table] for f in fields if f is not None):
            raise IngestionError(f"Vérifiez les champs associés à la table « {table} ».")
    select = ", ".join(
        _quote(column) if column else "NULL"
        for column in [m.variable_id, m.variable_name, m.description, m.tag, m.unit]
    )
    rows = db.execute(
        f"SELECT {select} FROM {_quote(m.variables_table)} ORDER BY {_quote(m.variable_id)}"
    )
    variables = pd.DataFrame.from_records(
        rows.fetchall(), columns=["ID", "Variable", "Description", "Tag", "Unité"]
    )
    for field in ["Variable", "ID"]:
        values = variables[field]
        if variables.empty or values.isna().any() or values.duplicated().any():
            raise IngestionError(f"Le dictionnaire doit contenir des valeurs {field} uniques.")
    if any(not isinstance(v, str) or not v.strip() or v == "Time" for v in variables["Variable"]):
        raise IngestionError("Chaque variable doit avoir un nom textuel distinct de « Time ».")
    # Separate extrema use SQLite's index min/max optimization for a live refresh.
    table, stamp = _quote(m.data_table), _quote(m.timestamp)
    first, last = (
        db.execute(f"SELECT {fn}({stamp}) FROM {table}").fetchone()[0] for fn in ["MIN", "MAX"]
    )
    try:
        lower, upper = datetime.fromisoformat(first), datetime.fromisoformat(last)
        sep = first[10]
        if sep not in (" ", "T") or last[10] != sep or lower.tzinfo or upper.tzinfo:
            raise ValueError
    except (ValueError, TypeError, IndexError) as exc:
        raise IngestionError(
            "Le champ de temps doit contenir des dates ISO locales avec heure."
        ) from exc
    return HistorianCatalog(variables.set_index("Variable"), lower, upper, sep)


def historian_catalog(path: Path, mapping: HistorianMapping) -> HistorianCatalog:
    with _read(path) as db:
        return _catalog(db, mapping)


def _bound(value: datetime, sep: str) -> str:
    if value.microsecond:
        return value.isoformat(sep=sep, timespec="microseconds").rstrip("0")
    return value.isoformat(sep=sep, timespec="seconds")


def read_historian(query: HistorianQuery, *, rolling: bool = False) -> pd.DataFrame:
    """Return Time and the selected columns, using source-local time and no interpolation."""
    m = query.mapping
    with _read(query.database) as db:
        catalog = _catalog(db, m)
        if any(name not in catalog.variables.index for name in query.variables):
            raise IngestionError("Une variable sélectionnée est absente du dictionnaire SQLite.")
        ids = catalog.variables.loc[query.variables, "ID"].tolist()
        start, end = query.start, query.end
        if rolling:
            shift = catalog.last - query.end
            if query.method != "native":
                # Keep the original sampling grid when new readings arrive between ticks.
                step = timedelta(minutes=query.minutes)
                shift = (shift // step) * step
            start, end = start + shift, end + shift
        fields = ", ".join(_quote(field) for field in [m.timestamp, m.data_variable, m.value])
        stamp, tag = _quote(m.timestamp), _quote(m.data_variable)
        sql = (
            f"SELECT {fields} FROM {_quote(m.data_table)} WHERE {stamp} >= ? AND {stamp} < ? "
            f"AND {tag} IN ({','.join('?' for _ in ids)})"
        )
        params = [
            _bound(start, catalog.separator),
            _bound(end + timedelta(microseconds=1), catalog.separator),
            *ids,
        ]
        records = pd.DataFrame.from_records(
            db.execute(sql, params), columns=["Time", "ID", "value"]
        )
    if records.empty:
        raise IngestionError("Aucune mesure ne correspond aux variables et à la période choisies.")
    try:
        records["Time"] = pd.to_datetime(records["Time"], format="ISO8601", errors="raise")
        records["value"] = pd.to_numeric(records["value"], errors="raise").astype(float)
    except (ValueError, TypeError) as exc:
        raise IngestionError("Vérifiez le type des champs de temps et de valeur.") from exc
    if records.duplicated(["Time", "ID"]).any():
        raise IngestionError("Plusieurs mesures ont le même horodatage pour une variable.")
    if query.method == "native":
        wide = records.pivot(index="Time", columns="ID", values="value")
    else:
        interval = pd.Timedelta(query.minutes, unit="min")
        offsets = records["Time"] - start
        # Nearest-before uses (t - interval, t], nearest-after uses [t, t + interval).
        buckets = -((-offsets) // interval) if query.position == "before" else offsets // interval
        records["bin"] = start + buckets * interval
        if query.method == "mean":
            wide = records.groupby(["bin", "ID"])["value"].mean().unstack("ID")
        else:
            ordered = records.sort_values("Time", kind="stable")
            selected = ordered.drop_duplicates(
                ["bin", "ID"], keep="last" if query.position == "before" else "first"
            )
            wide = selected.pivot(index="bin", columns="ID", values="value")
        wide = wide.reindex(pd.date_range(start, end, freq=interval))
    wide = wide.sort_index().reindex(columns=ids)
    wide.columns = query.variables
    frame = wide.rename_axis("Time").reset_index()
    units = catalog.variables.loc[query.variables, "Unité"].dropna()
    frame.attrs["plantmv_units"] = {
        name: str(unit) for name, unit in units.items() if str(unit).strip() not in ("", '"')
    }
    return frame


def _active_extract_file(root: Path, database: Path) -> Path:
    from plant_energy_modeler.dataset_library import library_reference

    ref = library_reference(database) or str(database.resolve())
    return root / "sqlite" / ("active-" + hashlib.sha256(ref.encode()).hexdigest() + ".txt")


def current_extract(root: Path, database: Path) -> Path | None:
    pointer = _active_extract_file(root, database)
    if not pointer.is_file():
        return None
    name = pointer.read_text(encoding="utf-8")
    directory = (root / "sqlite" / "extracts").resolve()
    path = (directory / name).resolve()
    return path if path.parent == directory and path.is_file() else None


def _store_extract(root: Path, name: str, frame: pd.DataFrame) -> Path:
    buffer = BytesIO()
    frame.to_parquet(buffer, index=False)
    payload = buffer.getvalue()
    path = root / "sqlite" / "extracts" / _safe_source_name(name, payload)
    if not path.exists():
        _atomic_write(path, payload)
    return path


def save_table_extract(root: Path, database: Path, table: str) -> Path:
    with _read(database) as db:
        if table not in _tables(db):
            raise IngestionError("Choisissez une table de la base sélectionnée.")
        frame = pd.read_sql_query(f"SELECT * FROM {_quote(table)}", db)
    if frame.empty:
        raise IngestionError("La table est vide.")
    # SQLite permits several storage types in a single column. Preserve their text
    # representation when that column cannot be represented as one Parquet type.
    for column in frame.select_dtypes(include="object"):
        if frame[column].dropna().map(type).nunique() > 1:
            frame[column] = frame[column].astype("string")
    source = _store_extract(root, f"{database.stem}-{table}.parquet", frame)
    _atomic_write(_active_extract_file(root, database), source.name.encode())
    return source


def save_historian_extract(root: Path, query: HistorianQuery) -> tuple[Path, pd.DataFrame]:
    frame = read_historian(query)
    database = query.database.resolve()
    from plant_energy_modeler.dataset_library import library_reference

    reference = library_reference(database)
    if reference:
        database = Path(reference)
    elif database.is_relative_to(root.resolve()):
        database = database.relative_to(root.resolve())
    stored = query.model_copy(update={"database": database})
    config = stored.model_dump_json(indent=2).encode("utf-8")
    identifier = hashlib.sha256(config).hexdigest()[:12]
    source = _store_extract(root, f"{database.stem}-{identifier}.parquet", frame)
    _atomic_write(root / "sqlite" / f"{source.name}.json", config)
    _atomic_write(_active_extract_file(root, query.database), source.name.encode())
    return source, frame


def database_revision(path: Path) -> tuple[int, ...]:
    """Include the WAL so uncheckpointed samples are visible to an open dashboard."""
    revision: list[int] = []
    for file in (path, path.with_name(path.name + "-wal")):
        try:
            stat = file.stat()
        except FileNotFoundError:
            if file == path:
                raise
            continue
        revision.extend((stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size))
    return tuple(revision)


def historian_live_loader(root: Path, source: Path) -> Callable[[], pd.DataFrame] | None:
    """Re-read a registered database over a sliding window of the extraction's duration."""
    config = root / "sqlite" / f"{source.name}.json"
    if not config.is_file() or source.resolve().parent not in {
        (root / "source").resolve(),
        (root / "sqlite/extracts").resolve(),
    }:
        return None

    previous: tuple[bytes, tuple[int, ...]] | None = None
    cached: pd.DataFrame | None = None

    def load() -> pd.DataFrame:
        nonlocal previous, cached
        try:
            payload = config.read_bytes()
            stored = HistorianQuery.model_validate_json(payload)
            from plant_energy_modeler.dataset_library import LIBRARY_PREFIX, resolve_reference

            pointer = stored.database.as_posix()
            database = (
                resolve_reference(pointer)
                if pointer.startswith(LIBRARY_PREFIX)
                else root / stored.database
            )
            revision = (payload, database_revision(database))
        except (OSError, ValueError) as exc:
            raise IngestionError(f"Impossible de relire la configuration SQLite ({exc}).") from exc
        if previous != revision or cached is None:
            cached = read_historian(stored.model_copy(update={"database": database}), rolling=True)
            previous = revision
        return cached.copy()

    return load
