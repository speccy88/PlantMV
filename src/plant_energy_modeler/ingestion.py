"""File loading and non-destructive numeric parsing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from zipfile import BadZipFile

import pandas as pd

from plant_energy_modeler.config import CsvOptions, DataSourceConfig, SourceFormat, TargetConfig
from plant_energy_modeler.errors import IngestionError


@dataclass(frozen=True)
class IngestionStats:
    source_rows: int
    invalid_target_rows: int
    invalid_process_values: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class LoadedSource:
    frame: pd.DataFrame
    stats: IngestionStats


@dataclass(frozen=True)
class SourceVariable:
    column: str
    alias: str
    description: str
    unit: str


@dataclass(frozen=True)
class SourcePreview:
    """A bounded source preview used before column mapping is configured."""

    path: Path
    format: SourceFormat
    sheet_names: tuple[str, ...]
    selected_sheet: str | None
    columns: tuple[str, ...]
    dtypes: dict[str, str]
    total_row_count: int
    sample: pd.DataFrame
    variables: tuple[SourceVariable, ...] = ()


def list_xlsx_sheets(path: Path) -> tuple[str, ...]:
    """Return workbook sheet names without requiring a complete data recipe."""

    try:
        with pd.ExcelFile(path, engine="openpyxl") as workbook:
            return tuple(str(item) for item in workbook.sheet_names)
    except (OSError, ValueError, TypeError, ImportError, BadZipFile) as exc:
        raise IngestionError(f"Could not inspect XLSX workbook {path}: {exc}") from exc


def _xlsx_variables(
    workbook: pd.ExcelFile, data_sheet: str, data_columns: pd.Index
) -> tuple[SourceVariable, ...]:
    if data_sheet == "Variables" or "Variables" not in workbook.sheet_names:
        return ()
    dictionary = workbook.parse("Variables")
    if not {"Nom", "Name"}.issubset(dictionary.columns):
        return ()
    matching = dictionary.loc[dictionary["Nom"].isin(data_columns)].drop_duplicates(
        subset="Nom", keep=False
    )
    units = next((name for name in ("Units", "Unit", "Unité") if name in matching), "Units")
    entries = matching.reindex(columns=["Nom", "Name", "Description", units]).fillna("")
    return tuple(
        SourceVariable(str(column), str(alias), str(description), str(unit).strip())
        for column, alias, description, unit in entries.itertuples(index=False, name=None)
    )


def read_xlsx_variables(
    path: Path, sheet: str, data_columns: pd.Index
) -> tuple[SourceVariable, ...]:
    """Read a workbook's variable dictionary without reloading its measurements."""

    try:
        with pd.ExcelFile(path, engine="openpyxl") as workbook:
            return _xlsx_variables(workbook, sheet, data_columns)
    except (OSError, ValueError, TypeError, ImportError, BadZipFile) as exc:
        raise IngestionError(f"Could not read the variable dictionary in {path}: {exc}") from exc


def preview_source(
    path: Path,
    source_format: SourceFormat,
    *,
    sheet: str | None = None,
    csv_options: CsvOptions | None = None,
    row_limit: int = 50,
) -> SourcePreview:
    """Read a bounded mapping preview for CSV/XLSX/Parquet before target semantics exist."""

    if row_limit < 1:
        raise IngestionError("Source preview row_limit must be positive")
    if not path.is_file():
        raise IngestionError(f"Source file does not exist: {path}")
    sheet_names: tuple[str, ...] = ()
    variables: tuple[SourceVariable, ...] = ()
    selected_sheet = sheet
    try:
        if source_format == SourceFormat.CSV:
            options = csv_options or CsvOptions()
            frame = pd.read_csv(
                path,
                sep=options.delimiter,
                encoding=options.encoding,
                decimal=options.decimal,
                header=options.header_row,
            )
        elif source_format == SourceFormat.XLSX:
            with pd.ExcelFile(path, engine="openpyxl") as workbook:
                sheet_names = tuple(workbook.sheet_names)
                if not sheet_names:
                    raise IngestionError(f"XLSX workbook contains no sheets: {path}")
                selected_sheet = selected_sheet or sheet_names[0]
                if selected_sheet not in sheet_names:
                    raise IngestionError(
                        f"Unknown XLSX sheet {selected_sheet!r}; available={list(sheet_names)}"
                    )
                frame = workbook.parse(selected_sheet)
                variables = _xlsx_variables(workbook, selected_sheet, frame.columns)
        elif source_format == SourceFormat.PARQUET:
            frame = pd.read_parquet(path, engine="pyarrow")
        else:  # pragma: no cover - SourceFormat is exhaustive
            raise IngestionError(f"Unsupported source format: {source_format}")
    except IngestionError:
        raise
    except (OSError, ValueError, TypeError, ImportError, BadZipFile) as exc:
        raise IngestionError(
            f"Could not preview {source_format.value} source {path}: {exc}"
        ) from exc
    columns = tuple(str(column) for column in frame.columns)
    if len(columns) != len(set(columns)):
        raise IngestionError("Source preview requires unique column names")
    return SourcePreview(
        path=path,
        format=source_format,
        sheet_names=sheet_names,
        selected_sheet=selected_sheet,
        columns=columns,
        dtypes={str(column): str(dtype) for column, dtype in frame.dtypes.items()},
        total_row_count=len(frame),
        sample=frame.head(row_limit).copy(deep=True),
        variables=variables,
    )


def read_source_frame(
    path: Path,
    source_format: SourceFormat,
    *,
    sheet: str | None = None,
    csv_options: CsvOptions | None = None,
) -> pd.DataFrame:
    """Read observations without requiring an energy preparation recipe."""

    if not path.is_file():
        raise IngestionError(f"Source file does not exist or is not a file: {path}")
    try:
        if source_format == SourceFormat.CSV:
            options = csv_options or CsvOptions()
            return pd.read_csv(
                path,
                sep=options.delimiter,
                encoding=options.encoding,
                decimal=options.decimal,
                header=options.header_row,
            )
        if source_format == SourceFormat.XLSX:
            return pd.read_excel(
                path, sheet_name=sheet if sheet is not None else 0, engine="openpyxl"
            )
        if source_format == SourceFormat.PARQUET:
            return pd.read_parquet(path, engine="pyarrow")
    except (OSError, ValueError, TypeError, ImportError, BadZipFile) as exc:
        raise IngestionError(f"Could not read {source_format.value} source {path}: {exc}") from exc
    raise IngestionError(f"Unsupported source format: {source_format}")


def _required_columns(data: DataSourceConfig, target: TargetConfig) -> list[str]:
    columns = [data.timestamp_column, data.target_column, *data.process_columns]
    if target.interval_end_column is not None:
        columns.append(target.interval_end_column)
    return columns


def load_source(data: DataSourceConfig, target: TargetConfig) -> LoadedSource:
    """Load configured columns and parse numeric values without filling invalid cells."""

    raw = read_source_frame(data.path, data.format, sheet=data.sheet, csv_options=data.csv_options)
    missing = [column for column in _required_columns(data, target) if column not in raw.columns]
    if missing:
        available = ", ".join(map(str, raw.columns))
        raise IngestionError(
            f"Missing required column(s) in {data.path}: {', '.join(missing)}. "
            f"Available columns: {available}"
        )

    frame = raw.loc[:, _required_columns(data, target)].copy()
    frame["__source_row_id"] = range(len(frame))

    raw_target = frame[data.target_column]
    parsed_target = pd.to_numeric(raw_target, errors="coerce")
    invalid_target = int((raw_target.notna() & parsed_target.isna()).sum())
    frame["__target_numeric"] = parsed_target.astype("float64")

    invalid_process: dict[str, int] = {}
    for column in data.process_columns:
        raw_values = frame[column]
        parsed = pd.to_numeric(raw_values, errors="coerce")
        invalid_process[column] = int((raw_values.notna() & parsed.isna()).sum())
        frame[f"__process_numeric__{column}"] = parsed.astype("float64")

    return LoadedSource(
        frame=frame,
        stats=IngestionStats(
            source_rows=len(frame),
            invalid_target_rows=invalid_target,
            invalid_process_values=invalid_process,
        ),
    )
