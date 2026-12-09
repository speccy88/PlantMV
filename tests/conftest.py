from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import pytest

from plant_energy_modeler.config import PreparationRecipe


@pytest.fixture
def frozen_energy_zip() -> bytes:
    from frozen_energy_sample import frozen_energy_sample

    spec, filters, reference, followup = frozen_energy_sample()
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        archive.writestr("Exemple/modeles/modeles.json", json.dumps(spec))
        archive.writestr("Exemple/modeles/filtres.json", json.dumps(filters))
        archive.writestr(
            "Exemple/donnees/reference_2025_quotidienne.csv", reference.to_csv(index=False)
        )
        archive.writestr("Exemple/donnees/suivi_2026_quotidien.csv", followup.to_csv(index=False))
        archive.writestr("Exemple/notes.txt", "Exemple de pièce jointe hors calcul.")
    return buffer.getvalue()


@pytest.fixture
def recipe_factory():
    def make(
        path: Path,
        *,
        source_format: str = "csv",
        frequency: str = "hourly",
        quantity_kind: str = "interval_average_power",
        timestamp_role: str = "interval_start",
        source_unit: str = "MW",
        source_timezone: str | None = "UTC",
        plant_timezone: str = "America/Toronto",
        plant_day_start: str = "00:00",
        nominal_interval_minutes: float | None = 60,
        last_interval_policy: str = "use_nominal_if_configured",
        maximum_gap_minutes: float | None = 120,
        process_columns: list[str] | None = None,
        process_operations: dict[str, str] | None = None,
        interval_end_column: str | None = None,
        duplicate_policy: str = "error",
        duplicate_aggregation: str | None = None,
        ambiguous_time_policy: str = "raise",
        nonexistent_time_policy: str = "raise",
        completeness_threshold: float = 0.95,
        drop_incomplete_periods: bool = False,
    ) -> PreparationRecipe:
        process_columns = process_columns or []
        process_operations = process_operations or {}
        data: dict[str, Any] = {
            "path": str(path),
            "format": source_format,
            "sheet": "Data" if source_format == "xlsx" else None,
            "csv_options": (
                {"delimiter": ",", "encoding": "utf-8", "decimal": ".", "header_row": 0}
                if source_format == "csv"
                else None
            ),
            "timestamp_column": "timestamp",
            "target_column": "target",
            "process_columns": process_columns,
        }
        payload = {
            "schema_version": "0.1",
            "project_name": "test",
            "created_at": "2026-08-29T00:00:00Z",
            "application_version": "test",
            "data": data,
            "time": {
                "source_timezone": source_timezone,
                "plant_timezone": plant_timezone,
                "ambiguous_time_policy": ambiguous_time_policy,
                "nonexistent_time_policy": nonexistent_time_policy,
                "plant_day_start": plant_day_start,
            },
            "target": {
                "quantity_kind": quantity_kind,
                "timestamp_role": timestamp_role,
                "source_unit": source_unit,
                "interval_end_column": interval_end_column,
                "nominal_interval_minutes": nominal_interval_minutes,
                "last_interval_policy": last_interval_policy,
            },
            "aggregation": {
                "frequency": frequency,
                "completeness_threshold": completeness_threshold,
                "process_aggregations": [
                    {
                        "column": column,
                        "operation": process_operations.get(column, "mean"),
                        "unit_label": None,
                    }
                    for column in process_columns
                ],
            },
            "quality": {
                "duplicate_policy": duplicate_policy,
                "duplicate_aggregation": duplicate_aggregation,
                "negative_energy_policy": "flag",
                "maximum_gap_minutes": maximum_gap_minutes,
                "drop_incomplete_periods": drop_incomplete_periods,
            },
        }
        return PreparationRecipe.model_validate(payload)

    return make


@pytest.fixture
def write_csv(tmp_path: Path):
    def write(frame: pd.DataFrame, name: str = "source.csv") -> Path:
        path = tmp_path / name
        frame.to_csv(path, index=False)
        return path

    return write


@pytest.fixture
def prepared_frame_factory():
    def make(
        *,
        periods: int = 6,
        start: str = "2026-01-01T00:00:00Z",
        timezone: str = "America/Toronto",
        **columns: list[object],
    ) -> pd.DataFrame:
        starts = pd.date_range(start, periods=periods, freq="h", tz="UTC")
        frame = pd.DataFrame(
            {
                "period_start_utc": starts,
                "period_end_utc": starts + np.timedelta64(1, "h"),
                "period_start_local": starts.tz_convert(timezone),
                "target_energy_mwh": [10.0] * periods,
                "valid_duration_hours": [1.0] * periods,
                "expected_duration_hours": [1.0] * periods,
                "coverage_fraction": [1.0] * periods,
                "source_row_count": [1] * periods,
                "is_complete": [True] * periods,
            }
        )
        for name, values in columns.items():
            if len(values) != periods:
                raise ValueError(f"column {name} has {len(values)} values, expected {periods}")
            frame[name] = values
        return frame

    return make


@pytest.fixture(autouse=True)
def isolated_data_library(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PLANTMV_DATA_DIR", str(tmp_path_factory.mktemp("dataset-library")))
