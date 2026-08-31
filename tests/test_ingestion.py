from pathlib import Path

import pandas as pd
import pytest

from plant_energy_modeler.errors import IngestionError
from plant_energy_modeler.ingestion import load_source
from plant_energy_modeler.project import prepare


def _logical_fixture() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": [
                timestamp.isoformat()
                for timestamp in pd.date_range("2024-01-01", periods=4, freq="15min", tz="UTC")
            ],
            "target": [4.0, 4.0, 4.0, 4.0],
            "process": [10.0, 20.0, 30.0, 40.0],
        }
    )


@pytest.mark.parametrize("source_format", ["csv", "xlsx", "parquet"])
def test_file_format_parity(source_format: str, recipe_factory, tmp_path: Path) -> None:
    frame = _logical_fixture()
    path = tmp_path / f"source.{source_format}"
    if source_format == "csv":
        frame.to_csv(path, index=False)
    elif source_format == "xlsx":
        frame.to_excel(path, sheet_name="Data", index=False)
    else:
        frame.to_parquet(path, index=False)
    recipe = recipe_factory(
        path,
        source_format=source_format,
        nominal_interval_minutes=15,
        process_columns=["process"],
        process_operations={"process": "time_weighted_mean"},
    )
    result = prepare(recipe)
    assert result.prepared["target_energy_mwh"].tolist() == pytest.approx([4.0])
    assert result.prepared["process"].tolist() == pytest.approx([25.0])


def test_missing_column_error_names_column(recipe_factory, write_csv) -> None:
    path = write_csv(pd.DataFrame({"timestamp": ["2024-01-01"], "wrong": [1]}))
    recipe = recipe_factory(path)
    with pytest.raises(IngestionError, match="target"):
        load_source(recipe.data, recipe.target)


def test_invalid_numeric_is_nan_not_zero(recipe_factory, write_csv) -> None:
    path = write_csv(
        pd.DataFrame({"timestamp": ["2024-01-01T00:00:00Z"], "target": ["not-a-number"]})
    )
    recipe = recipe_factory(path)
    loaded = load_source(recipe.data, recipe.target)
    assert loaded.stats.invalid_target_rows == 1
    assert pd.isna(loaded.frame.loc[0, "__target_numeric"])
