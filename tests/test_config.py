from pathlib import Path

import pytest
from pydantic import ValidationError

from plant_energy_modeler.config import PreparationRecipe, load_recipe


def test_instantaneous_requires_gap(recipe_factory, tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="maximum_gap_minutes"):
        recipe_factory(
            tmp_path / "source.csv",
            quantity_kind="instantaneous_power",
            timestamp_role="sample_time",
            last_interval_policy="exclude",
            nominal_interval_minutes=None,
            maximum_gap_minutes=None,
        )


def test_wrong_unit_is_rejected(recipe_factory, tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="requires MW or kW"):
        recipe_factory(tmp_path / "source.csv", source_unit="MWh")


def test_all_process_columns_require_aggregation(tmp_path: Path) -> None:
    payload = {
        "schema_version": "0.1",
        "project_name": "bad",
        "created_at": "2026-08-29T00:00:00Z",
        "data": {
            "path": str(tmp_path / "x.csv"),
            "format": "csv",
            "csv_options": {},
            "timestamp_column": "timestamp",
            "target_column": "target",
            "process_columns": ["process"],
        },
        "time": {"source_timezone": "UTC"},
        "target": {
            "quantity_kind": "interval_average_power",
            "timestamp_role": "interval_start",
            "source_unit": "MW",
            "nominal_interval_minutes": 60,
            "last_interval_policy": "use_nominal_if_configured",
        },
        "aggregation": {"frequency": "hourly", "process_aggregations": []},
    }
    with pytest.raises(ValidationError, match="requires exactly one aggregation"):
        PreparationRecipe.model_validate(payload)


def test_load_manifest_recipe_resolves_saved_absolute_path(
    recipe_factory, write_csv, tmp_path: Path
) -> None:
    path = write_csv(__import__("pandas").DataFrame({"timestamp": [], "target": []}))
    recipe = recipe_factory(path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        __import__("json").dumps({"recipe": recipe.model_dump(mode="json")}), encoding="utf-8"
    )
    loaded = load_recipe(manifest_path)
    assert loaded.data.path == path.resolve()
