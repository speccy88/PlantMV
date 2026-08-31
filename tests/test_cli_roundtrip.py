from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

from plant_energy_modeler.project import (
    MANIFEST_FILENAME,
    PREPARED_FILENAME,
    QUALITY_FILENAME,
    prepare,
)


def test_artifact_roundtrip_and_deterministic_json(
    recipe_factory, write_csv, tmp_path: Path
) -> None:
    path = write_csv(
        pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=4, freq="15min", tz="UTC"),
                "target": [4.0] * 4,
            }
        )
    )
    recipe = recipe_factory(path, nominal_interval_minutes=15)
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first = prepare(recipe, first_dir)
    second = prepare(recipe, second_dir)
    assert {item.name for item in first_dir.iterdir()} == {
        PREPARED_FILENAME,
        QUALITY_FILENAME,
        MANIFEST_FILENAME,
    }
    assert (first_dir / MANIFEST_FILENAME).read_bytes() == (
        second_dir / MANIFEST_FILENAME
    ).read_bytes()
    assert (first_dir / QUALITY_FILENAME).read_bytes() == (
        second_dir / QUALITY_FILENAME
    ).read_bytes()
    reloaded = pd.read_parquet(first_dir / PREPARED_FILENAME)
    assert_frame_equal(first.prepared, reloaded)
    assert_frame_equal(first.prepared, second.prepared)
    manifest = json.loads((first_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "0.1"
    assert manifest["source"]["sha256"]
    assert manifest["target_semantics"]["integration_methods"] == ["rectangular_interval_average"]
    assert manifest["recipe"]["quality"]["duplicate_policy"] == "error"


def test_cli_relative_config_from_another_working_directory(recipe_factory, tmp_path: Path) -> None:
    project_dir = tmp_path / "recipe-project"
    project_dir.mkdir()
    source = project_dir / "source.csv"
    pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=4, freq="15min", tz="UTC"),
            "target": [4.0] * 4,
        }
    ).to_csv(source, index=False)
    recipe = recipe_factory(source, nominal_interval_minutes=15)
    payload = recipe.model_dump(mode="json")
    payload["data"]["path"] = "source.csv"
    config = project_dir / "recipe.json"
    config.write_text(json.dumps(payload), encoding="utf-8")
    output = tmp_path / "cli-output"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "plant_energy_modeler.cli",
            "prepare",
            "--config",
            str(config),
            "--output",
            str(output),
        ],
        cwd=tmp_path,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Energy: 4 MWh" in completed.stdout
    assert (output / PREPARED_FILENAME).exists()

    replay = tmp_path / "cli-replay"
    completed_replay = subprocess.run(
        [
            sys.executable,
            "-m",
            "plant_energy_modeler.cli",
            "prepare",
            "--config",
            str(output / MANIFEST_FILENAME),
            "--output",
            str(replay),
        ],
        cwd=tmp_path,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed_replay.returncode == 0, completed_replay.stderr
    assert_frame_equal(
        pd.read_parquet(output / PREPARED_FILENAME),
        pd.read_parquet(replay / PREPARED_FILENAME),
    )


def test_cli_error_is_actionable_and_writes_no_artifacts(tmp_path: Path) -> None:
    config = tmp_path / "bad.json"
    config.write_text("{}", encoding="utf-8")
    output = tmp_path / "not-created"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "plant_energy_modeler.cli",
            "prepare",
            "--config",
            str(config),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode != 0
    assert "Invalid preparation recipe" in completed.stderr
    assert not output.exists()
