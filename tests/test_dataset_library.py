"""Shared project inputs, import diagnostics and SQLite working extracts."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.analysis_catalog import get_project_source, set_project_source
from plant_energy_modeler.config import load_recipe
from plant_energy_modeler.dataset_library import (
    data_directory,
    import_dataset,
    library_catalog,
    resolve_reference,
)
from plant_energy_modeler.dataset_validation import require_dataset
from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.exercise_sqlite import current_extract, save_table_extract
from plant_energy_modeler.exploration import ObservationGroups
from plant_energy_modeler.preprocessing import SelectionTrim, prepare_exploration
from plant_energy_modeler.workbench import (
    load_observation_groups,
    observation_source_key,
    save_observation_groups,
    save_project_recipe,
)

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_projects_share_one_immutable_file_and_reimports_preserve_both_versions(
    tmp_path, recipe_factory
):
    payload = b"Date;X\n2025-01-01;1,3\n2025-01-02;4,1\n"
    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(lambda name: import_dataset(name, payload), ["a.csv", "b.csv"])
    assert first == second
    for project in [tmp_path / "A", tmp_path / "B"]:
        set_project_source(project, first)
        assert get_project_source(project) == first
        assert "@data/" in (project / "analyses/catalog.json").read_text()
        assert not list((project / "source").glob("*"))
    saved_recipe = save_project_recipe(tmp_path / "A", recipe_factory(first))
    assert json.loads(saved_recipe.read_bytes())["data"]["path"] == f"@data/{first.name}"
    assert load_recipe(saved_recipe).data.path == first
    key = observation_source_key(first, None, require_dataset(first).csv_options())
    raw = pd.read_csv(first, sep=";", decimal=",")
    settings = ObservationGroups(steps=[SelectionTrim(rows=[0], reason="Entretien")])
    save_observation_groups(tmp_path / "A", key, settings)
    prepared = prepare_exploration(raw, load_observation_groups(tmp_path / "A", key).steps)
    assert prepared.rows.tolist() == [1]
    assert load_observation_groups(tmp_path / "B", key).steps == []
    newer = import_dataset(first.name, b"X\n3\n")
    assert newer != first and first.read_bytes() == payload
    assert require_dataset(first).csv_options().delimiter == ";"
    with pytest.raises(ConfigurationError):
        resolve_reference("@data/../private.csv")


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("mesures.csv", b"A,B\n1,2\n3,4,5\n", "Ligne 3"),
        ("doublons.csv", b"X,X\n1,2", "distinct"),
        ("sans-lignes.csv", b"Temps,X\n", "observation|ligne de donn"),
        ("bad.xlsx", b"damaged workbook", "XLSX"),
        ("bad.parquet", b"damaged parquet", "Parquet"),
        ("bad.db", b"damaged database", "SQLite"),
    ],
)
def test_invalid_upload_is_rejected_and_manual_copy_is_excluded(name, content, message, tmp_path):
    root = data_directory()
    with pytest.raises(ConfigurationError, match=message):
        import_dataset(name, content)
    assert not (root / name).exists()
    (root / name).write_bytes(content)
    valid, invalid = library_catalog()
    assert not valid and name in [path.name for path in invalid]
    with pytest.raises(ConfigurationError):
        set_project_source(tmp_path, root / name)


def test_workbook_lists_only_readable_data_sheets():
    workbook = BytesIO()
    with pd.ExcelWriter(workbook) as writer:
        pd.DataFrame().to_excel(writer, sheet_name="Vide", index=False)
        pd.DataFrame({"Débit": [4]}).to_excel(writer, sheet_name="Mesures", index=False)
    source = import_dataset("four.xlsx", workbook.getvalue())
    result = require_dataset(source)
    assert result.sheets == ("Mesures",) and "Vide" in result.notices[0]


def test_sqlite_remains_the_project_source_after_extract_and_reopen(tmp_path, monkeypatch):
    dbfile = tmp_path / "SimulationDB.db"
    with closing(sqlite3.connect(dbfile)) as db, db:
        db.execute("CREATE TABLE mesures (ID INTEGER, debit REAL)")
        db.execute("INSERT INTO mesures VALUES (1, 15.5)")
    payload = dbfile.read_bytes()
    source = import_dataset("SimulationDB.db", payload)
    broken = data_directory() / "invalide.parquet"
    broken.write_bytes(b"invalid")
    project = tmp_path / "Projet"
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(project))

    def launch():
        app = AppTest.from_file(str(APP), default_timeout=30).run()
        return app.radio(key="workspace_radio").set_value("Analyse multivariée").run()

    app = launch()
    selector = app.selectbox(key="pca_source")
    assert selector.options == ["SimulationDB.db"] and selector.value is None
    selector.set_value(str(source)).run()
    assert get_project_source(project) == source
    next(b for b in app.button if b.label == "Utiliser cette table").click().run()
    extracted = current_extract(project, source)
    assert extracted and pd.read_parquet(extracted)["debit"].tolist() == [15.5]
    assert not app.error and not app.exception and not app.get("plotly_chart")
    assert launch().selectbox(key="pca_source").value == str(source)
    assert save_table_extract(project, source, "mesures") == extracted
    assert not list((project / "source").glob("*"))
    assert source.read_bytes() == dbfile.read_bytes() == payload
