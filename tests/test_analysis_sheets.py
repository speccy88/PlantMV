# ruff: noqa: RUF001
"""Persistence, migration-free primary views and isolation of sheet display settings."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from plant_energy_modeler.analysis_catalog import create_analysis
from plant_energy_modeler.analysis_sheets import (
    MAIN_SHEET_ID,
    SHEET_LABELS,
    create_sheet,
    get_active_sheet,
    list_sheets,
    open_sheet,
)
from plant_energy_modeler.errors import ConfigurationError, PersistenceError
from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups
from plant_energy_modeler.workbench import load_observation_groups, save_observation_groups


def test_primary_sheet_uses_existing_settings_without_writing(tmp_path: Path) -> None:
    workspace = tmp_path / "analyse"
    [primary] = list_sheets(workspace)
    assert primary == get_active_sheet(workspace) == open_sheet(workspace, MAIN_SHEET_ID)
    assert primary.is_primary
    assert not workspace.exists()
    old_key = "a" * 64
    folder = workspace / "exploration"
    folder.mkdir(parents=True)
    existing = folder / f"display-{old_key}.json"
    existing.write_text('{"detail_variable":"Débit"}')
    assert folder / f"display-{primary.presentation_identity(old_key)}.json" == existing
    assert list(workspace.iterdir()) == [folder]


def test_two_sheets_of_same_kind_use_distinct_settings_and_shared_groups(tmp_path: Path) -> None:
    workspace = create_analysis(tmp_path, "Chaudière").workspace_root(tmp_path)
    other = create_analysis(tmp_path, "Sécheur").workspace_root(tmp_path)
    key = "f" * 64
    groups = ObservationGroups(
        groups=[ObservationGroup(name="En charge", color="#126655", rows=[0, 3])]
    )
    save_observation_groups(workspace, key, groups)
    a = create_sheet(workspace, "Vapeur", "detail")
    b = create_sheet(workspace, "Oxygène", "detail")
    assert list_sheets(workspace) == [open_sheet(workspace, MAIN_SHEET_ID), a, b]
    assert not a.is_primary
    assert open_sheet(workspace, b.id) == get_active_sheet(workspace) == b
    assert open_sheet(workspace, a.id) == get_active_sheet(workspace) == a
    assert len({a.presentation_identity(key), b.presentation_identity(key), key}) == 3
    assert a.presentation_identity("another source") != a.presentation_identity(key)
    assert len(list(other.rglob("*"))) == 0
    assert get_active_sheet(other).is_primary
    with pytest.raises(ConfigurationError, match="introuvable"):
        open_sheet(other, a.id)
    assert list_sheets(other) == [get_active_sheet(other)]
    assert load_observation_groups(workspace, key) == groups
    assert len(list(workspace.rglob(f"{key}.json"))) == 1


def test_names_and_schema_validation_preserve_the_last_good_save(tmp_path: Path) -> None:
    sheet = create_sheet(tmp_path, "Synthèse", "summary")
    catalog = tmp_path / "sheets" / "catalog.json"
    previous = catalog.read_bytes()
    with pytest.raises(ConfigurationError, match="déjà utilisé"):
        create_sheet(tmp_path, "Synthe\u0300se", "statistics")
    with pytest.raises(ConfigurationError, match="déjà utilisé"):
        create_sheet(tmp_path, "FEUILLE PRINCIPALE", "detail")
    with pytest.raises(ConfigurationError):
        create_sheet(tmp_path, "  ", "grid")
    assert catalog.read_bytes() == previous
    assert get_active_sheet(tmp_path) == sheet
    catalog.write_text('{"schema_version":"2.0"}')
    with pytest.raises(PersistenceError, match="catalogue"):
        create_sheet(tmp_path, "Autre", "diagnostics")
    assert catalog.read_text() == '{"schema_version":"2.0"}'


def test_concurrent_sheet_creation_preserves_all_project_views(tmp_path: Path) -> None:
    def add(item):
        key, label = item
        return create_sheet(tmp_path, label, key)

    with ThreadPoolExecutor(max_workers=4) as pool:
        expected = list(pool.map(add, SHEET_LABELS.items()))
    assert set(s.kind for s in list_sheets(tmp_path) if not s.is_primary) == set(SHEET_LABELS)
    assert len({s.id for s in list_sheets(tmp_path)}) == len(expected) + 1
    assert get_active_sheet(tmp_path) in expected


def test_legacy_prediction_blocks_preserve_composed_analysis_content(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from plant_energy_modeler.sheet_layout import SheetBlock, SheetLayout, load_layout, save_layout
    from plant_energy_modeler.workbench import save_source_snapshot

    save_source_snapshot(tmp_path, "capteurs.csv", b"A,B\n1,2\n2,5\n3,1\n")
    with pytest.raises(ConfigurationError, match="espace"):
        create_sheet(tmp_path, "Prédictions", "predictive")
    legacy = create_sheet(tmp_path, "Essais historiques", "custom")
    catalog = tmp_path / "sheets" / "catalog.json"
    catalog.write_text(catalog.read_text().replace('"custom"', '"predictive"'))
    layout = SheetLayout(
        blocks=[
            SheetBlock(kind="forecast", title="Ancienne prévision"),
            SheetBlock(kind="data", title="Mesures de l’essai"),
        ]
    )
    save_layout(tmp_path, legacy.id, layout)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    assert not app.exception and not app.error
    assert any(w.value == "Mesures de l’essai" for w in app.subheader)
    assert not any(w.value == "Ancienne prévision" for w in app.subheader)
    assert not any(w.label == "Ancienne prévision" for w in app.checkbox)
    assert len(load_layout(tmp_path, legacy.id).blocks) == 2
    app.radio(key="workspace_radio").set_value("Modélisation prédictive").run()
    assert not any(w.label == "Feuille active" for w in app.selectbox)
    next(w for w in app.radio if w.label == "Quel est votre objectif ?").set_value("energy").run()
    next(w for w in app.button if w.label == "Ouvrir l’analyse énergétique").click().run()
    assert app.radio(key="workspace_radio").value == "Analyse énergétique"
