"""Persistence, source changes and row-group isolation for named multivariate analyses."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest

from plant_energy_modeler.analysis_catalog import (
    analysis_observation_key,
    configure_analysis,
    create_analysis,
    get_active_analysis,
    get_project_source,
    legacy_analysis,
    list_analyses,
    set_active_analysis,
    set_project_source,
)
from plant_energy_modeler.errors import ConfigurationError, PersistenceError
from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups
from plant_energy_modeler.workbench import (
    load_observation_groups,
    observation_source_key,
    save_observation_groups,
    save_source_snapshot,
)


def test_reading_new_and_legacy_projects_does_not_create_files(tmp_path: Path) -> None:
    root = tmp_path / "Projet absent"
    assert list_analyses(root) == []
    assert get_active_analysis(root) is None
    assert get_project_source(root) is None
    assert legacy_analysis(root).workspace_root(root) == root
    assert not root.exists()
    source = save_source_snapshot(root, "source.csv", b"A,B\n1,2\n")
    key = observation_source_key(source, None, None)
    legacy = legacy_analysis(root)
    group = ObservationGroups(groups=[ObservationGroup(name="Ancien", color="#112233", rows=[0])])
    save_observation_groups(root, key, group)
    assert (
        load_observation_groups(legacy.workspace_root(root), analysis_observation_key(legacy, key))
        == group
    )
    assert not (root / "analyses").exists()
    set_active_analysis(root, legacy.id)
    assert get_active_analysis(root) == legacy


def test_named_analyses_share_one_file_and_keep_independent_scopes(tmp_path: Path) -> None:
    source = save_source_snapshot(tmp_path, "mesures.csv", b"Time,A,B,C\n2001-01-01,1,2,3\n")
    first = create_analysis(tmp_path, "Chauffage", source=source, columns=["C", "A"])
    second = create_analysis(tmp_path, "Ventilation")
    assert get_active_analysis(tmp_path) == second
    assert first.source == second.source == source.relative_to(tmp_path).as_posix()
    assert first.source_path(tmp_path) == second.source_path(tmp_path) == source
    assert first.workspace_root(tmp_path).is_dir()
    assert second.workspace_root(tmp_path) != first.workspace_root(tmp_path)
    assert list(tmp_path.rglob("*.csv")) == [source]
    frame = pd.read_csv(source)
    assert first.select_columns(frame, time_columns=["Time", "A"]).columns.tolist() == [
        "C",
        "A",
        "Time",
    ]
    assert second.select_columns(frame) is frame
    key = observation_source_key(source, None, None)
    first_key = analysis_observation_key(first, key)
    second_key = analysis_observation_key(second, key)
    assert first_key != second_key
    group = ObservationGroups(groups=[ObservationGroup(name="Charge", color="#123456", rows=[0])])
    save_observation_groups(first.workspace_root(tmp_path), first_key, group)
    assert not load_observation_groups(second.workspace_root(tmp_path), second_key).groups
    updated = configure_analysis(
        tmp_path,
        first.id,
        source=source,
        sheet=None,
        columns=["B"],
        expected_revision=first.revision,
    )
    assert analysis_observation_key(updated, key) == first_key
    assert load_observation_groups(updated.workspace_root(tmp_path), first_key) == group
    assert set_active_analysis(tmp_path, first.id) == updated
    assert get_project_source(tmp_path) == source
    assert get_active_analysis(tmp_path) == updated
    assert list_analyses(tmp_path) == [updated, second]
    with pytest.raises(ConfigurationError, match="changé"):
        configure_analysis(
            tmp_path, first.id, sheet=None, columns=["A"], expected_revision=first.revision
        )
    with pytest.raises(ConfigurationError, match="introuvables"):
        configure_analysis(tmp_path, first.id, sheet=None, columns=["Missing"])
    assert list_analyses(tmp_path)[0] == updated


def test_project_source_switch_resets_views_without_leaking_rows_and_recovers_settings(
    tmp_path: Path,
) -> None:
    source_a = save_source_snapshot(tmp_path, "a.csv", b"V1,V2\n1,2\n")
    source_b = save_source_snapshot(tmp_path, "b.csv", b"V1,V2\n3,4\n")
    first = create_analysis(tmp_path, "Analyse 1", source=source_a, columns=["V2"])
    second = create_analysis(tmp_path, "Analyse 2", columns=["V1"])
    a_key = analysis_observation_key(first, observation_source_key(source_a, None, None))
    with pytest.raises(ConfigurationError, match="active du projet"):
        configure_analysis(tmp_path, first.id, source=source_b, sheet=None, columns=["V2"])
    assert get_project_source(tmp_path) == source_a
    set_project_source(tmp_path, source_b)
    projected = list_analyses(tmp_path)
    assert [a.source_path(tmp_path) for a in projected] == [source_b, source_b]
    assert [a.columns for a in projected] == [None, None]
    with pytest.raises(ConfigurationError, match="changé"):
        first.source_path(tmp_path)
    with pytest.raises(ConfigurationError, match="changé"):
        configure_analysis(
            tmp_path, first.id, sheet=None, columns=["V1"], expected_revision=first.revision
        )
    selected = configure_analysis(tmp_path, first.id, source=source_b, sheet=None, columns=["V1"])
    assert analysis_observation_key(selected, observation_source_key(source_b, None, None)) != a_key
    assert set_active_analysis(tmp_path, second.id).source_path(tmp_path) == source_b
    set_project_source(tmp_path, source_a)
    a, b = list_analyses(tmp_path)
    assert a.columns == ["V2"] and b.columns == ["V1"]
    assert get_active_analysis(tmp_path) == b
    assert analysis_observation_key(a, observation_source_key(source_a, None, None)) == a_key
    assert get_project_source(tmp_path) == source_a
    assert a.source == first.source


def test_xlsx_sheet_column_selection_and_project_directory_can_be_moved(tmp_path: Path) -> None:
    root = tmp_path / "Projet"
    doc = tmp_path / "Classeur.xlsx"
    with pd.ExcelWriter(doc) as writer:
        pd.DataFrame({"A": [4, 7], "B": [2, 5]}).to_excel(
            writer, sheet_name="Feuille A", index=False
        )
        pd.DataFrame({"A": [4, 7], "C": [2, 5]}).to_excel(
            writer, sheet_name="Feuille B", index=False
        )
    source = save_source_snapshot(root, doc.name, doc.read_bytes())
    with pytest.raises(ConfigurationError, match="importé dans ce projet"):
        set_project_source(root, doc)
    first = create_analysis(root, "Essai", source=source, sheet="Feuille A", columns=["B", "A"])
    with pytest.raises(ConfigurationError, match="feuille"):
        configure_analysis(root, first.id, sheet="Absente", columns=None)
    with pytest.raises(ConfigurationError, match="introuvables"):
        configure_analysis(root, first.id, sheet="Feuille B", columns=["B"])
    second = configure_analysis(root, first.id, sheet="Feuille B", columns=["C"])
    assert analysis_observation_key(
        first, observation_source_key(source, first.sheet, None)
    ) != analysis_observation_key(second, observation_source_key(source, second.sheet, None))
    moved = root.rename(tmp_path / "Renommé")
    current = get_active_analysis(moved)
    assert current == second
    assert current is not None and current.source_path(moved) == moved / source.relative_to(root)
    assert current.workspace_root(moved).is_dir()
    with pytest.raises(ConfigurationError, match="Colonnes absentes"):
        current.select_columns(pd.DataFrame({"A": [1, 2]}))


def test_concurrent_creation_and_revision_check_do_not_lose_changes(tmp_path: Path) -> None:
    source = save_source_snapshot(tmp_path, "s.csv", b"B,C\n2,3\n")
    set_project_source(tmp_path, source)
    with ThreadPoolExecutor(max_workers=5) as pool:
        entries = list(pool.map(lambda n: create_analysis(tmp_path, f"Étude {n}"), range(10)))
    assert len({a.id for a in list_analyses(tmp_path)}) == 10
    with pytest.raises(ConfigurationError, match="déjà utilisé"):
        create_analysis(tmp_path, "ÉTUDE 0")
    first = entries[0]

    def attempt(column: str) -> bool:
        try:
            configure_analysis(
                tmp_path,
                first.id,
                source=source,
                sheet=None,
                columns=[column],
                expected_revision=first.revision,
            )
            return True
        except ConfigurationError:
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(attempt, ["B", "C"])) == [False, True]
    path = tmp_path / "analyses" / "catalog.json"
    path.write_text('{"schema_version":"99.0"}')
    with pytest.raises(PersistenceError, match="catalogue"):
        create_analysis(tmp_path, "Aucune réécriture")
    assert path.read_text() == '{"schema_version":"99.0"}'


def test_first_edit_of_historical_workbook_registers_its_existing_project_source(
    tmp_path: Path,
) -> None:
    root = tmp_path / "Ancien projet"
    source = root / "source" / "Mesures.xlsx"
    source.parent.mkdir(parents=True)
    with pd.ExcelWriter(source) as writer:
        pd.DataFrame({"Tag": ["P"]}).to_excel(writer, sheet_name="Définitions", index=False)
        pd.DataFrame({"P": [1], "T": [2]}).to_excel(writer, sheet_name="Data", index=False)
    historical = legacy_analysis(root)
    assert historical.name == "Analyse principale"
    assert historical.source is None
    assert not (root / "analyses").exists()
    current = configure_analysis(
        root,
        historical.id,
        source=source,
        sheet="Data",
        columns=["T", "P"],
        expected_revision=historical.revision,
    )
    assert current.source_path(root) == source
    assert current.workspace_root(root) == root
    assert get_active_analysis(root) == legacy_analysis(root) == current
    assert get_project_source(root) == source
    assert current.sheet == "Data" and current.columns == ["T", "P"]
    assert not list_analyses(root)
    assert list(root.rglob("*.xlsx")) == [source]
