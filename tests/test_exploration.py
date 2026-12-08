from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from plant_energy_modeler.config import CsvOptions
from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups
from plant_energy_modeler.preprocessing import SelectionTrim
from plant_energy_modeler.workbench import (
    load_observation_groups,
    observation_source_key,
    save_observation_groups,
    update_observation_groups,
)


def test_group_reassignment_preserves_styles_and_scope(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    source.write_text("time,vapeur\n2026-10-12,1\n2026-10-13,2\n2026-10-14,4\n")
    key = observation_source_key(source, None, None)
    assert observation_source_key(source, None, CsvOptions()) == key
    first = ObservationGroup(name="A", color="#116699", size=7)
    second = ObservationGroup(name="B", color="#aa2211", marker="diamond", size=12)
    groups = ObservationGroups().assign(first, {0, 1}).assign(second, {1, 2})
    save_observation_groups(tmp_path, key, groups)
    loaded = load_observation_groups(tmp_path, key)
    assert [(item.name, item.rows) for item in loaded.groups] == [("A", [0]), ("B", [1, 2])]
    assert loaded.groups[1].marker == "diamond"
    assert loaded.groups[1].size == 12
    edited = second.model_copy(update={"color": "#2211aa"})
    loaded = loaded.assign(edited, ())
    assert loaded.groups[1].rows == [1, 2]
    assert loaded.groups[1].color == "#2211aa"
    other = observation_source_key(source, None, CsvOptions(delimiter=";"))
    assert not load_observation_groups(tmp_path, other).groups


def test_concurrent_group_edits_preserve_other_groups_and_trim(tmp_path: Path) -> None:
    key = "c" * 64
    step = SelectionTrim(rows=[7], reason="Vanne fermée")
    save_observation_groups(tmp_path, key, ObservationGroups(steps=[step]))
    start = Barrier(3)

    def add_group(row: int) -> None:
        group = ObservationGroup(name=f"Équipe {row}", color="#116699")
        start.wait(timeout=10)
        update_observation_groups(tmp_path, key, lambda current: current.assign(group, [row]))

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(add_group, range(3)))
    saved = load_observation_groups(tmp_path, key)
    assert {group.name: group.rows for group in saved.groups} == {
        f"Équipe {i}": [i] for i in range(3)
    }
    assert saved.steps == [step]


def test_shared_memberships_survive_edits_moves_and_reload(tmp_path: Path) -> None:
    first = ObservationGroup(name="A", color="#116699", rows=[0, 1, 2])
    second = ObservationGroup(name="B", color="#aa2211")
    third = ObservationGroup(name="C", color="#156622", rows=[2, 3])
    groups = ObservationGroups(groups=[first, third])
    groups = groups.assign(second, [1, 2, 4], keep_memberships=True)
    assert groups.rows_in_other_groups({1, 2, 4}, "B") == {1, 2}
    key = "d" * 64
    save_observation_groups(tmp_path, key, groups)
    assert load_observation_groups(tmp_path, key) == groups
    recolored = second.model_copy(update={"color": "#002244"})
    edited = groups.assign(recolored, [])
    assert edited.groups == [first, third, recolored.model_copy(update={"rows": [1, 2, 4]})]

    moved = edited.assign(recolored, [2, 5])
    assert [(group.name, group.rows) for group in moved.groups] == [
        ("A", [0, 1]),
        ("C", [3]),
        ("B", [1, 2, 4, 5]),
    ]
    assert moved.remove_group("A").groups == moved.groups[1:]
    with pytest.raises(ValueError, match="uniques dans un même groupe"):
        ObservationGroups(groups=[first.model_copy(update={"rows": [1, 1]})])
