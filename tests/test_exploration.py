from pathlib import Path

from plant_energy_modeler.config import CsvOptions
from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups
from plant_energy_modeler.workbench import (
    load_observation_groups,
    observation_source_key,
    save_observation_groups,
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
