import json

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups
from plant_energy_modeler.exploration_transforms import CalculatedMeasurement
from plant_energy_modeler.live_preparation import live_preparation_reader
from plant_energy_modeler.preprocessing import (
    FixedLimits,
    SelectionTrim,
    preparation_signature,
    prepare_exploration,
)
from plant_energy_modeler.workbench import load_observation_groups, save_observation_groups


def test_legacy_ids_are_distinct_repeatable_and_persist_after_individual_deletion(tmp_path):
    key = "d" * 64
    legacy = {"kind": "selection", "rows": [4], "variable": None, "reason": "Arrêt"}
    limits = {
        "kind": "limits",
        "variable": "Débit",
        "values_only": False,
        "lower": 0.0,
        "upper": None,
        "reason": "Plage",
    }
    manifest = {"steps": [legacy, limits, legacy], "notes": "Vérifier le débit"}
    path = tmp_path / "exploration" / f"{key}.json"
    path.parent.mkdir()
    original = json.dumps(manifest).encode()
    path.write_bytes(original)
    first = load_observation_groups(tmp_path, key)
    ids = [step.trim_id for step in first.steps]
    assert all(step.active for step in first.steps)
    assert len(set(ids)) == 3
    assert load_observation_groups(tmp_path, key) == first
    assert path.read_bytes() == original
    assert preparation_signature(first.steps) == tuple(
        json.dumps(step, ensure_ascii=False, separators=(",", ":")) for step in manifest["steps"]
    )
    updated = first.remove_trim(ids[0]).set_trim_active(ids[1], False)
    save_observation_groups(tmp_path, key, updated)
    loaded = load_observation_groups(tmp_path, key)
    assert loaded == updated
    assert [step.trim_id for step in loaded.steps] == ids[1:]
    assert loaded.notes == first.notes and first.steps[1].active
    assert preparation_signature(loaded.steps) == preparation_signature(first.steps[:1])
    with pytest.raises(ConfigurationError, match="introuvable"):
        loaded.remove_trim(ids[0])
    with pytest.raises(ValidationError, match="identifiant unique"):
        ObservationGroups(steps=[first.steps[0], first.steps[0]])


def test_disabled_limits_and_group_masks_rebuild_from_the_original_measurements():
    raw = pd.DataFrame(
        {"a": [100, 20, 30, np.nan, 50, 65], "b": [10, 10, 10, 10, 10, 10]},
        index=[3, 5, 3, 4, 1, 7],
    )
    original = raw.copy()
    group = ObservationGroup(name="Maintenance", rows=[1, 2, 3], color="#116699")
    limits = FixedLimits(variable="a", upper=80, reason="Plage valide")
    cells = SelectionTrim(
        rows=group.rows, variable="a", source_group=group.name, reason="Étalonnage"
    )
    rows = SelectionTrim(rows=[0, 2, 5], reason="Débit instable")
    ratio = CalculatedMeasurement(name="ratio", operation="ratio", reference="a", operands=["b"])
    recipe = ObservationGroups(groups=[group], steps=[limits, cells, rows, ratio])
    # Reassign one observation and extend the group after capturing the cell exclusions.
    changed = recipe.assign(ObservationGroup(name="Autre", color="#ab3354"), [1])
    changed = changed.assign(group.model_copy(update={"rows": []}), [4])
    assert changed.groups[0].rows == [2, 3, 4]
    active = prepare_exploration(raw, changed.steps)
    assert active.rows.tolist() == [1, 3, 4]
    assert active.frame.index.equals(raw.index)
    np.testing.assert_allclose(active.frame.iloc[active.rows]["ratio"], [np.nan, np.nan, 5])
    assert active.audit["Observations retirées"].tolist() == [1, 0, 2, 0]
    assert active.audit["Valeurs masquées"].tolist() == [0, 2, 0, 0]
    assert active.audit["Groupe source"].tolist() == [None, "Maintenance", None, None]
    assert active.audit["Opération"].iloc[1] == "Rognage par groupe · valeurs de a"

    disabled = changed.set_trim_active(cells.trim_id, False)
    restored = prepare_exploration(raw, disabled.steps)
    assert restored.audit["Actif"].tolist() == [True, False, True, True]
    assert restored.audit["Valeurs masquées"].tolist() == [0, 0, 0, 0]
    assert restored.audit["Lignes avant"].iloc[1] == restored.audit["Lignes après"].iloc[1] == 5
    np.testing.assert_allclose(restored.frame.iloc[restored.rows]["ratio"], [2, np.nan, 5])
    reenacted = prepare_exploration(raw, disabled.set_trim_active(cells.trim_id, True).steps)
    pd.testing.assert_frame_equal(active.frame, reenacted.frame)
    pd.testing.assert_index_equal(active.rows, reenacted.rows)
    no_row_rules = disabled.remove_trim(rows.trim_id).remove_trim(limits.trim_id)
    rebuilt = prepare_exploration(raw, no_row_rules.steps)
    assert rebuilt.rows.tolist() == list(range(len(raw)))
    np.testing.assert_allclose(rebuilt.frame["ratio"], raw["a"] / raw["b"])
    pd.testing.assert_frame_equal(raw, original)


def test_fixed_limits_count_only_remaining_nonmissing_cells_and_exclude_only_strict_extremes():
    frame = pd.DataFrame({"x": [1, 2, 9, 10, 11, 12, pd.NA]}, dtype="Int64")
    cells = FixedLimits(variable="x", lower=2, upper=10, values_only=True, reason="Limites")
    result = prepare_exploration(
        frame,
        [
            SelectionTrim(rows=[0], reason="Arrêt"),
            SelectionTrim(rows=[4], variable="x", reason="Maintenance"),
            cells,
        ],
    )
    assert result.rows.tolist() == list(range(1, 7))
    np.testing.assert_allclose(result.frame["x"], [1, 2, 9, 10, np.nan, np.nan, np.nan])
    assert result.audit["Valeurs masquées"].tolist() == [0, 1, 1]


def test_live_group_cell_targets_only_exact_snapshot_times_and_respects_disabled_rules():
    times = pd.date_range("2024-03-01", periods=5, freq="h")
    source = pd.DataFrame({"Time": times[:3], "x": [4, 4, 4]})
    refreshed = pd.DataFrame({"Time": times[[3, 1, 2, 4]], "x": [4, 4, 4, 4], "y": [5] * 4})
    mask = SelectionTrim(rows=[1, 9], variable="x", reason="Mesure", source_group="G1")
    limit = FixedLimits(variable="x", lower=9, reason="Plage", active=False)
    active = live_preparation_reader(lambda: refreshed, source, [mask, limit])()
    np.testing.assert_allclose(active["x"], [4, np.nan, 4, 4])
    assert active["y"].tolist() == [5] * 4 and refreshed["x"].tolist() == [4] * 4
    disabled = mask.model_copy(update={"active": False})
    undated = refreshed.drop(columns="Time")
    actual = live_preparation_reader(lambda: undated, source, [disabled, limit])()
    pd.testing.assert_frame_equal(actual, undated)
    with pytest.raises(ConfigurationError, match="Time"):
        live_preparation_reader(lambda: undated, source, [mask])()
    source.loc[1, "Time"] = pd.NaT
    with pytest.raises(ConfigurationError, match="doit avoir une date"):
        live_preparation_reader(lambda: refreshed, source, [mask])()
