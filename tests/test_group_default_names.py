"""Creating a graph group does not require typing a name."""

from streamlit.testing.v1 import AppTest

from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups
from plant_energy_modeler.workbench import load_observation_groups, save_observation_groups

_SOURCE_KEY = "a" * 64
_APP = """
import os
from pathlib import Path

import pandas as pd

from observation_view import ObservationView, _edit_groups
from plant_energy_modeler.workbench import load_observation_groups

root = Path(os.environ["PLANTMV_GROUP_TEST_ROOT"])
key = "a" * 64
groups = load_observation_groups(root, key)
row = len(groups.groups)
view = ObservationView(key, groups, frozenset({row}), pd.RangeIndex(10), row)
_edit_groups(root, view)
"""


def test_group_suggestion_skips_existing_names_and_renews_on_save(tmp_path, monkeypatch):
    monkeypatch.setenv("PLANTMV_GROUP_TEST_ROOT", str(tmp_path))
    save_observation_groups(
        tmp_path,
        _SOURCE_KEY,
        ObservationGroups(groups=[ObservationGroup(name="groupe 1", color="#123456", rows=[0])]),
    )
    app = AppTest.from_string(_APP).run()

    def save():
        next(b for b in app.button if b.label == "Enregistrer le groupe").click().run()
        assert not app.error and not app.exception

    assert app.text_input[0].value == "Groupe 2"
    save()
    assert app.text_input[0].value == "Groupe 3"
    app.text_input[0].set_value("")
    save()
    app.text_input[0].set_value("Démarrage")
    save()
    groups = load_observation_groups(tmp_path, _SOURCE_KEY).groups
    assert {g.name: g.rows for g in groups} == {
        "groupe 1": [0],
        "Groupe 2": [1],
        "Groupe 3": [2],
        "Démarrage": [3],
    }
