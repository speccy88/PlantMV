from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups
from plant_energy_modeler.preprocessing import ExponentialSmooth, SelectionTrim
from plant_energy_modeler.workbench import load_observation_groups, save_observation_groups

_KEY = "a" * 64


def _control(widgets, label):
    return next(control for control in widgets if control.label == label)


def _application(root: Path) -> AppTest:
    script = f"""
from pathlib import Path
import streamlit as st
import pandas as pd
from observation_view import ObservationView
from preprocessing_view import render_preprocessing
from plant_energy_modeler.workbench import load_observation_groups
from plant_energy_modeler.preprocessing import prepare_exploration
root = Path({str(root)!r})
group_key = {_KEY!r}
frame = pd.DataFrame({{
    "Temps": pd.date_range("2026-01-01", periods=4),
    "Air": [2.5, None, 7, 13], "Vapeur": [4, 5, 6, 7]
}})
groups = load_observation_groups(root, group_key)
prepared = prepare_exploration(frame, groups.steps)
view = ObservationView(group_key, groups, frozenset([2, 3]), pd.Index([2]), 0)
render_preprocessing(root, frame, prepared, view)
"""
    return AppTest.from_string(script, default_timeout=20).run()


def test_trim_groups_and_selection_have_independent_scopes_and_undo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    groups = [
        ObservationGroup(name="Jour", color="#227788", rows=[0, 2]),
        ObservationGroup(name="Nuit", color="#882255", rows=[1, 3]),
    ]
    save_observation_groups(tmp_path, _KEY, ObservationGroups(groups=groups))
    app = _application(tmp_path)
    _control(app.selectbox, "Opération").set_value("Rognage par groupe").run()
    _control(app.multiselect, "Groupes à rogner").set_value(["Jour", "Nuit"]).run()
    _control(app.radio, "Traitement des observations").set_value(
        "Masquer les cellules de certaines variables"
    ).run()
    _control(app.multiselect, "Variables à masquer").set_value(["Air", "Vapeur"]).run()
    assert any("Cellules renseignées à masquer · 7" in c.value for c in app.caption)
    _control(app.button, "Ajouter le rognage").click().run()
    assert any("motif du rognage" in e.value for e in app.error)
    assert not load_observation_groups(tmp_path, _KEY).steps
    _control(app.text_input, "Motif du rognage").set_value("Analyse des arrêts")
    _control(app.button, "Ajouter le rognage").click().run()
    assert not app.exception and not app.error
    stored = load_observation_groups(tmp_path, _KEY)
    assert [(s.source_group, s.variable, s.rows) for s in stored.steps] == [
        ("Jour", "Air", [0, 2]),
        ("Jour", "Vapeur", [0, 2]),
        ("Nuit", "Air", [1, 3]),
        ("Nuit", "Vapeur", [1, 3]),
    ]
    assert len({s.trim_id for s in stored.steps}) == 4
    target = stored.steps[1].trim_id
    _control(app.selectbox, "Rognage à modifier").set_value(target).run()
    original_widget = _control(app.selectbox, "Rognage à modifier").key
    _control(app.button, "Désactiver le rognage").click().run()
    refreshed = _control(app.selectbox, "Rognage à modifier")
    assert refreshed.value == target and " · inactif · " in refreshed.options[1]
    assert refreshed.key != original_widget
    assert not load_observation_groups(tmp_path, _KEY).steps[1].active
    _control(app.button, "Réactiver le rognage").click().run()
    reactivated = _control(app.selectbox, "Rognage à modifier")
    assert reactivated.value == target and " · actif · " in reactivated.options[1]
    assert load_observation_groups(tmp_path, _KEY).steps[1].active
    _control(app.button, "Supprimer ce rognage").click().run()
    assert [s.trim_id for s in load_observation_groups(tmp_path, _KEY).steps] == [
        stored.steps[i].trim_id for i in (0, 2, 3)
    ]
    _control(app.selectbox, "Opération").set_value("Rognage de la sélection").run()
    _control(app.text_input, "Motif du rognage").set_value("Sélection au lasso")
    _control(app.button, "Ajouter le rognage").click().run()
    final = load_observation_groups(tmp_path, _KEY)
    assert final.steps[-1].rows == [2, 3] and final.steps[-1].variable is None
    assert final.steps[-1].source_group is None and final.groups == groups
    assert not app.exception and not app.error


def test_reactivation_validates_downstream_steps_before_saving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    rule = SelectionTrim(rows=[0, 1, 2, 3], reason="Tous les jours", active=False)
    smoother = ExponentialSmooth(variable="Vapeur", time_column="Temps", window=2, alpha=0.5)
    stored = ObservationGroups(steps=[rule, smoother], notes="Autres données du projet")
    save_observation_groups(tmp_path, _KEY, stored)
    app = _application(tmp_path)
    _control(app.button, "Réactiver le rognage").click().run()
    assert any("Aucune observation datée" in e.value for e in app.error)
    assert load_observation_groups(tmp_path, _KEY) == stored
    assert not app.exception


def test_fixed_limits_preview_excludes_previous_trims_and_matches_saved_result(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    prior = SelectionTrim(rows=[0], reason="Entretien")
    save_observation_groups(tmp_path, _KEY, ObservationGroups(steps=[prior]))
    app = _application(tmp_path)
    _control(app.selectbox, "Opération").set_value("Bornes fixes").run()
    _control(app.number_input, "Limite supérieure").set_value(7.0).run()
    preview = next(e for e in app.expander if e.label == "Données concernées")
    assert preview.dataframe[0].value.index.tolist() == [4]
    assert preview.dataframe[0].value["Air"].tolist() == [13]
    assert any("À retirer · 1" in item.value for item in app.markdown)
    _control(app.checkbox, "Masquer uniquement les valeurs de cette variable").check().run()
    assert any("Cellules renseignées à masquer · 1" in item.value for item in app.caption)
    assert load_observation_groups(tmp_path, _KEY).steps == [prior]
    _control(app.text_input, "Motif du rognage").set_value("Capteur")
    _control(app.button, "Ajouter les bornes fixes").click().run()
    assert not app.exception and not app.error
    assert load_observation_groups(tmp_path, _KEY).steps[-1].values_only
    assert any("Cellules renseignées à masquer · 0" in item.value for item in app.caption)
