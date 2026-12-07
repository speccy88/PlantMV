"""Regressions for exercising a course workflow on a project without an energy recipe."""

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.exploration import ObservationGroups
from plant_energy_modeler.live_preparation import live_preparation_reader
from plant_energy_modeler.preprocessing import FixedLimits, SelectionTrim
from plant_energy_modeler.workbench import (
    observation_source_key,
    save_observation_groups,
    save_source_snapshot,
)


def test_live_window_uses_snapshot_dates_for_manual_exclusions() -> None:
    source = pd.DataFrame({"Time": pd.date_range("2020-01-01", periods=3), "A": [4, 5, 6]})
    next_window = pd.DataFrame({"Time": pd.date_range("2020-01-02", periods=3), "A": [5, 6, 7]})
    reader = live_preparation_reader(
        lambda: next_window,
        source,
        [
            SelectionTrim(rows=[1], reason="Arrêt du 2 janvier"),
            FixedLimits(variable="A", upper=6, reason="Plage du capteur"),
        ],
    )
    assert reader()["A"].tolist() == [6]


def test_prior_preparation_stage_keeps_the_later_recipe(tmp_path: Path, monkeypatch) -> None:
    source = save_source_snapshot(tmp_path, "mesures.csv", b"X,Y\n1,5\n2,7\n3,6\n4,8\n")
    key = observation_source_key(source, None, None)
    steps = [
        FixedLimits(variable="X", lower=2, reason="Plage"),
        SelectionTrim(rows=[2], reason="Pic"),
    ]
    save_observation_groups(tmp_path, key, ObservationGroups(steps=steps))
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    app.radio(key=f"exploration_stage_{key}").set_value("Étape intermédiaire").run()
    assert not app.exception
    assert app.selectbox(key=f"intermediate_step_{key}").value == 1
    assert app.metric[0].value == "3"
    app.radio(key=f"exploration_stage_{key}").set_value("Préparées").run()
    assert not app.exception
    assert app.metric[0].value == "2"


def test_live_cell_trim_preserves_other_sensors_at_same_timestamp() -> None:
    source = pd.DataFrame({"Time": pd.date_range("2023-01-01", periods=3), "A": [1, 2, 3]})
    fresh = source.iloc[1:].assign(B=[4, 5]).reset_index(drop=True)
    read = live_preparation_reader(
        lambda: fresh, source, [SelectionTrim(rows=[1], variable="A", reason="Capteur invalide")]
    )
    result = read()
    assert pd.isna(result.iloc[0]["A"])
    assert result["B"].tolist() == [4, 5]
