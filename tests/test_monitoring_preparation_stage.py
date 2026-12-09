"""Live monitoring must replay the effective prefix selected on its worksheet."""

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest
from worksheet_navigation import open_view, sheet_key

from plant_energy_modeler.exploration import ObservationGroups
from plant_energy_modeler.exploration_transforms import CalculatedMeasurement, TimeShift
from plant_energy_modeler.preprocessing import FixedLimits, SelectionTrim
from plant_energy_modeler.workbench import (
    observation_source_key,
    save_observation_groups,
    save_source_snapshot,
)


def test_monitoring_replays_through_last_active_trim_and_follows_state(tmp_path, monkeypatch):
    app_root = Path(__file__).parents[1]
    monkeypatch.syspath_prepend(str(app_root))
    import monitoring_view
    import sqlite_view

    snapshot = pd.DataFrame(
        {
            "Time": pd.date_range("2025-01-01", periods=6, freq="min"),
            "A": [1, 2, 3, 4, 5, 6],
            "B": [6, 5, 4, 3, 2, 1],
        }
    )
    source = save_source_snapshot(tmp_path, "proc.parquet", snapshot.to_parquet(index=False))
    key = observation_source_key(source, None, None)
    first = SelectionTrim(rows=[1], reason="Entretien")
    calculation = CalculatedMeasurement(
        name="Delta", operation="difference", reference="A", operands=["B"]
    )
    last = FixedLimits(variable="A", upper=4, reason="Limite de mesure")
    future = TimeShift(variable="A", time_column="Time", name="Avance", minutes=-1)
    groups = ObservationGroups(steps=[first, calculation, last, future])
    save_observation_groups(tmp_path, key, groups)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))

    # This refresh starts one minute later: a manual trim must follow its timestamp.
    fresh = snapshot.iloc[1:].reset_index(drop=True)
    monkeypatch.setattr(sqlite_view, "sqlite_live_loader", lambda *_: lambda: fresh.copy())
    observed = {}

    def capture(root, frame, *, source_key, live_loader, source_rows, selected_rows):
        observed["history"] = frame.iloc[source_rows].copy()
        observed["live"] = live_loader() if live_loader else None

    monkeypatch.setattr(monitoring_view, "render_monitoring", capture)
    app = AppTest.from_file(str(app_root / "app.py"), default_timeout=30).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    open_view(app, "Surveillance")

    def select(name):
        app.radio(key=f"exploration_stage_{sheet_key(app, key)}").set_value(name).run()
        assert not app.exception and not app.error

    select("Après le dernier rognage actif")
    assert observed["history"]["A"].tolist() == [1, 3, 4]
    assert observed["live"]["A"].tolist() == [3, 4]
    assert observed["live"]["Delta"].tolist() == [-1, 1]
    assert "Avance" not in observed["history"]
    assert "Avance" not in observed["live"]
    assert not app.warning
    select("Préparées")
    assert observed["live"] is None
    assert "Avance" in observed["history"]
    assert any("rétrospective" in message.value for message in app.warning)
    select("Après le dernier rognage actif")
    groups = groups.set_trim_active(last.trim_id, False)
    save_observation_groups(tmp_path, key, groups)
    app.run()
    assert observed["live"]["A"].tolist() == [3, 4, 5, 6]
    assert "Delta" not in observed["live"]
    groups = groups.set_trim_active(first.trim_id, False)
    save_observation_groups(tmp_path, key, groups)
    app.run()
    assert not app.exception and not app.error
    assert observed["history"].equals(snapshot)
    assert observed["live"].equals(fresh)
    assert any("Aucun rognage actif" in m.value for m in app.info)


def test_primary_sheet_stage_is_distinct_for_two_projects_with_the_same_source(tmp_path):
    import textwrap

    app = AppTest.from_string(
        textwrap.dedent(
            f"""
            from pathlib import Path
            import sys
            import streamlit as st
            sys.path.insert(0, {str(Path(__file__).parents[1])!r})
            from analysis_display import AnalysisDisplayStore
            from preparation_stage_view import select_stage
            project = st.radio("Projet", ["A", "B"], key="project")
            key = "1" * 64
            display = AnalysisDisplayStore(
                Path({str(tmp_path)!r}) / project, key, observation_key=key, named=False
            )
            select_stage([], display, key, added_step=False)
            """
        )
    ).run()
    stage = "exploration_stage_" + "1" * 64
    app.radio(key=stage).set_value("Préparées").run()
    app.radio(key="project").set_value("B").run()
    assert app.radio(key=stage).value == "Brutes"
    app.radio(key="project").set_value("A").run()
    assert app.radio(key=stage).value == "Préparées"
    assert not app.exception
