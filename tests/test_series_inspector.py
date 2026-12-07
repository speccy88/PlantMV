"""Check synchronized plot navigation and visibility controls for real observation groups."""

import hashlib
from pathlib import Path

from streamlit.testing.v1 import AppTest

from plant_energy_modeler.display_filters import load_display_filters


def test_inspector_visibility_writes_the_common_filter(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SERIES_INSPECTOR_TEST", str(tmp_path))
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))

    def example() -> None:
        import os
        from hashlib import sha256
        from pathlib import Path

        import pandas as pd
        import streamlit as st

        from observation_view import observation_controls
        from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups
        from series_inspector import render_series_inspector

        root = Path(os.environ["SERIES_INSPECTOR_TEST"])
        key = "a" * 64
        frame = pd.DataFrame(
            {"Time": pd.date_range("2025-01-01", periods=4, freq="h"), "v": [1, 2, 3, 4]}
        )
        groups = ObservationGroups(
            groups=[ObservationGroup(name="Production", color="#125456", rows=[1, 2])]
        )
        view = observation_controls(key, frame, groups, frame.index, root=root)
        st.session_state.setdefault("series_clock_" + key, "Time")
        stem = sha256((key + "/Time").encode()).hexdigest()[:12]
        st.session_state.setdefault("series_variables_saved_" + stem, ["v", "Pression"])
        st.radio(
            "Présentation",
            ["Grille des variables", "Vue détaillée", "Superposer les variables (axe Y commun)"],
            key="series_layout",
        )
        render_series_inspector(root, view)
        st.write("Lignes visibles", view.visible.tolist())

    key = "a" * 64
    stem = hashlib.sha256((key + "/Time").encode()).hexdigest()[:12]
    app = AppTest.from_function(example).run()
    assert not app.exception

    def group():
        return next(item for item in app.checkbox if item.label == "Production")

    group().uncheck().run()
    assert not app.exception and load_display_filters(tmp_path, key).hidden == ["Production"]
    assert app.multiselect(key="observation_hidden_" + key).value == ["Production"]
    app.multiselect(key="observation_hidden_" + key).set_value([]).run()
    assert group().value
    app.selectbox(key="series_sheet_navigation_" + stem).set_value(("detail", "Pression")).run()
    assert app.radio(key="series_layout").value == "Vue détaillée"
    assert app.session_state["series_detail_saved_" + stem] == "Pression"
    app.selectbox(key="series_sheet_navigation_" + stem).set_value(
        ("grid", "Grille des variables")
    ).run()
    assert app.radio(key="series_layout").value == "Grille des variables"
