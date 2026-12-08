"""The series inspector shares group visibility with the analysis display filters."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from plant_energy_modeler.display_filters import load_display_filters


def test_inspector_visibility_writes_the_common_filter(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SERIES_INSPECTOR_TEST", str(tmp_path))
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))

    def example() -> None:
        import os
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
        render_series_inspector(root, view)
        st.write("Lignes visibles", view.visible.tolist())

    key = "a" * 64
    app = AppTest.from_function(example).run()
    assert not app.exception

    def group():
        return next(item for item in app.checkbox if item.label == "Production")

    group().uncheck().run()
    assert not app.exception and load_display_filters(tmp_path, key).hidden == ["Production"]
    assert app.multiselect(key="observation_hidden_" + key).value == ["Production"]
    app.multiselect(key="observation_hidden_" + key).set_value([]).run()
    assert group().value
    assert not any(item.label == "Graphique affiché" for item in app.selectbox)
