from pathlib import Path

from streamlit.testing.v1 import AppTest

from plant_energy_modeler.display_filters import (
    DisplayFilters,
    load_display_filters,
    update_display_filters,
)


def test_display_filters_reset_without_losing_selection_or_changing_preparation(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    key = "b" * 64
    update_display_filters(
        tmp_path,
        key,
        lambda _: DisplayFilters(
            hidden=["Arrêt"],
            ranges={"Air": (2, 4), "Ratio": (0, 1)},
            selection=[0, 2, 4],
            only_selected=True,
        ),
    )
    app = AppTest.from_string(
        f"""
from pathlib import Path
import pandas as pd
import streamlit as st
from observation_view import observation_controls, preparation_observations
from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups
root, key = Path({str(tmp_path)!r}), {key!r}
groups = ObservationGroups(groups=[ObservationGroup(name="Arrêt", color="#3498db", rows=[4])])
data = pd.DataFrame({{"Air": [None, 1, 2, 3, 4, 5]}})
retained = pd.Index([0, 2, 3, 4, 5])
if st.checkbox("Prétraitement"):
    view = preparation_observations(root, key, groups, retained)
else:
    view = observation_controls(key, data, groups, retained, root=root)
st.session_state["result"] = (list(view.visible), sorted(view.selection))
""",
        default_timeout=30,
    ).run()
    assert not app.exception
    assert app.session_state["result"] == ([2], [0, 2, 4])
    assert any("1 observation visible sur 5" in t.value for t in app.text)
    assert any("Filtres suspendus" in t.value and "Ratio" in t.value for t in app.caption)
    app.number_input(key=f"filter_min_{key}_Air").set_value(6).run()
    assert any("dernières bornes valides" in e.value for e in app.error)
    assert app.session_state["result"][0] == [2]
    assert load_display_filters(tmp_path, key).ranges["Air"] == (2, 4)
    app.checkbox[0].check().run()
    assert app.session_state["result"] == ([0, 2, 3, 4, 5], [0, 2, 4])
    app.checkbox[0].uncheck().run()
    app.button(key=f"observation_reset_filters_{key}").click().run()
    assert not app.exception and not app.error
    assert load_display_filters(tmp_path, key) == DisplayFilters(selection=[0, 2, 4])
    assert app.session_state["result"] == ([0, 2, 3, 4, 5], [0, 2, 4])
