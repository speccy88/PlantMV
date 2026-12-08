from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest

SCRIPT = """
import numpy as np
import pandas as pd
from streamlit import session_state
from observation_view import ObservationView
from plant_energy_modeler.exploration import ObservationGroups
from plant_energy_modeler.exercise_pca import fit_exercise_pca
from pca_regimes_view import render_regimes
rng = np.random.default_rng(100)
frame = pd.DataFrame(rng.normal(size=(48,3)), columns=["X","Y","Z"])
frame["K"] = 10 + 3*frame.X-frame.Y
frame["Date"] = pd.date_range("2025", periods=48, freq="h")
ref, last = frame.index[:24], frame.index[24:]
model = fit_exercise_pca(frame.loc[ref], ["X","Y","Z"], 2)
proj = model.project(frame)
view = ObservationView("scope", ObservationGroups(), frozenset(), frame.index, 1)
render_regimes(model, proj, frame, ref, frame.Date, view, origins={"Toutes":frame.index},
               limits={"T²": 4., "SPE":1.}, validation_rows=last)
"""


def test_linked_profiles_classes_external_performance_and_heldout_supervision(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    app = AppTest.from_string(SCRIPT, default_timeout=30).run()
    assert not app.exception
    assert app.dataframe and "Différence absolue" in app.dataframe[0].value.columns
    app.selectbox(key="diag_regimes_scope").select("Variables de performance").run()
    app.multiselect(key="scope::performanceys").set_value(["K"]).run()
    assert not app.exception and not app.error
    assert app.dataframe[0].value.loc["K", "Rôle déclaré"] == "Performance"
    app.button(key="scope::performance_choose_A").click().run()
    assert app.session_state["observation_selection_scope"]
    app.selectbox(key="diag_regimes_scope").select("Classification des scores").run()
    app.toggle(key="scope::classesrun").set_value(True).run()
    assert not app.exception and not app.error
    app.button(key="scope::classeschoose").click().run()
    assert len(app.session_state["observation_selection_scope"]) < 24
    app.selectbox(key="diag_regimes_scope").select("Comparaison de modèles").run()
    app.selectbox(key="scope::validationtarget").select("K").run()
    app.toggle(key="scope::validationrun_sup").set_value(True).run()
    assert not app.exception and not app.error
    assert set(app.dataframe[0].value["Modèle"]) == {"PLS", "PCR", "OLS", "Ridge"}
    app.selectbox(key="diag_regimes_scope").select("Conditions historiques comparables").run()
    app.selectbox(key="scope::voisinsa").select("Validation indépendante").run()
    app.multiselect(key="scope::voisinscontrols").set_value(["Z"]).run()
    app.toggle(key="scope::voisinsrun").set_value(True).run()
    assert not app.exception and not app.error
    assert "Distance maximale" in app.dataframe[0].value.columns
