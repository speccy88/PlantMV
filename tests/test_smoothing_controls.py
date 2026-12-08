from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


def test_exact_window_edits_sync_with_slider_and_undated_input_is_explained(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    script = """
import pandas as pd
from plant_energy_modeler.preprocessing import prepare_exploration
from smoothing_view import smoothing_controls
frame = pd.DataFrame({
    "Time": pd.date_range("2027-03-01", periods=6, freq="h"), "Pression": [1, 4, 2, 1, 6, 2]
})
smoothing_controls(prepare_exploration(frame,[]), "atelier")
"""
    app = AppTest.from_string(script, default_timeout=15).run()

    def named(controls, name):
        return next(w for w in controls if w.label == name)

    named(app.number_input, "Fenêtre exacte").set_value(200).run()
    assert named(app.slider, "Fenêtre de lissage (observations)").value == 200
    named(app.slider, "Fenêtre de lissage (observations)").set_value(3).run()
    assert named(app.number_input, "Fenêtre exacte").value == 3
    named(app.slider, "Observations affichées").set_value((2, 2)).run()
    assert any("Observation repère · 2" in c.value for c in app.caption)
    named(app.selectbox, "Horodatage du lissage").set_value("Pression").run()
    assert any("aucun horodatage lisible" in msg.value for msg in app.info)
    assert not app.get("plotly_chart")
    assert not any(btn.label == "Enregistrer le lissage" for btn in app.button)
    assert not app.exception and not app.error


def test_save_requires_the_preview_displayed_before_click(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    source = tmp_path / "measurement"
    source.write_text("10")
    script = f"""
from pathlib import Path
import pandas as pd
import streamlit as st
from plant_energy_modeler.preprocessing import prepare_exploration
from smoothing_view import smoothing_controls
frame = pd.DataFrame({{
    "Time": pd.date_range("2025-03-01", periods=3, freq="h"),
    "Valeur": [1, 2, float(Path({str(source)!r}).read_text())],
}})
step = smoothing_controls(prepare_exploration(frame, []), "atelier")
st.session_state["saved"] = step is not None
"""
    app = AppTest.from_string(script, default_timeout=20).run()
    source.write_text("80")
    app.button(key="atelier_save").click().run()
    assert not app.session_state["saved"]
    assert any("Vérifiez le nouvel aperçu" in warning.value for warning in app.warning)
    app.button(key="atelier_save").click().run()
    assert app.session_state["saved"] and not app.warning and not app.exception
