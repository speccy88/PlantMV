"""Regression checks for language changes within the same active project."""

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.workbench import run_sanitized_walkthrough
from plantmv_ui import _headers, catalogue, english

APP = str(Path(__file__).parents[1] / "app.py")


def test_ui_catalog_and_table_preserve_columns_and_precision() -> None:
    assert english("Analyse multivariée") == "Multivariate analysis"
    assert english("Bloc 17") == "Block 17"
    assert english("kwh_t") == "kwh_t"
    assert english("Mesure · pressure_41").endswith("pressure_41")
    data = pd.DataFrame({"Période": ["Apprentissage"], "V": [1.0123456]})
    old = data.copy()
    options = {}
    _headers(data, options)
    assert "Période" in options["column_config"]
    pd.testing.assert_frame_equal(old, data, check_exact=True)
    assert catalogue()["Études statistiques"] == "Statistical studies"


def test_language_query_and_default_are_independent(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("PLANTMV_PROJECT_PATH", raising=False)
    monkeypatch.setenv("PLANTMV_PROJECTS_DIR", str(tmp_path))
    en = AppTest.from_file(APP, default_timeout=30)
    en.query_params["lang"] = "en"
    en.run()
    fr = AppTest.from_file(APP, default_timeout=30).run()
    assert not en.exception and not fr.exception
    assert en.button(key="create_project_button").label == "New"
    assert fr.button(key="create_project_button").label == "Nouveau"
    assert en.radio(key="_plantmv_language_selector").value == "en"
    assert fr.radio(key="_plantmv_language_selector").value == "fr"


def test_switch_preserves_project_and_split(monkeypatch, tmp_path: Path) -> None:
    project = tmp_path / "EnergyReview"
    run_sanitized_walkthrough(project, english=True)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(project))
    monkeypatch.setenv("PLANTMV_PROJECTS_DIR", str(tmp_path))
    history = project / "runs" / "history.jsonl"
    initial = history.read_bytes()
    app = AppTest.from_file(APP, default_timeout=45).run()
    app.radio(key="energy_step").set_value("Résultats et export").run()
    for code, label in [
        ("en", "Results and export"),
        ("fr", "Résultats et export"),
        ("en", "Results and export"),
    ]:
        app.radio(key="_plantmv_language_selector").set_value(code).run()
        assert not app.exception
        assert app.radio(key="energy_step").value == "Résultats et export"
        assert label in app.radio(key="energy_step").options
        assert app.session_state["active_project_root"] == str(project)
        assert app.query_params["lang"] == [code]
    assert history.read_bytes() == initial
