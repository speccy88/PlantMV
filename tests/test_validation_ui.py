"""Drive the real energy tabs and verify protected selection and saved display."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.recipes import ReferencePopulation
from plant_energy_modeler.workbench import (
    discover_project,
    run_features_and_filters,
    run_sanitized_walkthrough,
)


def _app(root: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(root))
    return AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=45).run()


def test_repair_reference_of_legacy_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    demo = run_sanitized_walkthrough(tmp_path)
    recipe = demo.features.filter_recipe
    recipe.flags[0].reference = ReferencePopulation()
    run_features_and_filters(
        tmp_path, demo.features.feature_recipe.features, recipe.flags, recipe.filters
    )
    app = _app(tmp_path, monkeypatch)
    app.radio(key="energy_step").set_value("Modèles OLS et PLS").run()
    assert not app.exception
    assert app.button(key="fit_models_button").disabled
    assert any("target_iqr_flag" in err.value for err in app.error)
    app.radio(key="energy_step").set_value("Données et préparation").run()
    cutoff = demo.model.recipe.split.cutoff_utc
    app.selectbox(key="new_flag_end").set_value(cutoff).run()
    app.button(key="revise_flag_dates").click().run()
    app.button(key="run_features_button").click().run()
    assert not app.exception and not app.error
    assert discover_project(tmp_path).filter_recipe.flags[0].reference.end_utc == cutoff
    app.radio(key="energy_step").set_value("Modèles OLS et PLS").run()
    assert not app.button(key="fit_models_button").disabled


def test_diagnostics_show_failure_and_explicit_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    demo = run_sanitized_walkthrough(tmp_path)
    manifest = demo.candidate.directory / "model_run.json"
    data = json.loads(manifest.read_text(encoding="utf8"))
    data["results"]["ols"]["hq_assessment"]["overall_status"] = "failed"
    manifest.write_text(json.dumps(data), encoding="utf8")
    app = _app(tmp_path, monkeypatch)
    app.radio(key="energy_step").set_value("Résultats et export").run()
    assert not app.exception
    assert any("OLS a échoué" in item.value for item in app.error)
    assert not any("OLS" in item.value for item in app.success)
    scope = "correlation_population_" + demo.candidate.candidate_id
    assert app.radio(key=scope).value == "train"
    app.radio(key=scope).set_value("validation").run()
    assert any("Pearson · Validation" in item.value for item in app.markdown)
    app.radio(key=scope).set_value("pooled").run()
    assert any("masquer un changement" in item.value for item in app.warning)
    assert not app.exception
