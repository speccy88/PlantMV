# ruff: noqa: RUF001
"""Algebraic, missing-data and selection checks for observation diagnosis."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.exercise_pca import ExploratoryPCA, fit_exercise_pca
from plant_energy_modeler.pca_contributions import (
    RANKINGS,
    compare_contributions,
    contribution_values,
    measurement_profile,
)
from plant_energy_modeler.pca_reconstruction import reconstruct_variable, validation_errors
from plant_energy_modeler.workbench import observation_source_key, save_source_snapshot


def reference() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 3)) * [2, 4, 6] + [1, 2, 3]
    return pd.DataFrame(x, columns=["A", "B", "C"], index=pd.RangeIndex(100, 140))


def test_additive_quadratic_and_signed_profiles() -> None:
    training = reference()
    model = fit_exercise_pca(training, training.columns.tolist(), 2)
    opposite = pd.DataFrame(
        [np.array(model.center) + model.scale, np.array(model.center) - model.scale],
        columns=model.variables,
    )
    proj = model.project(opposite)
    focus = opposite.index
    profile = measurement_profile(model, proj, focus)
    np.testing.assert_allclose(profile["Valeur mesurée"], opposite.mean())
    assert profile["Contribution SPE"].sum() == pytest.approx(proj.indicators.SPE.mean())
    assert profile["Contribution T²"].sum() == pytest.approx(proj.indicators["T²"].mean())
    assert profile["Part du SPE (%)"].sum() == pytest.approx(100)
    np.testing.assert_allclose(profile["Résidu signé"], 0, atol=1e-12)
    np.testing.assert_allclose(contribution_values(model, proj, "T² signé").mean(), 0, atol=1e-12)
    assert profile["Contribution T²"].min() > 0
    for metric in ["CP1", "CP2", "T² par composante"]:
        expected = proj.scores[metric] if metric in proj.scores else proj.indicators["T²"]
        np.testing.assert_allclose(contribution_values(model, proj, metric).sum(axis=1), expected)


def test_contributions_rank_without_losing_decreases_or_source_order() -> None:
    values = pd.DataFrame([[20, 3, 14], [19, 28, 2]], columns=["a", "b", "c"])
    expected = ["acb", "cab", "bac", "bca", "abc"]
    for mode, order in zip(RANKINGS, expected, strict=True):
        result = compare_contributions(values, pd.Index([0]), pd.Index([1]), mode)
        assert "".join(result.index) == order
        assert result.loc["b", "Différence"] == -25


def test_masked_estimate_is_independent_of_target_and_handles_partial_observations() -> None:
    data = reference()
    model = fit_exercise_pca(data, data.columns.tolist(), 1)
    result = reconstruct_variable(model, data, "B", masked=True)
    changed = data.copy()
    changed["B"] = np.nan
    changed.loc[108, "C"] = np.nan
    changed.loc[115, ["A", "C"]] = np.nan
    masked = reconstruct_variable(model, changed, "B", masked=True)
    common = changed.drop(index=[108, 115]).index
    np.testing.assert_allclose(
        result.loc[common, "Valeur reconstruite"], masked.loc[common, "Valeur reconstruite"]
    )
    loadings = np.asarray(model.loadings)[:, 0]
    score = (changed.at[108, "A"] - model.center[0]) / model.scale[0] / loadings[0]
    assert masked.at[108, "Valeur reconstruite"] == pytest.approx(
        score * loadings[1] * model.scale[1] + model.center[1]
    )
    assert np.isnan(masked.at[115, "Valeur reconstruite"])
    assert masked["Résidu signé"].isna().all()
    np.testing.assert_allclose(
        result["Contribution SPE classique"], model.project(data).spe_contributions.B
    )


def test_partial_loading_rank_only_target_direction_needs_identification() -> None:
    model = ExploratoryPCA(
        variables=["A", "B", "C"],
        center=[0.0] * 3,
        scale=[1.0] * 3,
        loadings=[[2**-0.5, 0], [2**-0.5, 0], [0, 1]],
        eigenvalues=[2, 1],
        training_rows=10,
    )
    data = pd.DataFrame([[None, 4.0, None], [None, None, 2.0]], columns=model.variables)
    values = reconstruct_variable(model, data, "A", masked=True)
    assert values.at[0, "Valeur reconstruite"] == pytest.approx(4.0)
    assert np.isnan(values.at[1, "Valeur reconstruite"])


def test_full_rank_reconstruction_and_indeterminate_masked_target() -> None:
    data = reference()
    model = fit_exercise_pca(data, data.columns.tolist(), 3)
    for col in data:
        classic = reconstruct_variable(model, data, col, masked=False)
        np.testing.assert_allclose(classic["Valeur reconstruite"], data[col], atol=1e-12)
        errors = validation_errors(classic)
        assert errors["Paires évaluées"] == 40
        assert errors["RMSE"] < 1e-12 and errors["R²"] == pytest.approx(1)
        masked = reconstruct_variable(model, data, col, masked=True)
        assert masked["Valeur reconstruite"].isna().all()
        assert validation_errors(masked)["Indéterminées"] == 40


def test_inspection_navigation_uses_selected_source_row(tmp_path, monkeypatch) -> None:
    data = reference().reset_index(drop=True)
    source = save_source_snapshot(tmp_path, "mesures.csv", data.to_csv(index=False).encode())
    key = observation_source_key(source, None, None)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=35).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    app.radio(key="analysis_kind").set_value("Diagnostics ACP").run()
    app.radio(key=f"diag_page_{key}").set_value("Indicateurs T² et SPE").run()
    app.button(key=f"max_{key}_SPE").click().run()
    chosen = app.session_state[f"observation_selection_{key}"]
    app.radio(key=f"diag_page_{key}").set_value("Inspecteur d’observations").run()
    assert app.selectbox(key=f"inspect_row_{key}").value == chosen[0]
    for chart_type in ("Distribution", "Nuage de points"):
        app.radio(key=f"inspect_chart_type_{key}").set_value(chart_type).run()
        assert not app.exception
    app.radio(key=f"diag_page_{key}").set_value("Reconstruction des mesures").run()
    app.radio(key=f"recon_method_{key}").set_value("Estimation à partir des autres variables").run()
    assert not app.exception
    assert app.session_state[f"observation_selection_{key}"] == chosen


def test_incomplete_observation_and_period_comparison(tmp_path, monkeypatch) -> None:
    data = reference().reset_index(drop=True)
    data.loc[8, "A"] = np.nan
    data.insert(0, "Time", pd.date_range("2020-01-01", periods=len(data), freq="5min"))
    source = save_source_snapshot(tmp_path, "observations.csv", data.to_csv(index=False).encode())
    key = observation_source_key(source, None, None)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=35).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    app.radio(key="analysis_kind").set_value("Diagnostics ACP").run()
    app.radio(key=f"diag_page_{key}").set_value("Inspecteur d’observations").run()
    app.selectbox(key=f"inspect_row_{key}").set_value(8).run()
    assert any("Observation incomplète" in info.value for info in app.info)
    assert not app.exception
    app.radio(key=f"diag_page_{key}").set_value("Contributions et mesures").run()
    app.selectbox(key=f"diag_target_{key}").set_value("Période").run()
    app.selectbox(key=f"diag_compare_{key}").set_value("Période").run()
    assert not app.exception
    assert any("Observations communes aux deux profils · 39" in item.value for item in app.caption)
