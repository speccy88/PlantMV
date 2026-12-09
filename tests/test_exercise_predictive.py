"""Chronological supervised modelling, deployment parity and turbine mass reconciliation."""

import json
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.cross_decomposition import PLSRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from worksheet_navigation import open_view

from plant_energy_modeler.errors import ModelingError
from plant_energy_modeler.exercise_predictive import (
    PredictiveArtifact,
    PredictiveSettings,
    SavedPredictiveModel,
    fit_predictive,
    reconcile_turbine,
    save_predictive_model,
)


def fixture() -> pd.DataFrame:
    rng = np.random.default_rng(145)
    x = rng.normal(100, 2, (120, 3))
    times = pd.date_range("2025-03-01", periods=60, freq="h").repeat(2)
    frame = pd.DataFrame(x, columns=["a", "b", "c"])
    frame["y6"] = x[:, 0] - 2 * x[:, 1] + rng.normal(size=120)
    frame["y8"] = x[:, 1] ** 2 + x[:, 2] + rng.normal(size=120)
    frame["time"] = times
    frame.index = np.arange(500, 620)
    return frame


@pytest.mark.parametrize("method", ["pls", "mlp"])
def test_training_artifact_parity_and_missing_targets(method: str, tmp_path: Path) -> None:
    frame = fixture()
    frame.loc[618, "y6"] = np.nan
    frame.loc[619, "a"] = np.nan
    spec = PredictiveSettings(
        predictors=["a", "b", "c"],
        targets=["y6", "y8"],
        time_column="time",
        method=method,
        components=2,
        iterations=15,
        hidden_neurons=4,
    )
    result = fit_predictive(frame.sample(frac=1, random_state=4), spec)
    periods = result.predictions["Période"]
    train = frame.loc[periods.reindex(frame.index).eq("Apprentissage")].sort_values("time")
    validation = frame.loc[periods.reindex(frame.index).eq("Validation")]
    assert train.time.max() < validation.time.min()
    assert periods.loc[618] == "Prédiction seule"
    assert periods.loc[619] == "Entrées ou date manquantes"
    assert len(result.metrics) == 4
    xs = StandardScaler().fit(train[spec.predictors])
    ys = StandardScaler().fit(train[spec.targets])
    ref = (
        PLSRegression(n_components=2, scale=False)
        if method == "pls"
        else MLPRegressor(
            hidden_layer_sizes=(4,),
            activation="tanh",
            random_state=42,
            max_iter=15,
        )
    )
    with pytest.warns(ConvergenceWarning) if method == "mlp" else nullcontext():
        ref.fit(xs.transform(train[spec.predictors]), ys.transform(train[spec.targets]))
    complete = frame.loc[frame.a.notna()]
    baseline = ys.inverse_transform(ref.predict(xs.transform(complete[spec.predictors])))
    for i, name in enumerate(spec.targets):
        artifact = PredictiveArtifact.model_validate_json(result.artifacts[name].model_dump_json())
        np.testing.assert_allclose(
            artifact.predict(complete), baseline[:, i], rtol=1e-10, atol=1e-10
        )
        assert np.isnan(artifact.predict(frame).loc[619])
        malformed = frame.iloc[:2].copy()
        malformed["a"] = ["instrument indisponible", str(malformed.a.iloc[1])]
        applied = artifact.predict(malformed)
        assert pd.isna(applied.iloc[0]) and np.isfinite(applied.iloc[1])
    assert (result.metrics["Observations"] >= 2).all()
    if method == "pls":
        assert result.component_metrics["Q² chronologique"].notna().all()
        assert len(result.coefficients) == 6
        assert len(result.loadings) == 6
        assert result.target_loadings.index.tolist() == spec.targets
        np.testing.assert_allclose(result.target_loadings, ref.y_loadings_)
    record = save_predictive_model(tmp_path, "sample", "Deux sorties", result)
    (file,) = list((tmp_path / "predictive").glob("*.json"))
    assert SavedPredictiveModel.model_validate_json(file.read_bytes()) == record


def test_shared_chronological_cutoff_unaffected_by_validation_values() -> None:
    frame = fixture()
    opts = PredictiveSettings(predictors=["a", "b"], targets=["y6"], time_column="time")
    before = fit_predictive(frame, opts)
    future = before.predictions["Période"].eq("Validation")
    frame.loc[future, ["a", "y6"]] += 20
    after = fit_predictive(frame, opts)
    assert before.artifacts == after.artifacts
    pd.testing.assert_frame_equal(before.component_metrics, after.component_metrics)
    with pytest.raises(ValidationError):
        PredictiveSettings(predictors=["y6"], targets=["y6"], time_column="time")
    with pytest.raises(ModelingError, match="constantes"):
        fit_predictive(frame.assign(a=42), opts)
    with pytest.raises(ModelingError, match="rang"):
        fit_predictive(frame.assign(b=frame.a), opts)
    with pytest.raises(ModelingError, match="dates distinctes"):
        fit_predictive(frame.assign(time=frame.time[500]), opts)


def test_turbine_reconciliation_retains_measurement_and_correct_signs() -> None:
    frame = pd.DataFrame(
        {"Débit HP": [14.0, 12.0], "Débit MP": [6.0, 5.0], "Débit BP": [5.0, 7.0]}, index=[8, 10]
    )
    for sensor in frame.columns:
        output = reconcile_turbine(frame, pd.Series([2.0], index=[8]), sensor)
        assert output.loc[8, "Écart après correction"] == 1
        assert pd.isna(output.loc[10, "Écart après correction"])
        pd.testing.assert_frame_equal(output[frame.columns], frame)


def test_predictive_workspace_reopens_multitarget_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.testing.v1 import AppTest

    from plant_energy_modeler.workbench import save_source_snapshot

    output = BytesIO()
    fixture().to_excel(output, sheet_name="Data", index=False)
    save_source_snapshot(tmp_path, "polymere.xlsx", output.getvalue())
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=40).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    open_view(app, "Modélisation prédictive")
    assert next(m for m in app.multiselect if m.label == "Variables à prédire (Y)").value == [
        "y6",
        "y8",
    ]
    next(b for b in app.button if b.label == "Ajuster le modèle").click().run()
    assert not app.exception and not app.error
    charts = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
    loadings = next(
        fig
        for fig in charts
        if fig["layout"].get("legend", {}).get("title", {}).get("text") == "Rôle"
    )
    inputs, targets = loadings["data"]
    assert set(targets["text"]) == {"y6", "y8"}
    assert inputs["marker"]["color"] != targets["marker"]["color"]
    assert inputs["marker"]["symbol"] != targets["marker"]["symbol"]
    for axis in ("xaxis", "yaxis"):
        limits = loadings["layout"][axis]["range"]
        assert limits[0] < 0 and limits[1] == -limits[0]
        assert loadings["layout"][axis]["zeroline"]
    next(b for b in app.button if b.label == "Enregistrer le modèle dans le projet").click().run()
    (path,) = list((tmp_path / "predictive").glob("*.json"))
    app.run()
    next(r for r in app.radio if r.label == "Exécuter les prédictions sur").set_value(
        "Navigateur"
    ).run()
    original_predict = PredictiveArtifact.predict
    sizes = []

    def counted_predict(artifact, data):
        sizes.append(len(data))
        return original_predict(artifact, data)

    monkeypatch.setattr(PredictiveArtifact, "predict", counted_predict)
    next(s for s in app.selectbox if s.label == "Modèles du projet").set_value(path.name).run()
    assert next(
        s for s in app.selectbox if s.label == "Sortie à calculer dans le navigateur"
    ).options == ["y6", "y8"]
    assert sizes and max(sizes) <= 64
    next(
        b for b in app.button if b.label == "Charger ces sorties pour la surveillance"
    ).click().run()
    assert set(app.session_state["monitor_pending_predictions"]) == {"y6", "y8"}
    assert not app.exception and not app.error
