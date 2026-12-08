"""Chronological comparison, persistence, and independent predictions for tabular estimators."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from plant_energy_modeler import predictive_booster
from plant_energy_modeler.errors import ModelingError
from plant_energy_modeler.exercise_monitoring import (
    MonitoringView,
    evaluate_monitoring,
    predicted_signal,
)
from plant_energy_modeler.exercise_predictive import (
    PredictiveArtifact,
    PredictiveSettings,
    SavedPredictiveModel,
    fit_predictive,
    save_predictive_model,
)


def sample() -> pd.DataFrame:
    rng = np.random.default_rng(531)
    count = 96
    a, b = rng.normal(20, 2, count), rng.normal(-120, 20, count)
    frame = pd.DataFrame(
        {
            "clock": pd.date_range("2025-04-01", periods=count // 2, freq="h").repeat(2),
            "a": a,
            "b": b,
            "y": a * b,
            "z": 2 * a - 0.3 * b + rng.normal(size=count),
        },
        index=np.arange(300, 300 + count),
    )
    frame.loc[304, "clock"] = pd.NaT
    frame.loc[388, "y"] = np.nan
    frame.loc[389, "b"] = np.inf
    return frame.sample(frac=1, random_state=8)


@pytest.mark.parametrize("method", ["ols", "ridge", "xgboost"])
def test_each_method_uses_the_same_rows_and_reproduces_external_estimators(method, tmp_path):
    if method == "xgboost":
        xgb = pytest.importorskip("xgboost")
    frame = sample()
    settings = PredictiveSettings(
        predictors=["a", "b"],
        targets=["y", "z"],
        time_column="clock",
        method=method,
        ridge_alpha=11,
        xgb_estimators=15,
        xgb_learning_rate=0.2,
        xgb_max_depth=2,
    )
    result = fit_predictive(frame, settings)
    periods = result.predictions["Période"]
    ordinary = fit_predictive(frame, settings.model_copy(update={"method": "pls", "components": 1}))
    pd.testing.assert_series_equal(ordinary.predictions["Période"], periods)
    assert result.cohort.equals(ordinary.cohort)
    assert periods.loc[388] == "Prédiction seule"
    assert periods.loc[[304, 389]].eq("Entrées ou date manquantes").all()
    train = frame.loc[periods.eq("Apprentissage")].sort_values("clock", kind="stable")
    future = frame.loc[periods.eq("Validation")]
    assert train.clock.max() < future.clock.min()
    complete = frame.loc[np.isfinite(frame[settings.predictors]).all(axis=1)]
    xs, ys = (
        StandardScaler().fit(train[settings.predictors]),
        StandardScaler().fit(train[settings.targets]),
    )
    scaled_x = xs.transform(train[settings.predictors])
    scaled_y = ys.transform(train[settings.targets])
    future_perturbed = frame.copy()
    future_perturbed.loc[future.index, ["a", "y"]] += 300
    assert fit_predictive(future_perturbed, settings).artifacts == result.artifacts
    for i, target in enumerate(settings.targets):
        if method == "ols":
            design = np.column_stack([np.ones(len(train)), train[settings.predictors]])
            intercept, *coefs = np.linalg.lstsq(design, train[target], rcond=None)[0]
            reference = intercept + complete[settings.predictors].to_numpy() @ coefs
        elif method == "ridge":
            ridge = Ridge(alpha=11, solver="svd").fit(scaled_x, scaled_y[:, i])
            reference = ys.mean_[i] + ys.scale_[i] * ridge.predict(
                xs.transform(complete[settings.predictors])
            )
        else:
            trees = xgb.XGBRegressor(
                n_estimators=15,
                learning_rate=0.2,
                max_depth=2,
                tree_method="hist",
                importance_type="gain",
                objective="reg:squarederror",
                random_state=42,
                n_jobs=1,
            ).fit(scaled_x, scaled_y[:, i])
            reference = ys.mean_[i] + ys.scale_[i] * trees.predict(
                xs.transform(complete[settings.predictors])
            )
            gains = result.feature_importances.query("Sortie == @target").set_index("Variable")
            np.testing.assert_allclose(
                gains.loc[settings.predictors, "Importance (gain normalisé)"],
                trees.feature_importances_,
            )
            assert result.coefficients.empty
        artifact = PredictiveArtifact.model_validate_json(
            result.artifacts[target].model_dump_json()
        )
        if method != "xgboost":
            assert "IVP" not in result.coefficients and artifact.booster_json is None
        np.testing.assert_allclose(artifact.predict(complete), reference, atol=1e-7, rtol=1e-8)
        assert pd.isna(artifact.predict(frame).loc[389])
        expected_rmse = np.sqrt(np.mean((future[target] - artifact.predict(future)) ** 2))
        metric = result.metrics.query("Sortie == @target and Période == 'Validation'").iloc[0]
        assert metric["RMSE"] == pytest.approx(expected_rmse)
        assert metric["MAE"] == pytest.approx(
            np.abs(future[target] - artifact.predict(future)).mean()
        )
        assert metric["Observations"] == len(future)
    record = save_predictive_model(tmp_path, "source", method, result)
    (path,) = (tmp_path / "predictive").glob("*.json")
    saved = SavedPredictiveModel.model_validate_json(path.read_bytes())
    assert saved == record
    model = saved.outputs[0]
    signal = predicted_signal(model)
    label = {"ols": "OLS", "ridge": "Ridge", "xgboost": "XGBoost"}[method]
    assert signal == f"Prédit · y ({label})"
    dashboard = MonitoringView(
        name="Test",
        clock="clock",
        predictions=[model],
        panels=[signal],
        reference_rows=len(train),
        reference_range="Apprentissage",
        reference_source="source",
    )
    monitored = evaluate_monitoring(dashboard, frame)
    np.testing.assert_allclose(
        monitored.values[signal], model.predict(frame).reindex(monitored.values.index)
    )


def test_xgboost_is_loaded_only_when_its_model_is_requested(monkeypatch):
    def unavailable(name):
        assert name == "xgboost"
        raise ImportError(name)

    monkeypatch.setattr(predictive_booster, "import_module", unavailable)
    frame = sample()
    settings = PredictiveSettings(predictors=["a", "b"], targets=["y"], time_column="clock")
    for method in ["ols", "ridge", "pls"]:
        assert fit_predictive(frame, settings.model_copy(update={"method": method})).artifacts
    with pytest.raises(ModelingError, match="XGBoost est indisponible"):
        fit_predictive(frame, settings.model_copy(update={"method": "xgboost"}))


@pytest.mark.parametrize("method", ["ols", "ridge", "xgboost"])
def test_new_methods_accept_a_constant_auxiliary_predictor(method):
    if method == "xgboost":
        pytest.importorskip("xgboost")
    frame = sample().assign(b=7)
    settings = PredictiveSettings(
        predictors=["a", "b"], targets=["y"], time_column="clock", method=method, xgb_estimators=3
    )
    result = fit_predictive(frame, settings)
    if method == "xgboost":
        assert (
            result.feature_importances.set_index("Variable").loc["b", "Importance (gain normalisé)"]
            == 0
        )
    else:
        assert result.coefficients.set_index("Variable").loc["b", "Coefficient physique"] == 0
    if method == "ols":
        assert any("colinéaires" in note for note in result.notes)


def test_original_json_remains_applicable_and_unsupported_tree_payload_is_rejected(tmp_path: Path):
    settings = PredictiveSettings(predictors=["a", "b"], targets=["y"], time_column="clock")
    record = save_predictive_model(tmp_path, "source", "PSL", fit_predictive(sample(), settings))
    legacy = record.model_dump(mode="json")
    for key in ("ridge_alpha", "xgb_estimators", "xgb_max_depth", "xgb_learning_rate"):
        del legacy["settings"][key]
    del legacy["outputs"][0]["booster_json"]
    historic = SavedPredictiveModel.model_validate_json(json.dumps(legacy))
    assert historic == record
    model = record.outputs[0].model_dump()
    with pytest.raises(ValidationError, match="JSON XGBoost"):
        PredictiveArtifact.model_validate({**model, "kind": "xgboost", "booster_json": "invalid"})
