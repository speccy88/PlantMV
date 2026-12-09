import numpy as np
import pandas as pd
import pytest

from plant_energy_modeler.exercise_predictive import PredictiveSettings, fit_predictive
from plant_energy_modeler.predictor_reduction import (
    COEFFICIENT,
    GAIN,
    PERMUTATION,
    TRY_REMOVAL,
    VIP,
    predictor_evidence,
    review_predictors,
)


def test_thresholds_use_magnitude_and_keep_unavailable_evidence_for_review():
    evidence = pd.DataFrame({COEFFICIENT: [0.10, 0.08, 0.2, np.nan], VIP: [0.8, 1.0, 0.3, 2.0]})
    thresholds = {COEFFICIENT: 0.10, VIP: 0.8}
    assert review_predictors(evidence, thresholds)["Proposition"].tolist() == [
        "Conserver",
        TRY_REMOVAL,
        TRY_REMOVAL,
        "À vérifier",
    ]
    assert (
        not review_predictors(evidence, thresholds, require_all=False)["Proposition"]
        .eq(TRY_REMOVAL)
        .any()
    )
    for column in (GAIN, PERMUTATION):
        assert (
            review_predictors(pd.DataFrame({column: [0, 0.1]}), {column: 0}).iloc[0]["Proposition"]
            == TRY_REMOVAL
        )


@pytest.mark.parametrize("method", ["ols", "ridge", "pls", "xgboost", "mlp"])
def test_guidance_uses_only_training_and_considers_all_outputs(method):
    if method == "xgboost":
        pytest.importorskip("xgboost")
    rng = np.random.default_rng(100)
    data = pd.DataFrame(rng.normal(size=(120, 3)), columns=["Débit", "Air", "Bruit"])
    data["Horodatage"] = pd.date_range("2025", periods=len(data), freq="h")
    data["Y"] = 3 - data["Débit"] * 5
    data["Z"] = data["Air"] * 2
    data.loc[30, "Bruit"] = np.nan
    cfg = PredictiveSettings(
        time_column="Horodatage",
        predictors=["Débit", "Air", "Bruit"],
        targets=["Y", "Z"],
        method=method,
        components=2,
        xgb_estimators=10,
    )
    model = fit_predictive(data, cfg)
    evidence = predictor_evidence(model, data)
    altered = data.copy()
    altered.loc[model.predictions["Période"].eq("Validation"), ["Débit", "Y"]] = -1000
    pd.testing.assert_frame_equal(evidence, predictor_evidence(model, altered))
    if method in {"ols", "ridge", "pls"}:
        expected = model.coefficients.groupby("Variable")["Coefficient normalisé"].apply(
            lambda c: c.abs().max()
        )
        np.testing.assert_allclose(evidence[COEFFICIENT], expected.loc[evidence.index])
    reduced = fit_predictive(
        data.loc[model.cohort], cfg.model_copy(update={"predictors": ["Débit", "Air"]})
    )
    pd.testing.assert_series_equal(
        reduced.predictions["Période"], model.predictions.loc[model.cohort, "Période"]
    )
