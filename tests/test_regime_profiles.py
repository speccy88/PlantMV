# ruff: noqa: RUF001
import numpy as np
import pandas as pd
import pytest

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.regime_profiles import (
    class_transitions,
    classify_scores,
    group_profile,
    historical_neighbors,
)
from plant_energy_modeler.regime_validation import (
    compare_supervised,
    evaluate_pca_variant,
    lagged_observations,
)


def test_profiles_finite_per_variable_overlap_and_relative_scale():
    frame = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0], "B": [np.inf, 0.0, -1.0, 1.0]})
    ref = frame.index
    out = group_profile(frame, ref[:2], ref[2:], ref, ["A", "B"], ["A", "B"])
    assert out.loc["A", "Différence A − B"] == -2.0
    assert out.loc["A", "d de Cohen"] == pytest.approx(-2 * np.sqrt(2))
    assert out.loc["A", "Différence / écart-type de référence"] == pytest.approx(-2 / frame.A.std())
    assert out.loc["B", "n A"] == 1 and pd.isna(out.loc["B", "Différence relative (%)"])
    assert out.loc["A", "Différence relative (%)"] == pytest.approx(-2 / 3.5 * 100)
    overlap = group_profile(frame, ref[:3], ref[2:], ref, ["A", "B"])
    assert overlap["d de Cohen"].isna().all()
    assert overlap["Différence relative (%)"].isna().all()


def test_historical_matching_ignores_future_missing_other_category_and_disallowed_ranges():
    frame = pd.DataFrame(
        {
            "X": [3, 2, 3.1, 3.18, 3.16, 3.3, 3.181, np.nan],
            "Lot": ["a", "a", "b", "a", "a", "a", "a", "a"],
        }
    )
    time = pd.Series(pd.date_range("2026-01-01", periods=len(frame), freq="2h"))
    rows = historical_neighbors(
        frame,
        pd.Index([3, 5]),
        frame.index,
        ["X"],
        categories=["Lot"],
        tolerances={"X": 0.2},
        k=2,
        time=time,
    )
    assert rows["Voisin historique"].tolist() == [0]
    expected = 0.18 / frame.X[:3].std()
    assert rows.iloc[0].Distance == pytest.approx(expected)
    with pytest.raises(ConfigurationError):
        historical_neighbors(
            frame, pd.Index([3]), frame.index, ["X"], categories=[], tolerances={"X": -1}, k=2
        )


@pytest.mark.parametrize("method", ["K-means", "Hiérarchique (Ward)", "DBSCAN"])
def test_classes_deterministic_under_rerun_and_dbscan_noise(method):
    scores = pd.DataFrame(
        {"CP1": [0, 0.1, 0.2, 3, 3.1, 3.2, 10], "CP2": [0.0] * 7}, index=np.arange(8, 15)
    )
    labels = classify_scores(scores, method, count=3, radius=0.3, min_samples=3)
    assert labels.index.equals(scores.index)
    assert labels.iloc[[0, 1, 2]].nunique() == 1
    assert labels.iloc[[3, 4, 5]].nunique() == 1
    assert labels.iloc[0] != labels.iloc[3]
    if method == "DBSCAN":
        assert labels.iloc[-1] == "Hors classe"
    assert labels.equals(classify_scores(scores, method, count=3, radius=0.3, min_samples=3))


def test_lagged_rows_break_at_gaps_and_campaign_changes():
    frame = pd.DataFrame({"X": [1, 2, 3, 4, 5, 6, 7]})
    hour = pd.Timedelta("1h")
    dates = pd.Series(pd.Timestamp("2025-01-01") + pd.to_timedelta([0, 1, 2, 3, 6, 7, 8], unit="h"))
    lagged = lagged_observations(
        frame, dates, [1, 2], hour, pd.Series(["A", "A", "B", "B", "B", "B", "B"])
    )
    assert lagged["X [t−1]"].dropna().tolist() == [1, 3, 5, 6]
    assert lagged["X [t−2]"].dropna().tolist() == [5]


def test_validation_preserves_original_units_and_checks_independent_rows():
    rng = np.random.default_rng(97)
    x = rng.normal(size=80)
    frame = pd.DataFrame(
        {"X": x, "Y": 2 * x + 0.04 * rng.normal(size=80), "Z": 3 * x + 0.06 * rng.normal(size=80)}
    )
    frame.loc[10, "Y"] += 150.0
    train, test = frame.index[:50], frame.index[50:]
    robust = evaluate_pca_variant(frame, frame.columns.tolist(), train, test, 1)
    table = robust.set_index(["Modèle", "Variable masquée"])
    assert (
        table.loc[("ACP à référence bornée", "Y"), "RMSE"]
        < table.loc[("ACP classique", "Y"), "RMSE"]
    )
    dates = pd.Series(pd.date_range("2025-01-01", periods=80, freq="h"))
    dynamic = evaluate_pca_variant(
        frame,
        frame.columns.tolist(),
        train,
        test,
        1,
        time=dates,
        lags=[1],
        cadence=pd.Timedelta("1h"),
    )
    assert set(dynamic["n validation commune"]) == {29}
    assert set(dynamic["n apprentissage"]) == {49}
    with pytest.raises(ConfigurationError, match="disjoints"):
        evaluate_pca_variant(frame, frame.columns.tolist(), train, frame.index[45:], 1)


def test_pls_ols_pcr_ridge_identical_holdout_and_physical_coefficients():
    rng = np.random.default_rng(14)
    frame = pd.DataFrame(rng.normal(size=(70, 2)), columns=["X", "Z"])
    frame["Y"] = 22 + 3 * frame.X - 2 * frame.Z
    frame.loc[65, "X"] = np.nan
    train, test = frame.index[:55], frame.index[55:]
    result = compare_supervised(frame, ["X", "Z"], "Y", train, test, 2, 1.0)
    assert set(result.metrics["n validation"]) == {14}
    assert result.metrics.set_index("Modèle").loc[["OLS", "PLS", "PCR"], "RMSE"].max() < 1e-10
    for name in ["OLS", "PCR", "PLS"]:
        np.testing.assert_allclose(result.coefficients[f"{name} physique"], [3, -2], atol=1e-12)
    assert set(result.scores.index) == set(frame.index) - {65}
    assert np.isfinite(result.coefficients["VIP PLS"]).all()
    changed = frame.copy()
    changed.loc[test, "Y"] += 1000.0
    again = compare_supervised(changed, ["X", "Z"], "Y", train, test, 2, 1.0)
    pd.testing.assert_frame_equal(again.coefficients, result.coefficients)


def test_class_transitions_skip_missing_labels_campaign_changes_and_acquisition_gaps():
    time = pd.Series(
        pd.Timestamp("2025-01-01") + pd.to_timedelta([0, 1, 2, 3, 6, 7, 8, 9], unit="h")
    )
    labels = pd.Series(["a", "b", "a", "b", "a", "b", "a"], index=[0, 1, 2, 3, 4, 6, 7])
    batches = pd.Series(["A", "A", "B", "B", "B", "B", "B", "B"])
    changes = class_transitions(labels, time, campaign=batches, max_gap_minutes=90)
    assert changes.index.tolist() == [1, 3, 7]
