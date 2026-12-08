# ruff: noqa: RUF001
"""Paired, causal direct regressions on irregular observations and delayed releases."""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.process_forecast import (
    TARGET_ONLY,
    WITH_PROCESS,
    ProcessForecastSettings,
    compare_process_forecasts,
)


def series(n=320):
    rng = np.random.default_rng(241)
    x = rng.normal(size=n)
    y = 5 + np.roll(x, 1) * 2 + np.roll(x, 6) * 1.5 + rng.normal(0, 0.1, n)
    return pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=n, freq="h"),
            "y": y,
            "x": x,
            "z": rng.normal(size=n),
        }
    )


def settings(**opts):
    base = dict(
        clock="date",
        target="y",
        predictors=["x", "z"],
        lags=[0, 1],
        horizons=[1, 6],
        methods=["OLS", "PLS", "Ridge", "Elastic Net"],
    )
    return ProcessForecastSettings(**(base | opts))


def test_direct_methods_use_exactly_paired_origins_and_physical_units():
    f = series()
    r = compare_process_forecasts(f, settings(validation_folds=2))
    by_method = r.metrics.set_index(["Période", "Horizon", "Information", "Méthode"])
    for (phase, h), table in r.predictions.groupby(["Période", "Horizon"]):
        ref = table[table.Méthode == "Persistance"]
        for (scope, method), part in table.groupby(["Information", "Méthode"]):
            np.testing.assert_array_equal(part["Ligne origine"], ref["Ligne origine"])
            expected = f.y.iloc[part["Ligne cible"]].to_numpy()
            pred = part["Prévu"].to_numpy()
            assert np.isfinite(pred).all()
            metric = by_method.loc[(phase, h, scope, method)]
            np.testing.assert_allclose(
                [metric.MAE, metric.RMSE],
                [abs(expected - pred).mean(), np.sqrt(((expected - pred) ** 2).mean())],
            )
        orig = ref["Ligne origine"].to_numpy()
        np.testing.assert_allclose(ref["Prévu"], f.y.iloc[orig])
        np.testing.assert_array_equal(
            f.date.iloc[orig].to_numpy() + np.timedelta64(h, "h"), ref["Date cible"].to_numpy()
        )
    assert r.folds.Période.tolist() == ["Validation 1", "Validation 2", "Test"]
    assert r.folds["Origines d’apprentissage"].is_monotonic_increasing
    row = r.metrics.query("Période=='Test' and Méthode=='OLS' and Horizon==1").set_index(
        "Information"
    )
    assert row.loc[WITH_PROCESS, "Gain de MAE avec procédé"] == pytest.approx(
        row.loc[TARGET_ONLY, "MAE"] - row.loc[WITH_PROCESS, "MAE"]
    )


def test_interval_ends_at_issue_time_and_1005_release_is_not_used_at_1000():
    f = series()
    issued = pd.Timestamp("2025-01-11 10:00")
    pos = f.index[f.date == issued - timedelta(hours=1)][0]
    opts = settings(
        stamp="start",
        methods=["OLS"],
        predictors=["x"],
        lags=[0],
        validation_dates=["2025-01-05 00:00"],
        test_date="2025-01-10 00:00",
    )
    altered = f.copy()
    altered.loc[pos:, "x"] += 250

    def first(frame, cfg):
        table = compare_process_forecasts(frame, cfg).predictions
        rows = table[
            (table.Information == WITH_PROCESS)
            & (table.Horizon == 6)
            & (table["Date origine"] == issued)
        ]
        assert len(rows) == 1
        row = rows.iloc[0]
        assert row["Début de l’intervalle cible"] == pd.Timestamp("2025-01-11 15:00")
        assert row["Date cible"] == pd.Timestamp("2025-01-11 16:00")
        assert row["Ligne origine"] == pos
        return row["Prévu"]

    delayed = opts.model_copy(update={"delay_minutes": {"x": 5}})
    assert first(f, delayed) == first(altered, delayed)
    assert abs(first(f, opts) - first(altered, opts)) > 10


@pytest.mark.parametrize(("minutes", "age"), [(0.5, 1), (0.50000000001, 2)])
def test_fractional_publication_delay_at_the_exact_sampling_boundary(minutes, age):
    f = series(100)
    f["date"] = pd.date_range("2025-01-01", periods=len(f), freq="30s")
    cfg = settings(lags=[0], horizons=[1], methods=["Ridge"], delay_minutes={"x": minutes})
    result = compare_process_forecasts(f, cfg)
    assert result.features.set_index("Variable").loc["x", "Ancienneté effective (pas)"] == age


def test_first_test_forecasts_ignore_every_later_measure_including_target():
    f = series()
    cfg = settings(calendar=True, rolling_window=3, delay_minutes={"y": 5, "x": 70})
    cutoff = 256
    orig = compare_process_forecasts(f, cfg)
    mutated = f.copy()
    mutated.loc[cutoff:, ["x", "y", "z"]] += 550
    changed = compare_process_forecasts(mutated, cfg)

    def issued(result):
        return result.predictions.loc[
            result.predictions["Ligne origine"] == cutoff - 1
        ].sort_values(["Horizon", "Information", "Méthode"])

    a, b = issued(orig), issued(changed)
    assert len(a) == 18
    np.testing.assert_array_equal(a["Prévu"], b["Prévu"])
    np.testing.assert_allclose(a["Mesuré"] + 550, b["Mesuré"])
    assert (orig.folds["Fin d’apprentissage disponible"] <= orig.folds["Première émission"]).all()
    lin = orig.features.query("Variable=='x' and `Fenêtre de moyenne (pas)`==3").iloc[0]
    assert lin["Ancienneté effective (pas)"] == 2


def test_missing_rows_are_not_compressed_and_missing_future_input_is_not_needed():
    f = series()
    f.loc[200, "x"] = np.nan
    subset = f.index.difference([260])
    cfg = settings(methods=["OLS"], lags=[0, 3], horizons=[1, 6], delay_minutes={"x": 5})
    r = compare_process_forecasts(f, cfg, subset)
    ids = r.predictions["Ligne origine"].unique()
    assert set(ids).isdisjoint(range(254, 265))
    # A measurement at 200 can make x unavailable at 201 and 204, not at origin 199.
    assert 201 not in ids and 204 not in ids and 199 in ids
    f.loc[f.index[-1], "x"] = np.nan
    future = compare_process_forecasts(f, cfg, future=True).predictions
    assert set(future["Date cible"]) == {f.date.iloc[-1] + timedelta(hours=h) for h in cfg.horizons}
    assert future["Mesuré"].isna().all() and future["Prévu"].notna().all()
    with pytest.raises(ConfigurationError, match="incomplet"):
        compare_process_forecasts(f, cfg.model_copy(update={"delay_minutes": {}}), future=True)


def test_dst_origin_preserves_elapsed_horizon_and_source_positions():
    f = series(120)
    f["date"] = pd.date_range("2025-10-30", periods=len(f), freq="h", tz="America/Toronto")
    f = f.iloc[::-1].reset_index(drop=True)
    cfg = settings(
        methods=["Ridge"],
        horizons=[1, 6],
        validation_dates=["2025-10-31T12:00:00-04:00"],
        test_date="2025-11-02T00:00:00-04:00",
    )
    rows = compare_process_forecasts(f, cfg).predictions
    assert rows["Date origine"].dt.tz is not None
    assert (
        rows["Date cible"] - rows["Date origine"] == pd.to_timedelta(rows.Horizon, unit="h")
    ).all()
    np.testing.assert_allclose(rows["Mesuré"], f.y.iloc[rows["Ligne cible"]])


def test_invalid_or_too_short_config_is_actionable():
    with pytest.raises(ValidationError, match="distincts"):
        settings(predictors=["y"])
    with pytest.raises(ValidationError, match="absente"):
        settings(delay_minutes={"unknown": 1})
    with pytest.raises(ConfigurationError, match="trop courte"):
        compare_process_forecasts(series(24), settings(horizons=[48]))
    with pytest.raises(ConfigurationError, match="coupures"):
        compare_process_forecasts(
            series(80), settings(validation_dates=["2025-01-03"], test_date="2025-01-02")
        )


def test_xgboost_and_rank_deficient_pls():
    pytest.importorskip("xgboost")
    f = series(100)
    f["z"] = f.x
    r = compare_process_forecasts(
        f, settings(methods=["XGBoost", "PLS"], horizons=[1], pls_components=10)
    )
    assert set(r.metrics.Méthode) == {"XGBoost", "PLS", "Persistance"}
    assert np.isfinite(r.predictions["Prévu"]).all()


def test_test_end_and_mase_are_independent_of_later_observations():
    f = series()
    config = settings(
        methods=["OLS"],
        validation_dates=["2025-01-04"],
        test_date="2025-01-08",
        test_end="2025-01-10",
        seasonal_period=24,
        delay_minutes={"y": 5},
    )
    result = compare_process_forecasts(f, config)
    assert result.predictions.query("Période=='Test'")["Date cible"].max() < pd.Timestamp(
        "2025-01-10"
    )
    last_issue = pd.Timestamp("2025-01-07 23:00")
    published = f[f.date + timedelta(minutes=5) <= last_issue].y.to_numpy()
    scale = np.abs(published[24:] - published[:-24]).mean()
    test = result.metrics.query("Période=='Test'")
    np.testing.assert_allclose(test.MASE, test.MAE / scale)
