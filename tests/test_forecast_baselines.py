"""Regression tests for direct linear forecasts, seasonal comparators and IBM TTM cohorts."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.preprocessing import StandardScaler

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.forecasting import ForecastSettings, evaluate_forecast, forecast_next


def _data(n):
    return pd.DataFrame(
        {"Time": pd.date_range("2025-01-01", periods=n, freq="h"), "kW": np.arange(n, dtype=float)}
    )


def _settings(**changes):
    values = dict(
        target="kW",
        time_column="Time",
        context_length=6,
        seasonal_period=4,
        horizons=[1, 2, 6],
        train_fraction=0.7,
    )
    return ForecastSettings(**(values | changes))


def test_seasonal_phase_repeats_and_mase_uses_only_dated_training_pairs():
    raw = _data(80).drop(index=[10]).reset_index(drop=True)
    raw.loc[20, "kW"] = np.nan
    # Vary the training differences and put a large discontinuity in the test.
    raw["kW"] *= np.linspace(1, 2, len(raw))
    cut = int(len(raw) * 0.7)
    raw.loc[cut:, "kW"] += 750
    cfg = _settings(method="seasonal_naive", horizons=[1, 4, 6])
    result = evaluate_forecast(raw, cfg)
    baseline = evaluate_forecast(raw, cfg.model_copy(update={"method": "persistence"}))
    assert result.predictions[["Ligne origine", "Ligne cible"]].equals(
        baseline.predictions[["Ligne origine", "Ligne cible"]]
    )
    y = raw.loc[: cut - 1].set_index("Time")["kW"]
    differences = (y - y.shift(freq="4h")).dropna().abs()
    assert result.mase_pairs == len(differences)
    assert result.mase_scale == pytest.approx(differences.mean())
    for horizon, group in result.predictions.groupby("Horizon"):
        past = group["Ligne origine"] - 3 + (horizon - 1) % 4
        np.testing.assert_array_equal(group["Prévu"], raw["kW"].iloc[past])
        error = group["Mesuré"] - group["Prévu"]
        metric = result.metrics.set_index("Horizon").loc[horizon]
        assert metric["Biais"] == pytest.approx(error.mean())
        assert metric["P95 erreur absolue"] == pytest.approx(error.abs().quantile(0.95))
        assert metric["MASE"] == pytest.approx(error.abs().mean() / differences.mean())
    future = forecast_next(
        _data(1000),
        _settings(
            method="seasonal_naive", seasonal_period=24, context_length=48, horizons=[1, 6, 24, 25]
        ),
    )
    assert future["Prévu"].tolist() == [976, 981, 999, 976]


def test_missing_seasonal_scale_and_invalid_context_are_reported():
    raw = _data(20)
    raw["kW"] = 0.0
    for season, scale, pairs in [(3, 0.0, 11), (60, None, 0)]:
        result = evaluate_forecast(raw, _settings(seasonal_period=season))
        assert result.mase_scale == scale
        assert result.mase_pairs == pairs
        assert result.metrics["MASE"].isna().all()
    with pytest.raises(ConfigurationError, match="période entière"):
        forecast_next(raw, _settings(method="seasonal_naive", seasonal_period=7))
    for cfg in [
        _settings(method="ttm"),
        _settings(method="ttm_tuned", context_length=512, horizons=[97]),
    ]:
        with pytest.raises(ConfigurationError, match=r"512.*96"):
            evaluate_forecast(raw, cfg)
        with pytest.raises(ConfigurationError, match=r"512.*96"):
            forecast_next(raw, cfg)


@pytest.mark.parametrize("method", ["ridge", "elastic_net"])
def test_direct_lag_regression_matches_independent_training_only_fit(method):
    raw = _data(110)
    raw["kW"] = np.sin(raw["kW"] / 7) * 15 + raw["kW"] / 2
    raw = raw.iloc[::-1].reset_index(drop=True)
    y = raw["kW"].to_numpy()[::-1]
    cfg = _settings(method=method)
    offsets = np.array(cfg.horizons)
    cut = int(len(raw) * cfg.train_fraction)

    def independently_fit(train_end, origins):
        training = np.arange(cfg.context_length - 1, train_end - max(offsets))
        x = np.array([y[o - cfg.context_length + 1 : o + 1] for o in training])
        x_scale = StandardScaler().fit(x)
        x_test = x_scale.transform([y[o - cfg.context_length + 1 : o + 1] for o in origins])
        target = np.column_stack([y[training + h] for h in offsets])
        y_scale = StandardScaler().fit(target)
        predicted = []
        for i in range(len(offsets)):
            fit = (
                Ridge(alpha=cfg.ridge_alpha)
                if method == "ridge"
                else ElasticNet(
                    alpha=cfg.elastic_alpha, l1_ratio=cfg.elastic_l1_ratio, max_iter=10000
                )
            )
            fit.fit(x_scale.transform(x), y_scale.transform(target)[:, i])
            predicted.append(fit.predict(x_test))
        return y_scale.inverse_transform(np.column_stack(predicted))

    evaluated = evaluate_forecast(raw, cfg)
    test = np.arange(cut - 1, len(y) - max(offsets))
    expected = independently_fit(cut, test)
    np.testing.assert_allclose(evaluated.predictions["Prévu"], expected.ravel())
    changed = raw.copy()
    changed.loc[: len(raw) - cut - 1, "kW"] += 1e4
    repeated = evaluate_forecast(changed, cfg)
    np.testing.assert_allclose(repeated.predictions["Prévu"].iloc[:3], expected[0])
    future = forecast_next(raw, cfg)
    np.testing.assert_allclose(future["Prévu"], independently_fit(len(y), [len(y) - 1])[0])
    constant = raw.assign(kW=8.5)
    np.testing.assert_array_equal(forecast_next(constant, cfg)["Prévu"], [8.5] * len(offsets))


def test_ttm_unadapted_and_decoder_use_identical_scoring_windows_and_future_lineage():
    raw = _data(780)
    cfg = _settings(method="ttm", context_length=512, horizons=[1, 3], train_fraction=0.7)
    # A missing label early in the training region still leaves complete test contexts.
    raw.loc[5, "kW"] = np.nan
    trained = []

    def predictor(contexts, horizon):
        assert contexts.shape[1] == 512 and horizon == 3
        return contexts[:, -1:] + np.arange(1, horizon + 1)

    def trainer(contexts, targets):
        assert targets.shape[1] == 3 and np.isfinite(contexts).all() and np.isfinite(targets).all()
        trained.append((contexts.copy(), targets.copy()))
        return predictor

    base = evaluate_forecast(raw, cfg, predictor=predictor)
    tuned = cfg.model_copy(update={"method": "ttm_tuned", "tuning_max_windows": 5})
    adaptation = evaluate_forecast(raw, tuned, trainer=trainer)
    assert len(trained) == 1 and trained[0][0].shape == (5, 512)
    assert trained[0][1].max() < len(raw) * cfg.train_fraction
    assert adaptation.training_audit.last_label_time < adaptation.cutoff
    pd.testing.assert_frame_equal(adaptation.predictions, base.predictions)
    assert base.metrics["MAE"].tolist() == [0, 0]
    changed = raw.copy()
    changed.loc[changed["Time"] >= adaptation.cutoff, "kW"] += 1e5
    evaluate_forecast(changed, tuned, trainer=trainer)
    np.testing.assert_array_equal(trained[0][1], trained[1][1])
    frozen_future = forecast_next(raw, cfg, predictor=predictor)
    adapted_future = forecast_next(raw, tuned, trainer=trainer)
    np.testing.assert_array_equal(adapted_future["Prévu"], frozen_future["Prévu"])
    assert adapted_future.attrs["training_audit"].last_label_time == raw.iloc[-1]["Time"]
    assert trained[-1][1].max() == 779


def test_zero_shot_requires_test_context_but_no_train_windows():
    raw = _data(525)
    cfg = _settings(method="ttm", context_length=512, train_fraction=0.5)

    def repeat(contexts, horizon):
        return np.repeat(contexts[:, -1:], horizon, axis=1)

    result = evaluate_forecast(raw, cfg, predictor=repeat)
    assert result.train_origins == 0 and result.test_origins > 0
    with pytest.raises(ConfigurationError, match="fenêtres complètes"):
        evaluate_forecast(raw, cfg.model_copy(update={"method": "ttm_tuned"}))


def test_calendar_fold_keeps_all_labels_inside_block_with_filters_and_shared_origins():
    raw = _data(130)
    raw["Time"] = raw["Time"].dt.tz_localize("America/Toronto")
    raw = raw.iloc[::-1].reset_index(drop=True)
    rows = raw.index[raw["kW"] != 28]
    start = raw["Time"].iloc[129 - 82]
    end = start + pd.Timedelta(17, unit="h")
    cfg = _settings(method="ridge", horizons=[2, 6])
    bounds = dict(evaluation_start=start, evaluation_end=end, source_rows=rows)
    ridge = evaluate_forecast(raw, cfg, **bounds)
    persistence = evaluate_forecast(raw, cfg.model_copy(update={"method": "persistence"}), **bounds)
    assert ridge.cutoff == start and ridge.evaluation_end == end
    assert ridge.utc
    assert ridge.test_origins == 12
    result = ridge.predictions
    assert result["Date cible"].ge(start).all() and result["Date cible"].lt(end).all()
    assert result["Date origine"].min() == start - pd.Timedelta(1, unit="h")
    np.testing.assert_array_equal(
        result[["Ligne origine", "Ligne cible"]],
        persistence.predictions[["Ligne origine", "Ligne cible"]],
    )
    changed = raw.copy()
    changed.loc[changed["Time"] >= end, "kW"] = -7e7
    rerun = evaluate_forecast(changed, cfg.model_copy(update={"train_fraction": 0.2}), **bounds)
    pd.testing.assert_frame_equal(ridge.predictions, rerun.predictions)
    pd.testing.assert_frame_equal(ridge.metrics, rerun.metrics)
    fixed_clock = evaluate_forecast(
        raw,
        cfg,
        evaluation_start=start.tz_convert("UTC").tz_localize(None),
        evaluation_end=end,
        source_rows=rows,
    )
    pd.testing.assert_frame_equal(ridge.predictions, fixed_clock.predictions)


def test_calendar_fold_checks_bounds_and_can_truncate_history_for_a_fraction_split():
    raw = _data(100)
    cfg = _settings(method="persistence")
    end = raw["Time"].iloc[80]
    assert evaluate_forecast(raw, cfg, evaluation_end=end).cutoff == raw["Time"].iloc[56]
    for value, message in [
        ("incorrect", "date valide"),
        (end, "doit suivre"),
        (end.tz_localize("UTC"), "dates locales"),
    ]:
        with pytest.raises(ConfigurationError, match=message):
            evaluate_forecast(raw, cfg, evaluation_start=value, evaluation_end=end)


def test_bolt_zero_shot_extracts_requested_horizons_and_checks_native_limits():
    raw = _data(85)
    cfg = _settings(method="bolt", context_length=80, horizons=[1, 3], train_fraction=0.6)

    def predict(contexts, horizon):
        assert contexts.shape[1] == 80 and horizon == 3
        return contexts[:, -1:] + np.arange(1, horizon + 1)

    result = evaluate_forecast(raw, cfg, predictor=predict)
    assert result.train_origins == 0 and result.test_origins == 3
    np.testing.assert_array_equal(result.metrics["MAE"], [0, 0])
    np.testing.assert_array_equal(forecast_next(raw, cfg, predictor=predict)["Prévu"], [85, 87])
    for changes in [{"context_length": 2049}, {"horizons": [65]}]:
        with pytest.raises(ConfigurationError, match="Chronos-Bolt"):
            evaluate_forecast(raw, cfg.model_copy(update=changes), predictor=predict)
