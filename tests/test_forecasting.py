import sys

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.forecasting import ForecastSettings, evaluate_forecast, forecast_next


def _series(n=70):
    return pd.DataFrame(
        {
            "Heure": pd.date_range("2026-03-07", periods=n, freq="h", tz="America/Toronto"),
            "Vapeur": np.arange(n, dtype=float),
        }
    )


def _settings(**changes):
    return ForecastSettings(
        **{
            "target": "Vapeur",
            "time_column": "Heure",
            "context_length": 4,
            "horizons": [1, 3],
            "train_fraction": 0.60,
            **changes,
        }
    )


def test_common_origins_preserve_grid_source_ids_and_unobserved_targets():
    raw = _series()
    raw.loc[56, "Vapeur"] = np.nan
    raw = raw.iloc[::-1].reset_index(drop=True)
    # A filter excludes 52 h. The duplicate DataFrame index deliberately differs from row IDs.
    rows = [i for i in range(70) if i != 69 - 52]
    raw.index = ["source"] * len(raw)
    baseline = evaluate_forecast(raw, _settings(), source_rows=rows)
    called = []

    def adapter(contexts, horizon):
        called.extend(contexts.tolist())
        # This artificial predictor extrapolates a unit slope using only the supplied past.
        return contexts[:, -1, None] + np.arange(1, horizon + 1)

    result = evaluate_forecast(
        raw, _settings(method="foundation"), source_rows=rows, predictor=adapter
    )
    expected = [
        i
        for i in range(40, 67)
        if all(t != 52 for t in range(i - 3, i + 4))
        and 56 not in [*range(i - 3, i + 1), i + 1, i + 3]
    ]
    assert called == [list(range(i - 3, i + 1)) for i in expected]
    predicted = result.predictions
    assert result.utc and result.cadence == pd.Timedelta(1, unit="h")
    assert result.cutoff == pd.Timestamp("2026-03-07T05:00Z") + pd.Timedelta(41, unit="h")
    assert predicted["Date cible"].iloc[0] == raw["Heure"].iloc[predicted["Ligne cible"].iloc[0]]
    assert [list(g["Ligne origine"]) for _, g in predicted.groupby("Horizon")] == [
        [69 - i for i in expected],
        [69 - i for i in expected],
    ]
    assert predicted["Ligne cible"].tolist() == [69 - i - h for i in expected for h in (1, 3)]
    assert np.all(
        predicted["Date cible"] - predicted["Date origine"]
        == pd.to_timedelta(predicted["Horizon"], unit="h")
    )
    pd.testing.assert_frame_equal(
        baseline.predictions.drop(columns="Prévu"), result.predictions.drop(columns="Prévu")
    )
    assert result.metrics["MAE"].tolist() == [0, 0]
    assert result.metrics["RMSE persistance"].tolist() == [1, 3]
    assert baseline.metrics["Biais"].tolist() == [1, 3]
    assert result.train_origins == 35
    assert result.test_origins == len(expected)


def test_invalid_input_and_foundation_output_are_rejected():
    raw = _series(25)
    with pytest.raises(ValidationError):
        _settings(horizons=[2, 2])
    with pytest.raises(ValidationError):
        _settings(horizons=[0])
    for corrupted, match in [
        (pd.concat([raw, raw.iloc[[1]]]), "une seule observation"),
        (raw.iloc[:3], "trop courte|manquent"),
    ]:
        with pytest.raises(ConfigurationError, match=match):
            evaluate_forecast(corrupted, _settings())
    with pytest.raises(ConfigurationError, match="identifiants"):
        evaluate_forecast(raw, _settings(), source_rows=[0, 1, 5, 1])
    for adapter, match in [
        (None, "Chargez"),
        (lambda x, h: np.ones(len(x)), "dimensions"),
        (lambda x, h: np.full((len(x), h), np.nan), "non finies"),
    ]:
        with pytest.raises(ConfigurationError, match=match):
            evaluate_forecast(raw, _settings(method="foundation"), predictor=adapter)


def test_missing_torch_leaves_persistence_available(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    raw = _series(25)
    with pytest.raises(ConfigurationError, match="extra torch"):
        evaluate_forecast(raw, _settings(method="gru"))
    assert evaluate_forecast(raw, _settings()).test_origins == 8


def test_real_cpu_gru_uses_only_training_targets_and_restores_global_rng():
    torch = pytest.importorskip("torch")
    raw = _series(55)
    raw["Vapeur"] = np.sin(raw["Vapeur"] / 3) + raw["Vapeur"] / 50
    cfg = _settings(method="gru", epochs=3, hidden_size=4)
    rng = torch.random.get_rng_state().clone()
    result = evaluate_forecast(raw, cfg)
    assert torch.equal(rng, torch.random.get_rng_state())
    changed = raw.copy()
    split = int(len(raw) * cfg.train_fraction)
    changed.loc[split:, "Vapeur"] += 500.0
    other = evaluate_forecast(changed, cfg)
    np.testing.assert_allclose(
        result.predictions["Prévu"].iloc[:2],
        other.predictions["Prévu"].iloc[:2],
        rtol=1e-6,
        atol=1e-6,
    )
    assert not np.allclose(result.predictions["Prévu"], result.predictions["Persistance"])
    assert not np.allclose(
        result.predictions["Prévu"].iloc[2:], other.predictions["Prévu"].iloc[2:]
    )
    assert result.predictions["Ligne origine"].iloc[0] == split - 1
    assert np.isfinite(result.metrics["RMSE"]).all()


def test_future_uses_latest_complete_context_and_only_requested_horizons():
    # A baseline/adapter can be applied even with fewer observations than the forecast horizon.
    raw = _series(5).iloc[::-1].reset_index(drop=True)
    config = _settings(context_length=5, horizons=[24, 1, 6], train_fraction=0.01)
    result = forecast_next(raw, config)
    assert list(result["Horizon"]) == [1, 6, 24]
    assert list(result["Prévu"]) == [4.0, 4.0, 4.0]
    assert set(result["Ligne origine"]) == {0}
    assert result["Date origine"].iloc[0].isoformat().endswith("+00:00")
    assert not {"Mesuré", "RMSE", "MAE", "Biais"}.intersection(result)
    assert np.all(
        result["Date cible"] - result["Date origine"] == pd.to_timedelta([1, 6, 24], unit="h")
    )
    calls = []

    def predictor(x, h):
        calls.append((x.tolist(), h))
        return x[:, -1, None] + np.arange(1, h + 1)

    future = forecast_next(
        raw, config.model_copy(update={"method": "foundation"}), predictor=predictor
    )
    assert calls == [([[0.0, 1.0, 2.0, 3.0, 4.0]], 24)]
    assert future["Prévu"].tolist() == [5.0, 10.0, 28.0]
    raw.loc[1, "Vapeur"] = np.nan
    with pytest.raises(ConfigurationError, match="dernier contexte est incomplet"):
        forecast_next(raw, config)
    with pytest.raises(ConfigurationError, match="dernier contexte est incomplet"):
        forecast_next(_series(10), config, source_rows=[0, 1, 2, 3, 4, 5, 6, 8, 9])
    with pytest.raises(ConfigurationError, match="entraîner le GRU"):
        forecast_next(_series(6), config.model_copy(update={"method": "gru"}))


def test_future_gru_refits_until_last_observed_row():
    pytest.importorskip("torch")
    data = _series(40)
    config = _settings(method="gru", hidden_size=4, epochs=2)
    first = forecast_next(data, config)
    second = forecast_next(data, config.model_copy(update={"train_fraction": 0.31}))
    pd.testing.assert_frame_equal(first, second)
    assert (first["Ligne origine"] == 39).all()
    assert np.isfinite(first["Prévu"]).all()
    assert not np.allclose(first["Prévu"], first["Persistance"])


def test_fine_tuning_excludes_incomplete_future_sequences_samples_and_preserves_common_test():
    # Source IDs run backwards. Omitted hours, and missing labels between +1 and +3,
    # must not become complete training examples just because their endpoints are finite.
    chronological = _series(110)
    chronological.loc[[16, 33, 86], "Vapeur"] = np.nan
    raw = chronological.iloc[::-1].reset_index(drop=True)
    keep = [row for row in range(len(raw)) if row not in {109 - 7, 109 - 90}]
    config = _settings(method="foundation_tuned", tuning_max_windows=7, train_fraction=0.4)
    callbacks = []
    predicted_batches = []

    def train(contexts, futures):
        callbacks.append((contexts.copy(), futures.copy()))

        def predict(inputs, horizon):
            predicted_batches.append(len(inputs))
            return np.repeat(inputs[:, -1:], horizon, axis=1)

        return predict

    result = evaluate_forecast(raw, config, source_rows=keep, trainer=train)
    plain = evaluate_forecast(
        raw, config.model_copy(update={"method": "persistence"}), source_rows=keep
    )
    pd.testing.assert_frame_equal(result.predictions, plain.predictions)
    assert len(callbacks) == 1 and sum(predicted_batches) == result.test_origins
    assert len(predicted_batches) > 1
    pd.testing.assert_frame_equal(result.metrics, plain.metrics)
    suffix = chronological.loc[chronological["Heure"].ge(result.cutoff)]
    split_hour = int(suffix.index.min())
    valid = [
        i for i in range(3, split_hour - 3) if not {7, 16, 33}.intersection(range(i - 3, i + 4))
    ]
    chosen = np.array(valid)[np.linspace(0, len(valid) - 1, 7, dtype=int)]
    inputs, futures = callbacks[0]
    np.testing.assert_array_equal(inputs, chosen[:, None] + np.arange(-3, 1))
    np.testing.assert_array_equal(futures, chosen[:, None] + np.arange(1, 4))
    audit = result.training_audit
    assert audit is not None
    assert audit.candidate_windows == plain.train_origins
    assert audit.eligible_windows == len(valid) < audit.candidate_windows
    assert audit.used_windows == 7 and audit.context_length == 4 and audit.max_horizon == 3
    assert audit.origin_rows == tuple(109 - chosen)
    assert audit.context_start_rows == tuple(109 - (chosen - 3))
    assert audit.label_end_rows == tuple(109 - (chosen + 3))
    assert audit.last_label_time < result.cutoff

    changed = raw.copy()
    selected = changed["Heure"].ge(result.cutoff)
    changed.loc[selected, "Vapeur"] += 7000
    repeated = evaluate_forecast(changed, config, source_rows=keep, trainer=train)
    assert repeated.training_audit == audit
    np.testing.assert_array_equal(callbacks[1][0], inputs)
    np.testing.assert_array_equal(callbacks[1][1], futures)
    assert result.predictions.iloc[0]["Prévu"] == repeated.predictions.iloc[0]["Prévu"]
    # A missing unrequested +2 in the test does not disqualify this origin from scoring.
    assert 109 - 84 in set(result.predictions["Ligne origine"])


def test_fine_tuning_future_uses_last_historical_label_and_records_utc_cadence():
    raw = _series(40).iloc[::-1].reset_index(drop=True)
    config = _settings(method="foundation_tuned", tuning_max_windows=1, train_fraction=0.15)
    seen = []

    def train(contexts, futures):
        seen.append((contexts.tolist(), futures.tolist()))
        return lambda x, h: x[:, -1, None] + np.arange(1, h + 1)

    result = forecast_next(raw, config, trainer=train)
    assert seen == [([[33.0, 34.0, 35.0, 36.0]], [[37.0, 38.0, 39.0]])]
    assert result["Prévu"].tolist() == [40.0, 42.0]
    audit = result.attrs["training_audit"]
    assert audit.origin_rows == (3,) and audit.label_end_rows == (0,)
    assert audit.eligible_windows == 34 and audit.used_windows == 1
    assert audit.last_label_time == result["Date origine"].iloc[0]
    assert result.attrs["cadence"] == pd.Timedelta(1, unit="h") and result.attrs["utc"]
    assert forecast_next(raw, _settings()).attrs.keys() == {"cadence", "utc"}


def test_fine_tuning_requires_real_trainer_and_fully_observed_future():
    raw = _series(45)
    cfg = _settings(method="foundation_tuned", context_length=1)
    with pytest.raises(ConfigurationError, match="modèle de fondation à ajuster"):
        evaluate_forecast(raw, cfg)
    with pytest.raises(ConfigurationError, match="pas renvoyé de modèle"):
        forecast_next(raw, cfg, trainer=lambda x, y: None)
    raw.loc[np.arange(len(raw)) % 4 == 2, "Vapeur"] = np.nan
    # +1 and +3 have valid data for some origins but no four-point run exists.
    assert evaluate_forecast(raw, cfg.model_copy(update={"method": "persistence"})).test_origins

    def unexpected(*args):
        pytest.fail("A trainer cannot run with missing output labels")

    with pytest.raises(ConfigurationError, match="tous les pas"):
        evaluate_forecast(raw, cfg, trainer=unexpected)
    with pytest.raises(ConfigurationError, match="tous les pas"):
        forecast_next(raw, cfg, trainer=unexpected)
