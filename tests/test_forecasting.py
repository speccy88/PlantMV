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
