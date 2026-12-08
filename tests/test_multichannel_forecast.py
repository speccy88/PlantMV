import numpy as np
import pandas as pd
import pytest

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.multichannel_forecast import MultichannelSettings, run_multichannel


def fixture(n=870):
    t = np.arange(n)
    return pd.DataFrame(
        {
            "Heure": pd.date_range("2025-01-01", periods=n, freq="5min", tz="UTC"),
            "Y": t * 3.0,
            "Z": t * 2.0,
            "X": t,
            "Campagne": "A",
        }
    )


def config(**kwargs):
    return MultichannelSettings(
        **(
            {
                "time_column": "Heure",
                "targets": ["Z", "Y"],
                "inputs": ["X"],
                "horizons": [1, 6],
                "run_column": "Campagne",
                "max_training_windows": 4,
            }
            | kwargs
        )
    )


def forecast(contexts, h):
    assert contexts.shape[1:] == (512, 3)
    return contexts[:, -1:, :2] + np.arange(1, h + 1)[None, :, None] * np.array([2, 3])


def test_historical_context_label_split_and_paired_origins_per_target():
    df = fixture()
    cfg = config()
    record = []

    def train(x, y):
        assert x.shape == (4, 512, 3) and y.shape == (4, 6, 2)
        assert np.allclose(x[:, -1, 0] + 2, y[:, 0, 0])
        record.append(y.copy())
        return forecast

    result = run_multichannel(df, cfg, predictor=forecast, trainer=train)
    obs = result.predictions
    assert result.used_training_windows == 4 and result.last_training_target < result.cutoff
    assert result.used_origins == result.candidate_origins
    assert set(obs.Cible) == {"Z", "Y"}
    assert obs.groupby(["Horizon", "Cible", "Ligne cible"])["Méthode"].nunique().eq(3).all()
    assert result.metrics.loc[result.metrics["Méthode"] != "Persistance", "MAE"].eq(0).all()
    assert record[0].max() == 3 * (int(len(df) * 0.75) - 1)
    edited = df.copy()
    after = obs["Ligne origine"].min() + 1
    edited.loc[after:, ["Z", "Y", "X"]] += 123456.0
    changed = run_multichannel(edited, cfg, predictor=forecast, trainer=train)
    np.testing.assert_array_equal(record[0], record[1])
    first = obs[obs["Ligne origine"].eq(after - 1)]
    pd.testing.assert_series_equal(
        first["Prévision"], changed.predictions.loc[first.index, "Prévision"]
    )
    future = run_multichannel(df, cfg, predictor=forecast, trainer=train, future=True)
    assert future.last_training_target == df.Heure.iloc[-1] and "Mesure" not in future.predictions
    assert future.predictions["Date cible"].min() > df.Heure.iloc[-1]


def test_eligibility_requires_continuous_run_past_inputs_and_only_future_targets():
    df = fixture(520)
    cfg = config(train_fraction=0.987, horizons=[1, 3])
    df.loc[516, "X"] = np.nan
    result = run_multichannel(df, cfg, predictor=forecast)
    assert set(result.predictions["Ligne origine"]) == {512, 513, 514, 515}
    assert result.candidate_origins == 5
    with pytest.raises(ConfigurationError, match="origine admissible"):
        run_multichannel(df, cfg, future=True)
    df["X"] = range(len(df))
    df.loc[513:, "Campagne"] = "B"
    with pytest.raises(ConfigurationError, match="origine admissible"):
        run_multichannel(df, cfg, predictor=forecast)
    df["Campagne"] = "A"
    gaps = df.index.delete(508)
    with pytest.raises(ConfigurationError, match="origine admissible"):
        run_multichannel(df, cfg, source_rows=gaps, predictor=forecast)
