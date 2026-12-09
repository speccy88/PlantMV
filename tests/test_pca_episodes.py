# ruff: noqa: RUF001
"""Sequential diagnostics keep gaps, row identities and physical elapsed times explicit."""

import numpy as np
import pandas as pd
import pytest
from worksheet_navigation import open_view

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.exercise_pca import fit_exercise_pca
from plant_energy_modeler.pca_contributions import contribution_values
from plant_energy_modeler.pca_drift import drift_statistics, rolling_correlation
from plant_energy_modeler.pca_episodes import (
    EpisodeOptions,
    episode_table,
    observation_segments,
)


def test_episodes_split_at_gaps_unknown_measurements_campaigns_and_hidden_rows() -> None:
    minutes = [0, 1, 2, 3, 4, 5, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]
    axis = pd.Series(pd.Timestamp("2025-01-01") + pd.to_timedelta(minutes, unit="min"))
    campaign = pd.Series(["A"] * 8 + ["B"] * 8)
    campaign.iloc[12] = None
    data = pd.DataFrame({"T²": 3.0, "SPE": 1.0}, index=axis.index)
    data.at[2, "T²"] = 2.0  # exactly the limit
    data.loc[4] = np.nan
    data.loc[9] = [0, 4]  # SPE-only joins T² event
    axis = axis.drop(14)
    events = episode_table(
        data,
        axis,
        {"T²": 2, "SPE": 1},
        campaign=campaign,
        options=EpisodeOptions(tolerated_points=1),
    )
    assert events["Lignes"].tolist() == [(0, 1, 3), (5,), (6, 7), (8, 9, 10, 11), (13,), (15,)]
    assert events.at[0, "Durée"] == pd.Timedelta(3, unit="min")
    assert events.at[0, "Dépassements"] == 3
    assert events.at[0, "Observations"] == 4
    assert events.at[3, "Indicateur"] == "T² + SPE"
    qualified = episode_table(
        data,
        axis,
        {"T²": 2.0, "SPE": 1.0},
        campaign=campaign,
        options=EpisodeOptions(tolerated_points=1, min_consecutive=2, min_minutes=2),
    )
    assert qualified["Lignes"].tolist() == [(0, 1, 3), (8, 9, 10, 11)]
    nodates = episode_table(
        data, axis.reset_index(drop=True).index.to_series() + 1, {"T²": 2.0, "SPE": 1.0}
    )
    assert nodates["Durée"].isna().all()


def test_source_order_unknown_times_and_exact_minimum_streak() -> None:
    axis = pd.Series(pd.to_datetime(["2025-01-02", "2025-01-01", None, "2025-01-04"]))
    indicators = pd.DataFrame({"T²": [4] * 4, "SPE": [1] * 4})
    events = episode_table(indicators, axis, {"T²": 2, "SPE": 2})
    assert events["Lignes"].tolist() == [(0,), (1,), (3,)]
    indicators["T²"] = [3, 0, 3, 0]
    events = episode_table(
        indicators,
        pd.Series(range(4)),
        {"T²": 2, "SPE": 2},
        options=EpisodeOptions(min_consecutive=2, tolerated_points=1),
    )
    assert events.empty
    with pytest.raises(ConfigurationError):
        episode_table(indicators, axis, {"T²": float("nan"), "SPE": 1})


def test_contribution_maps_preserve_signed_score_and_residual_identities() -> None:
    data = pd.DataFrame(np.random.default_rng(31).normal(size=(90, 5)), columns=list("abcde"))
    data.loc[71, "a"] = np.nan
    model = fit_exercise_pca(data.iloc[:60], list(data), 2)
    projection = model.project(data)
    spe = contribution_values(model, projection, "SPE")
    residual = contribution_values(model, projection, "Résidu standardisé signé")
    assert 71 not in residual.index
    np.testing.assert_allclose(residual**2, spe)
    for cp in projection.scores:
        contributions = contribution_values(model, projection, cp)
        np.testing.assert_allclose(contributions.sum(axis=1), projection.scores[cp])
    summed = contribution_values(model, projection, "T² quadratique").sum(axis=1)
    np.testing.assert_allclose(summed, projection.indicators["T²"])


def test_ewma_page_cusum_and_distribution_changes_reset_at_boundaries() -> None:
    reference = pd.Series([-1.0, 0, 1])  # mean=0, sample SD=1
    signal = pd.Series([0.0, 0.0, 2.0, 2.0, np.nan, 2.0, 2.0, -2.0, -2.0, -2.0])
    axis = pd.Series(range(len(signal)))
    segments = observation_segments(axis, signal.notna(), pd.Series(["A"] * 7 + ["B"] * 3))
    result = drift_statistics(
        signal, reference, segments, window=2, alpha=0.5, allowance=0.5, threshold=2.0
    )
    np.testing.assert_allclose(result["EWMA"].iloc[[1, 2, 3, 5, 6, 7]], [0, 1, 1.5, 1, 1.5, -1])
    assert result.at[3, "Distance de distribution"] == pytest.approx(1)
    assert result.at[3, "Moyenne mobile"] == pytest.approx(2)
    assert result.at[3, "Écart-type mobile"] == pytest.approx(0)
    assert result.at[3, "Dépassement CUSUM"]
    assert result.at[3, "CUSUM +"] == pytest.approx(3)
    assert pd.isna(result.at[4, "Dépassement CUSUM"])
    assert result.at[5, "CUSUM +"] == pytest.approx(1.5)
    assert result.at[7, "CUSUM −"] == pytest.approx(-1.5)
    assert not result.at[7, "Dépassement CUSUM"]
    constant = drift_statistics(signal, reference * 0, segments, window=2, alpha=0.5)
    assert constant["CUSUM +"].isna().all()
    corr = rolling_correlation(signal, signal, segments, 2)
    assert corr.at[2] == pytest.approx(1.0)
    assert corr.drop(index=2).isna().all()


def test_select_an_episode_then_read_the_same_rows_on_the_contribution_map(tmp_path, monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    from plant_energy_modeler.workbench import observation_source_key, save_source_snapshot

    x = np.arange(72.0)
    frame = pd.DataFrame(
        {
            "Date": pd.date_range("2025-03-01", periods=len(x), freq="10min"),
            "A": np.sin(x / 5),
            "B": np.sin(x / 5) + 0.08 * np.cos(x / 3),
            "C": np.cos(x / 4),
        }
    )
    frame.loc[53:56, "B"] += 2.0
    path = save_source_snapshot(tmp_path, "épisodes.parquet", frame.to_parquet(index=False))
    key = observation_source_key(path, None, None)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=40).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    open_view(app, "Diagnostics ACP")
    app.radio(key=f"diag_page_{key}").set_value("Épisodes et dérives").run()
    assert not app.exception
    prefix = f"diag_episode_{key}"
    app.button(key=f"{prefix}_select").click().run()
    rows = app.session_state[f"observation_selection_{key}"]
    assert rows
    context = app.session_state[f"diag_selected_episode_{key}"]
    assert context["rows"] == list(rows)
    assert context["details"]["Début"] and context["details"]["Fin"]
    assert int(context["details"]["Dépassements"]) == len(rows)
    assert len(context["limits"]) == 2
    assert '"variables"' in context["model"]
    app.radio(key=f"{prefix}_panel").set_value("Carte des contributions").run()
    app.selectbox(key=f"{prefix}_metric").set_value("Résidu standardisé signé").run()
    assert not app.exception
    assert app.session_state[f"observation_selection_{key}"] == rows
    app.radio(key=f"{prefix}_panel").set_value("Dérives et corrélations mobiles").run()
    app.selectbox(key=f"{prefix}_source").set_value("Résidu standardisé signé").run()
    assert app.get("plotly_chart") and not app.exception
    app.selectbox(key=f"{prefix}_source").set_value("Corrélation mobile").run()
    assert app.get("plotly_chart") and not app.exception
