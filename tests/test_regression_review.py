"""Check replay, common cohorts, influence and actual elapsed lags independently."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from plant_energy_modeler.errors import ModelingError
from plant_energy_modeler.features import PERIOD_START_UTC as TIME
from plant_energy_modeler.regression_review import RegressionOptions, review_regression
from plant_energy_modeler.workbench import (
    SavedCandidate,
    run_sanitized_walkthrough,
)


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory) -> SavedCandidate:
    return run_sanitized_walkthrough(tmp_path_factory.mktemp("review")).candidate


def _controlled(saved: SavedCandidate, dates: pd.DatetimeIndex, mode: str = "") -> SavedCandidate:
    # Preserve the real artifact schema but provide a known OLS design and independent solution.
    first, second, third = saved.manifest["recipe"]["model_terms"]
    n = len(dates)
    u = np.arange(n, dtype=float)
    x = np.column_stack([u, np.sin(u), np.cos(u)])
    if mode == "unit":
        x[:, 2] = u == 0
    y = 45 + 2 * u - np.cos(u) + 0.4 * np.sin(2.1 * u)
    if mode == "perfect":
        y = 45 + 2 * u
    if mode == "missing":
        x[[5, -2], 2] = np.nan
    frame = pd.DataFrame(x, columns=[first, second, third])
    frame["target_energy_mwh"] = y
    frame[TIME] = dates
    mask = frame[[TIME]].copy()
    good = np.isfinite(x).all(axis=1)
    train = good & (u < n - 4)
    split = np.where(good, np.where(train, "train", "validation"), "not_eligible")
    mask["split"] = split
    mask["selected_for_model"] = good
    design = np.column_stack([np.ones(n), x])
    beta = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
    predictions = pd.DataFrame(
        {
            TIME: dates[good],
            "observation_index": np.arange(good.sum()),
            "split": split[good],
            "actual": y[good],
            "ols_predicted": design[good] @ beta,
        }
    )
    frequency = "hourly" if dates[1] - dates[0] == pd.Timedelta(1, unit="h") else "daily"
    features = saved.report_inputs.feature_manifest["recipe"] | {"prepared_frequency": frequency}
    recipe = saved.manifest["recipe"] | {
        "split": {"kind": "cutoff", "cutoff_utc": dates[-4].isoformat()},
        "prepared_frequency": frequency,
    }
    inputs = replace(
        saved.report_inputs,
        prepared_features=frame,
        included_rows=frame[[TIME]].assign(included=True),
        feature_manifest={"recipe": features},
    )
    return replace(
        saved,
        model_rows=mask,
        predictions=predictions,
        report_inputs=inputs,
        manifest={"recipe": recipe},
    )


def test_influence_matches_case_deletion_and_uses_training_only(saved: SavedCandidate) -> None:
    result = review_regression(saved, RegressionOptions())
    frame = saved.report_inputs.prepared_features.set_index(TIME).loc[result.influence[TIME]]
    x = frame[saved.manifest["recipe"]["model_terms"]].to_numpy()
    y = frame["target_energy_mwh"].to_numpy()
    design = np.column_stack([np.ones(len(y)), x])
    pred = design @ np.linalg.lstsq(design, y, rcond=None)[0]
    mse = np.sum((pred - y) ** 2) / (len(y) - design.shape[1])
    for i in (0, 10, result.influence["cook_d"].idxmax()):
        keep = np.arange(len(y)) != i
        deleted = design @ np.linalg.lstsq(design[keep], y[keep], rcond=None)[0]
        expected = np.sum((deleted - pred) ** 2) / (design.shape[1] * mse)
        assert result.influence.at[i, "cook_d"] == pytest.approx(expected, abs=1e-9)
    train = saved.predictions.query("split == 'train'")
    assert list(result.influence[TIME]) == list(train[TIME])
    np.testing.assert_allclose(result.influence["fitted"], train["ols_predicted"])
    assert not set(result.validation[TIME]).intersection(result.influence[TIME])


def test_sensitivity_is_explicit_immutable_and_replayable(saved: SavedCandidate) -> None:
    original = saved.predictions.copy()
    opts = RegressionOptions(omitted_utc=original.at[0, TIME], reason="Inspecter la mesure.")
    result = review_regression(saved, opts)
    exported = json.loads(result.to_json())
    replay = review_regression(saved, RegressionOptions.model_validate(exported["options"]))
    pd.testing.assert_frame_equal(saved.predictions, original)
    pd.testing.assert_frame_equal(replay.stages, result.stages)
    assert result.stages.iloc[-1]["n_train"] + 1 == result.stages.iloc[-2]["n_train"]
    assert result.stages["n_validation"].nunique() == 1
    assert pd.isna(result.stages.iloc[-1]["delta_r2"])
    assert exported["validation_role"] == "development"
    assert exported["options"]["reason"] == opts.reason
    np.testing.assert_allclose(
        result.validation["sensitivity"] - result.validation["reference"],
        result.validation["change"],
    )
    with pytest.raises(ValueError, match="motif"):
        RegressionOptions(omitted_utc=original.at[0, TIME], reason="  ")
    with pytest.raises(ModelingError, match="omise"):
        review_regression(
            saved, RegressionOptions(omitted_utc=original.iloc[-1][TIME], reason="Validation")
        )


def test_common_cases_and_block_order(saved: SavedCandidate) -> None:
    cand = _controlled(
        saved, pd.date_range("2025-01-01", periods=25, freq="D", tz="UTC"), "missing"
    )
    first, second, third = cand.manifest["recipe"]["model_terms"]
    result = review_regression(cand, RegressionOptions(blocks={first: 1, second: 2, third: 2}))
    assert result.stages["n_train"].tolist() == [20, 20]
    assert result.stages["n_validation"].tolist() == [3, 3]
    assert result.metadata["sample"]["complete_case_excluded_from_included_count"] == 2
    train = cand.predictions.query("split=='train'")
    x = np.column_stack([np.ones(len(train)), np.arange(21)[np.arange(21) != 5]])
    expected = np.linalg.lstsq(x, train["actual"], rcond=None)[0]
    np.testing.assert_allclose(result.coefficients["estimate"][:2], expected)
    other = review_regression(cand, RegressionOptions(blocks={first: 3, second: 2, third: 1}))
    np.testing.assert_allclose(other.validation["reference"], result.validation["reference"])
    np.testing.assert_allclose(
        cand.predictions.query("split=='validation'")["ols_predicted"],
        result.validation["reference"],
    )
    with pytest.raises(ModelingError, match="prédicteur"):
        review_regression(cand, RegressionOptions(blocks={first: 1}))


def test_hours_ignore_shutdown_and_do_not_bridge_gap(saved: SavedCandidate) -> None:
    dates = pd.date_range("2025-01-01", periods=20, freq="h", tz="UTC").delete([5, 6, 7])
    result = review_regression(_controlled(saved, dates), RegressionOptions(max_lag=6))
    assert result.segments["n"].tolist() == [5, 8]
    assert result.lags["pairs"].tolist() == [11, 9, 7, 5, 3, 2]
    assert result.errors["se_hac"].isna().all()
    assert result.errors["se_hc3"].notna().all()
    assert pd.isna(result.lags.iloc[-1]["correlation"])


def test_repeated_local_hour_and_newey_west(saved: SavedCandidate) -> None:
    dates = pd.date_range("2026-11-01 03:00", periods=51, freq="h", tz="UTC")
    cand = _controlled(saved, dates)
    result = review_regression(cand, RegressionOptions(max_lag=2))
    repeated = result.influence["local"].iloc[2:4].tolist()
    assert repeated == ["2026-11-01T01:00:00-04:00", "2026-11-01T01:00:00-05:00"]
    assert len(result.segments) == 1
    n = len(result.influence)
    x = cand.report_inputs.prepared_features[cand.manifest["recipe"]["model_terms"]].to_numpy()[:n]
    design = np.column_stack([np.ones(n), x])
    bread = np.linalg.inv(design.T @ design)
    scores = design * result.influence["residual"].to_numpy()[:, None]
    middle = scores.T @ scores
    for k in (1, 2):
        off = scores[k:].T @ scores[:-k]
        middle += (1 - k / 3) * (off + off.T)
    expected = np.sqrt(np.diag(bread @ middle @ bread) * n / (n - design.shape[1]))
    np.testing.assert_allclose(result.errors["se_hac"], expected, rtol=1e-8)


def test_dst_local_day_preserves_continuity_but_disables_hac(saved: SavedCandidate) -> None:
    dates = pd.date_range("2026-03-01", periods=23, freq="D", tz="America/Toronto").tz_convert(
        "UTC"
    )
    result = review_regression(_controlled(saved, dates), RegressionOptions(max_lag=1))
    assert len(result.segments) == 1
    assert result.lags["hours"].tolist() == [23.0, 24.0]
    assert result.lags["pairs"].tolist() == [1, 17]
    assert result.errors["se_hac"].isna().all()


@pytest.mark.parametrize("mode", ["perfect", "unit"])
def test_degenerate_influence_is_unavailable(saved: SavedCandidate, mode: str) -> None:
    cand = _controlled(saved, pd.date_range("2025-01-01", periods=25, freq="D", tz="UTC"), mode)
    result = review_regression(cand, RegressionOptions())
    assert pd.isna(result.influence.at[0, "cook_d"])
    assert pd.isna(result.influence.at[0, "studentized"])
    assert result.errors["se_hc3"].isna().all()
    assert json.loads(result.to_json())["influence"][0]["cook_d"] is None
    if mode == "unit":
        with pytest.raises(ModelingError, match="Rang"):
            review_regression(
                cand,
                RegressionOptions(
                    omitted_utc=cand.predictions.at[0, TIME], reason="Vérifier le rang"
                ),
            )
    else:
        assert result.lags["correlation"].isna().all()


def test_mismatched_candidate_is_refused(saved: SavedCandidate) -> None:
    changed = saved.predictions.copy()
    changed.loc[0, "ols_predicted"] += 1
    with pytest.raises(ModelingError, match="archivées"):
        review_regression(replace(saved, predictions=changed), RegressionOptions())
    shuffled = saved.model_rows.iloc[::-1]
    with pytest.raises(ModelingError, match="masque"):
        review_regression(replace(saved, model_rows=shuffled), RegressionOptions())


def test_review_is_opt_in_and_requires_a_reason_in_results(
    saved: SavedCandidate, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(saved.project_root))
    script = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(script), default_timeout=30).run()
    assert not app.exception
    app.radio(key="energy_step").set_value("Résultats et export").run()
    key = f"regression_review_{saved.candidate_id}"
    assert not app.exception
    assert not app.checkbox(key=key).value
    app.checkbox(key=key).check().run()
    assert not app.exception
    assert any(item.label == "D de Cook" for item in app.metric)
    app.checkbox(key=f"{key}_simulate").check().run()
    assert any("Précisez le motif" in item.value for item in app.info)
    row = app.selectbox(key=f"{key}_point").value
    app.text_input(key=f"{key}_reason_{row}").set_value("Test de durée du jour").run()
    assert not app.exception
    assert any("Écart de prévision" in table.value for table in app.dataframe)
    app.checkbox(key=key).uncheck().run()
    assert not app.exception
    assert not any(item.label == "D de Cook" for item in app.metric)
