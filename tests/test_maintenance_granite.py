# ruff: noqa: RUF001
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from plant_energy_modeler import maintenance_granite as granite
from plant_energy_modeler.maintenance import (
    GraniteInnovationSettings,
    MaintenanceSettings,
    evaluate_maintenance,
)


def data():
    n = 620
    rng = np.random.default_rng(2027)
    t = np.arange(3 * n)
    frame = pd.DataFrame(
        {
            "clock": pd.date_range("2023-01-01", periods=3 * n, freq="min", tz="UTC"),
            "load": t,
            "signal": 0.03 * t + rng.normal(size=len(t)),
            "heat": 6 + rng.normal(size=len(t)),
            "run": "A",
            "phase": np.repeat(["train", "calibration", "test"], n),
            "reviewed": np.r_[np.ones(2 * n), np.zeros(n)].astype(int),
            "quality": 1,
            "steady": 1,
        }
    )
    frame.loc[85, "reviewed"] = 0
    frame.loc[n + 20, "steady"] = 0
    frame.loc[2 * n : 2 * n + 5, "quality"] = 0
    frame.loc[2 * n + 570 :, "run"] = "B"
    return frame


def setup():
    return MaintenanceSettings(
        time_column="clock",
        targets=["signal", "heat"],
        predictors=["load"],
        healthy_column="reviewed",
        phase_column="phase",
        quality_column="quality",
        steady_column="steady",
        run_column="run",
        cadence_minutes=1,
        innovation_steps=3,
        granite=GraniteInnovationSettings(
            method="both", horizon=3, epochs=1, max_windows=5, seed=13
        ),
    )


def test_granite_freezes_one_fit_and_compares_exact_lead_on_identical_eligible_instants(
    monkeypatch,
):
    frame, s = data(), setup()
    full = frame[["signal", "heat", "load"]].to_numpy()
    healthy = frame.phase.eq("train") & frame.reviewed.eq(1)
    scale = StandardScaler().fit(full[healthy])
    calls = []
    training = []

    def predictor(x, h):
        assert x.shape[1:] == (512, 3) and h == 3
        orig = np.rint(x[:, -1, -1] * scale.scale_[-1] + scale.mean_[-1]).astype(int)
        for k, i in enumerate(orig):
            np.testing.assert_allclose(x[k], scale.transform(full[i - 511 : i + 1]), atol=1e-10)
        calls.extend(orig)
        return np.repeat(x[:, -1:, :2], h, axis=1)

    def load(**kwargs):
        assert (
            kwargs["offline"] is True
            and kwargs["num_channels"] == 3
            and kwargs["target_indices"] == (0, 1)
        )
        return predictor

    def fit(x, y, **kwargs):
        assert (
            kwargs["seed"] == 13 and kwargs["epochs"] == 1 and len(x) == 5 and y.shape == (5, 3, 2)
        )
        origin = np.rint(x[:, -1, -1] * scale.scale_[-1] + scale.mean_[-1]).astype(int)
        for i, z in enumerate(origin):
            assert (z - 511) > 85 and z + 3 < 620
            np.testing.assert_allclose(y[i], scale.transform(full[z + 1 : z + 4])[:, :2])
        training.append(origin.copy())
        return predictor

    monkeypatch.setattr(granite, "load_granite_channels", load)
    monkeypatch.setattr(granite, "tune_granite_channels", fit)
    r = evaluate_maintenance(frame, s)
    assert not r.granite_issues and r.granite_training_windows == 5 and len(training) == 1
    # Each origin falls on one side of its phase boundary and follows all state interruptions.
    cal = list(range(620 + 21 + 511, 1240 - 3))
    test = list(range(1240 + 6 + 511, 1240 + 570 - 3))
    assert calls == [*(cal + test), *(cal + test)]
    persisted = r.granite_scores[granite.PERSISTENCE]
    for name in (granite.ORIGINAL, granite.TUNED):
        a = r.granite_scores[name]
        assert a.calibration_count == len(cal)
        assert a.readings.Score.notna().sum() == len(test)
        assert a.threshold == pytest.approx(persisted.threshold)
        assert a.readings.Score.dropna().index.tolist() == [i + 3 for i in test]
        np.testing.assert_allclose(
            a.readings.Score, persisted.readings.Score, equal_nan=True, atol=1e-12
        )
        assert a.readings.loc[test[0] + 3, "Émission UTC"] == frame.clock.iloc[test[0]]
    comparison = granite.compare_condition_errors(
        {"Ridge": r.reference, **r.granite_scores}, s.targets
    )
    assert len(comparison) == 8 and comparison["Observations communes"].eq(len(test)).all()
    expected = np.mean(abs(full[np.array(test) + 3, 0] - full[test, 0]))
    assert comparison.query("Méthode == @granite.ORIGINAL and Indicateur == 'signal'").MAE.iloc[
        0
    ] == pytest.approx(expected)


def test_short_or_unavailable_model_keeps_reference_and_persistence(monkeypatch):
    frame, s = data(), setup()

    def unavailable(**kwargs):
        raise RuntimeError("Poids locaux absents")

    monkeypatch.setattr(granite, "load_granite_channels", unavailable)
    monkeypatch.setattr(granite, "tune_granite_channels", lambda *a, **kw: unavailable())
    r = evaluate_maintenance(frame, s)
    assert set(r.granite_issues) == {granite.ORIGINAL, granite.TUNED}
    assert granite.PERSISTENCE in r.granite_scores and r.innovation is not None
    chopped = frame.loc[~((frame.phase == "calibration") & (frame.index % 201 == 0))]
    r = evaluate_maintenance(chopped, s)
    assert not r.granite_scores and "minimum 30" in r.granite_issues[granite.TUNED]
    assert r.reference.calibration_count > 30


def test_custom_column_choices_survive_reruns_and_show_granite_comparison(tmp_path, monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    frame = data().rename(
        columns={
            "clock": "Heure",
            "phase": "Période",
            "run": "Campagne",
            "reviewed": "Sain",
            "quality": "Validité",
            "steady": "Régime",
            "load": "Charge",
            "signal": "Vibration",
            "heat": "Chaleur",
        }
    )
    frame.Heure = frame.Heure.dt.tz_localize(None)
    frame.Période = frame.Période.map({"train": "A", "calibration": "B", "test": "C"})
    path = tmp_path / "mesures.parquet"
    frame.to_parquet(path)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))

    def predictor(x, h):
        return np.repeat(x[:, -1:, :2], h, axis=1)

    monkeypatch.setattr(granite, "load_granite_channels", lambda **kw: predictor)
    monkeypatch.setattr(granite, "tune_granite_channels", lambda *a, **kw: predictor)
    app = AppTest.from_string(
        f"""
import pandas as pd
from maintenance_view import render_maintenance
frame=pd.read_parquet({str(path)!r})
render_maintenance(frame,pd.RangeIndex(len(frame)),key="manuel")
""",
        default_timeout=30,
    ).run()
    prefix = "maintenance_manuel_"
    values = {
        "timezone": "UTC",
        "run": "Campagne",
        "phase": "Période",
        "train_Période": "A",
        "cal_Période": "B",
        "test_Période": "C",
        "healthy": "Sain",
        "quality": "Validité",
        "steady": "Régime",
    }
    for control, option in values.items():
        app.selectbox(key=prefix + control).set_value(option).run()
    for control, option in values.items():
        assert app.selectbox(key=prefix + control).value == option
    app.checkbox(key=prefix + "single_True_False").check()
    app.multiselect(key=prefix + "targets").set_value(["Vibration", "Chaleur"]).run()
    app.multiselect(key=prefix + "predictors").set_value(["Charge"]).run()
    app.number_input(key=prefix + "cadence").set_value(1.0)
    app.selectbox(key=prefix + "granite").set_value("Comparer les deux modèles Granite").run()
    app.button(key=prefix + "fit").click().run()
    assert not app.exception and not app.error
    modes = app.radio(key=prefix + "method")
    assert granite.ORIGINAL in modes.options and granite.TUNED in modes.options
    modes.set_value(granite.TUNED).run()
    assert not app.exception and not app.error
    assert any(w.label == "Fenêtres saines d’ajustement" for w in app.metric)
    assert any(
        w.label == "Télécharger la comparaison des erreurs (CSV)"
        for w in app.get("download_button")
    )
