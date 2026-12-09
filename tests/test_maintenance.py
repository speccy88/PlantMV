# ruff: noqa: RUF001
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from worksheet_navigation import open_view

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.maintenance import MaintenanceSettings, evaluate_maintenance


def measured():
    rng = np.random.default_rng(85)
    x = rng.normal(80, 12, 180)
    vibration = 0.3 * x + rng.normal(size=len(x))
    vibration[120:] += 30
    return pd.DataFrame(
        {
            "Quand": pd.date_range("2025-08-01", periods=len(x), freq="5min", tz="America/Toronto"),
            "Machine": "Pompe A",
            "Marche ID": "Campagne 1",
            "Période": ["A"] * 60 + ["C"] * 60 + ["T"] * 60,
            "Revu sain": ["oui"] * 120 + ["inconnu"] * 60,
            "Qualité": "bonne",
            "État": "en marche",
            "Charge": x,
            "Vibration": vibration,
            "Échauffement": 0.66 * x + rng.normal(size=len(x)),
        },
        index=np.arange(400, 580),
    )


def config(**updates):
    return MaintenanceSettings(
        **{
            "time_column": "Quand",
            "targets": ["Vibration", "Échauffement"],
            "predictors": ["Charge"],
            "phase_column": "Période",
            "train_value": "A",
            "calibration_value": "C",
            "test_value": "T",
            "healthy_column": "Revu sain",
            "healthy_value": "oui",
            "quality_column": "Qualité",
            "quality_value": "bonne",
            "steady_column": "État",
            "steady_value": "en marche",
            "asset_column": "Machine",
            "asset_value": "Pompe A",
            "run_column": "Marche ID",
            **updates,
        }
    )


def test_reference_matches_independent_fit_and_separate_healthy_calibration():
    base = measured()
    other = measured().assign(Machine="Pompe B", Charge=30000)
    df = pd.concat([base, other], ignore_index=True).sample(frac=1, random_state=9)
    first = evaluate_maintenance(df, config())
    x = base[["Charge"]].to_numpy()
    y = base[["Vibration", "Échauffement"]].to_numpy()
    xs = StandardScaler().fit(x[:60])
    ridge = Ridge(alpha=10).fit(xs.transform(x[:60]), y[:60])
    errors = y - ridge.predict(xs.transform(x))
    center = np.median(errors[60:120], axis=0)
    dispersion = 1.4826 * np.median(abs(errors[60:120] - center), axis=0)
    z = (errors - center) / dispersion
    score = np.maximum(z, 0).max(axis=1)
    assert first.training_count == 60 and first.reference.calibration_count == 60
    assert first.reference.threshold == pytest.approx(np.quantile(score[60:120], 0.995))
    obs = first.reference.readings
    np.testing.assert_allclose(obs.Score, score[120:])
    np.testing.assert_allclose(obs["Résidu · Échauffement"], errors[120:, 1])
    np.testing.assert_allclose(obs["Écart standardisé signé · Vibration"], z[120:, 0])
    np.testing.assert_allclose(obs["Mesure · Vibration"], df.iloc[obs.index].Vibration)
    assert obs["À examiner"].astype(bool).tolist() == [False, False] + [True] * 58
    future = df["Période"].eq("T")
    changed = df.copy()
    changed.loc[future, ["Vibration", "Charge"]] += 200
    changed.loc[future, "Revu sain"] = "oui"
    second = evaluate_maintenance(changed, config())
    pd.testing.assert_frame_equal(second.coefficients, first.coefficients)
    pd.testing.assert_frame_equal(second.reference.calibration, first.reference.calibration)
    assert second.innovation.threshold == first.innovation.threshold
    assert second.reference.readings["Hors plage d’apprentissage"].all()


def test_fixed_lead_and_persistence_reset_across_cuts_and_never_use_test_health():
    frame = measured().reset_index(drop=True)
    frame.loc[130, "Qualité"] = "absente"
    frame.loc[140, "État"] = "arrêt"
    frame.loc[150:, "Marche ID"] = "Campagne 2"
    frame.loc[160:, "Quand"] += pd.Timedelta(5, unit="min")
    frame.loc[170, "Charge"] = np.nan
    keep = frame.index.drop(135)
    result = evaluate_maintenance(frame, config(innovation_steps=2), source_rows=keep)
    ref, innov = result.reference.readings, result.innovation.readings
    assert 135 not in ref.index
    assert result.innovation.calibration_count == 58
    assert (
        innov.loc[
            [120, 121, 130, 131, 132, 136, 137, 140, 141, 142, 150, 151, 160, 161, 170, 171, 172],
            "Score",
        ]
        .isna()
        .all()
    )
    assert ref.loc[[130, 140, 170], "À examiner"].isna().all()
    for origin in [120, 131, 136, 141, 150, 160, 171]:
        assert ref.loc[origin : origin + 2, "Dépassements consécutifs"].tolist() == [1, 2, 3]
    assert innov.loc[133, "Émission UTC"] == frame.loc[131, "Quand"]
    assert innov.loc[133, "Résidu · Vibration"] == pytest.approx(
        frame.loc[133, "Vibration"] - frame.loc[131, "Vibration"]
    )
    assert ref.loc[133, "Émission UTC"] == frame.loc[133, "Quand"]
    new = evaluate_maintenance(
        frame.assign(**{"Revu sain": "oui"}), config(innovation_steps=2), source_rows=keep
    )
    pd.testing.assert_frame_equal(new.reference.readings, ref)
    pd.testing.assert_frame_equal(new.innovation.readings, innov)


def test_minimum_healthy_residuals_degenerate_spread_and_out_of_order_phases():
    base = measured().reset_index(drop=True)
    with pytest.raises(ConfigurationError, match="30 résidus"):
        evaluate_maintenance(base.drop(index=range(60, 95)), config())
    with pytest.raises(ConfigurationError, match="Dispersion"):
        evaluate_maintenance(base.assign(Vibration=42), config())
    with pytest.raises(ConfigurationError, match="succéder"):
        evaluate_maintenance(
            base.assign(Période=base.Période.mask(base.index == 145, "A")), config()
        )
    short = base.drop(index=range(60, 89))
    actual = evaluate_maintenance(short, config())
    assert actual.reference.calibration_count == 31
    assert actual.innovation is None and "30 résidus" in actual.innovation_issue


def test_mapped_single_asset_campaign_explicit_timezone_and_lower_direction():
    source = measured().reset_index(drop=True)
    source.Quand = source.Quand.dt.tz_localize(None)
    source.loc[120:, "Vibration"] -= 60
    s = config(
        targets=["Vibration"],
        asset_column=None,
        asset_value=None,
        run_column=None,
        direction="lower",
        threshold=4,
        consecutive=2,
    )
    with pytest.raises(ConfigurationError, match="fuseau"):
        evaluate_maintenance(source, s)
    actual = evaluate_maintenance(
        source, s.model_copy(update={"naive_timezone": "America/Toronto"})
    )
    assert actual.reference.threshold == 4
    assert actual.reference.readings["À examiner"].iloc[1:].all()
    assert actual.reference.readings["Écart standardisé signé · Vibration"].lt(0).all()
    assert (
        len(actual.coefficients) == 1
        and actual.reference.readings.Marche.eq("Campagne unique").all()
    )
    source.loc[0, "Quand"] = pd.Timestamp("2025-11-02 01:20")
    with pytest.raises(ConfigurationError, match="heures ambiguës"):
        evaluate_maintenance(source, s.model_copy(update={"naive_timezone": "America/Toronto"}))


def test_streamlit_condition_screen_computes_both_methods_and_exports(tmp_path: Path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from plant_energy_modeler.workbench import save_source_snapshot

    frame = (
        measured()
        .rename(
            columns={
                "Quand": "timestamp",
                "Machine": "asset_id",
                "Marche ID": "run_id",
                "Période": "split",
                "Revu sain": "healthy",
                "Qualité": "quality_good",
                "État": "steady_running",
                "Charge": "motor_power_kw",
                "Vibration": "vibration_rms_mm_s",
            }
        )
        .replace(
            {
                "split": {"A": "train", "C": "calibration", "T": "test"},
                "healthy": {"oui": "1", "inconnu": "0"},
                "quality_good": {"bonne": "1"},
                "steady_running": {"en marche": "1"},
            }
        )
    )
    save_source_snapshot(tmp_path, "observations.parquet", frame.to_parquet(index=False))
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(str(root / "app.py"), default_timeout=30).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    open_view(app, "Surveillance")
    next(w for w in app.radio if w.label == "Espace de surveillance").set_value(
        "Référence de fonctionnement sain"
    ).run()
    assert not app.exception and not app.error
    next(w for w in app.button if w.label == "Calculer les scores de surveillance").click().run()
    assert not app.exception and not app.error
    assert next(w for w in app.metric if w.label == "Scores de test").value == "60"
    assert any(
        w.label == "Télécharger les observations et scores (CSV)"
        for w in app.get("download_button")
    )
    assert len(app.get("plotly_chart")) >= 1
    next(w for w in app.radio if w.label == "Méthode de surveillance").set_value(
        "Innovation de persistance"
    ).run()
    assert not app.exception and not app.error
    assert next(w for w in app.metric if w.label == "Scores de test").value == "54"
