from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from worksheet_navigation import open_view

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.exercise_monitoring import (
    ControlLimit,
    MonitoringView,
    alarm_episodes,
    calibrated_limit,
    evaluate_monitoring,
    measured_signal,
    predicted_signal,
    save_monitoring,
    saved_monitoring,
)
from plant_energy_modeler.exercise_pca import fit_exercise_pca
from plant_energy_modeler.exercise_predictive import PredictiveArtifact


def samples() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Time": pd.date_range("2020-07-02", periods=9, freq="min"),
            "Temp": [3, 2, 4, 5, 7, 10, 9, np.nan, 11],
            "Flow": [6, 3, 6, 10, 15, 8, 8, 7, 3],
            "Actual": [10, 10, 10, 10, 12, 14, 13, np.nan, 15],
        }
    )


def view() -> MonitoringView:
    data = samples()
    pca = fit_exercise_pca(data.iloc[:5], ["Temp", "Flow"], 1)
    model = PredictiveArtifact(
        kind="pls",
        target="Actual",
        predictors=["Temp"],
        x_center=[2],
        x_scale=[2],
        y_center=1,
        y_scale=1,
        coefficients=[2],
        intercept=3,
    )
    return MonitoringView(
        name="Vue de test",
        clock="Time",
        pca=pca,
        measurements=["Actual"],
        predictions=[model],
        reference_rows=5,
        reference_range="Cinq premières observations",
        reference_source="essai",
    )


def test_saved_model_is_frozen_across_future_observations(tmp_path: Path) -> None:
    monitor = view()
    ref = evaluate_monitoring(monitor, samples().iloc[:5])
    rule = calibrated_limit("SPE", ref.values["SPE"], "quantile", 0.95)
    monitor = monitor.model_copy(update={"limits": [rule], "panels": monitor.channels()})
    save_monitoring(tmp_path, monitor)
    loaded = saved_monitoring(tmp_path)
    assert loaded == [monitor]
    scored = evaluate_monitoring(loaded[0], samples().iloc[5:])
    assert scored.values.index.tolist() == [5, 6, 7, 8]
    assert np.isnan(scored.values.at[7, "T²"])
    assert scored.values.at[5, predicted_signal(monitor.predictions[0])] == pytest.approx(23)
    assert scored.pca is not None
    np.testing.assert_allclose(
        scored.pca.spe_contributions.sum(axis=1), scored.values["SPE"].dropna()
    )
    np.testing.assert_allclose(
        scored.pca.t2_contributions.sum(axis=1), scored.values["T²"].dropna()
    )
    assert rule.upper == pytest.approx(ref.values["SPE"].quantile(0.95))


def test_alarm_rollup_keeps_each_direction_and_missing_gap() -> None:
    m = view()
    data = samples()
    data["Actual"] = [1, 1, 2, 8, 10, 10, 9, np.nan, 10]
    readings = evaluate_monitoring(m, data)
    rule = ControlLimit(name="Pression", signal=measured_signal("Actual"), lower=2, upper=8)
    episodes = alarm_episodes(readings, [rule])
    assert episodes["Points"].tolist() == [2, 3, 1]
    assert episodes["Sens"].tolist() == ["Basse", "Haute", "Haute"]
    assert episodes["Ligne"].tolist() == [0, 4, 8]
    assert episodes["Extrême"].tolist() == [1, 10, 10]


def test_reference_limits_and_missing_target() -> None:
    m = view().model_copy(update={"measurements": []})
    data = samples().drop(columns="Actual")
    data["Time"] = data["Time"].sample(frac=1, random_state=12).to_numpy()
    data.loc[3, "Time"] = None
    data.loc[4, "Time"] = data.at[5, "Time"]
    values = evaluate_monitoring(m, data)
    assert values.invalid_times == 1
    assert values.order.is_monotonic_increasing
    assert values.order.duplicated().sum() == 1
    assert values.values[measured_signal("Actual")].isna().all()
    assert values.values[predicted_signal(m.predictions[0])].notna().sum() == 7
    sigma = calibrated_limit("test", pd.Series([1, 2, 3]), "sigma", 2, sides="both")
    assert (sigma.lower, sigma.upper) == (0, 4)
    with pytest.raises(ConfigurationError):
        calibrated_limit("test", pd.Series([1]), "quantile", 0.95)
    with pytest.raises(ValidationError):
        ControlLimit(name="x", signal="SPE", lower=2, upper=1)


def test_neural_predictions_without_clock_and_invalid_channels() -> None:
    m = view()
    neural = PredictiveArtifact(
        kind="mlp",
        target="Y8",
        predictors=["Flow"],
        x_center=[4],
        x_scale=[2],
        y_center=2,
        y_scale=3,
        hidden_weights=[[0.5]],
        hidden_bias=[0.1],
        output_weights=[2],
        output_bias=1,
    )
    monitor = MonitoringView.model_validate(
        {**m.model_dump(), "clock": None, "predictions": [*m.predictions, neural]}
    )
    frame = samples().iloc[2:5]
    results = evaluate_monitoring(monitor, frame)
    assert results.order.tolist() == [3, 4, 5]
    assert results.values[predicted_signal(neural)].notna().all()
    assert results.values.at[2, predicted_signal(neural)] == pytest.approx(
        2 + 3 * (2 * np.tanh(0.6) + 1)
    )
    with pytest.raises(ValidationError, match="absent"):
        MonitoringView.model_validate({**monitor.model_dump(), "panels": ["unknown"]})


def test_monitoring_app_saves_view_and_opens_episode(tmp_path: Path, monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    from plant_energy_modeler.workbench import save_source_snapshot

    records = samples()
    records["Time"] = pd.date_range("2020-07-02 00:00:03", periods=len(records), freq="min")
    save_source_snapshot(tmp_path, "input.parquet", records.to_parquet(index=False))
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    transfer = view()
    assert transfer.pca is not None
    app.session_state["monitor_pending_pca"] = transfer.pca.model_dump_json()
    app.session_state["monitor_pending_prediction"] = transfer.predictions[0].model_dump_json()
    open_view(app, "Surveillance")
    next(w for w in app.text_input if w.label == "Nom de la vue de surveillance").set_value(
        "Atelier"
    )
    next(w for w in app.button if w.label == "Préparer la vue de surveillance").click().run()
    next(w for w in app.button if w.label == "Enregistrer la vue").click().run()
    assert saved_monitoring(tmp_path)[0].name == "Atelier"

    next(w for w in app.radio if w.label == "Espace de surveillance").set_value(
        "Démarrer une vue"
    ).run()
    next(w for w in app.toggle if w.label == "Démarrer la surveillance").set_value(True).run()
    assert not app.exception and not app.error
    assert any("8 prévisions" in w.value for w in app.caption)
    event = next(w for w in app.selectbox if w.label == "Examiner une alarme")
    event.set_value(0).run()
    assert any("Observation extrême" in w.value for w in app.caption)
    next(w for w in app.checkbox if w.label.startswith("Tracer uniquement")).set_value(True).run()
    assert any("Observation extrême" in w.value for w in app.caption)
    assert not app.exception and not app.error

    next(w for w in app.radio if w.label == "Mode de lecture").set_value(
        "Simulation historique"
    ).run()
    cursor = next(w for w in app.slider if w.label == "Dernière observation simulée")
    cursor.set_value(3).run()
    assert any("à 3 sur 9" in w.value for w in app.caption)
    assert not app.exception and not app.error
