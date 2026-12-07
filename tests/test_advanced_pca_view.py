"""Regression checks for linked selection and frozen PCA training scope."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.exercise_pca import ExploratoryPCA
from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups
from plant_energy_modeler.pca_library import SavedPCA
from plant_energy_modeler.preprocessing import FixedLimits
from plant_energy_modeler.workbench import (
    observation_source_key,
    save_observation_groups,
    save_source_snapshot,
)


def test_group_training_diagnostics_and_model_transfer(tmp_path: Path, monkeypatch) -> None:
    x = np.arange(20, dtype=float)
    data = pd.DataFrame(
        {
            "Time": pd.date_range("2001", periods=len(x), freq="5min"),
            "Prélèvement": pd.date_range("2002", periods=len(x), freq="min"),
            "A": x,
            "B": np.sin(x),
            "C": np.cos(0.7 * x),
        }
    )
    source = save_source_snapshot(tmp_path, "mesures.csv", data.to_csv(index=False).encode())
    key = observation_source_key(source, None, None)
    group = ObservationGroup(name="Régime A", color="#126548", rows=list(range(10)))
    save_observation_groups(tmp_path, key, ObservationGroups(groups=[group]))
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    app.radio(key="analysis_kind").set_value("Diagnostics ACP").run()
    assert not app.exception
    chart = json.loads(app.get("plotly_chart")[0].proto.spec)
    texts = [point for trace in chart["data"] for point in trace.get("text", [])]
    assert any("Observation 2<br>" in text and "Time 2001-01-01 00:05:00" in text for text in texts)
    app.selectbox(key=f"diag_dates_{key}").set_value("Prélèvement").run()
    chart = json.loads(app.get("plotly_chart")[0].proto.spec)
    texts = [point for trace in chart["data"] for point in trace.get("text", [])]
    assert any("Prélèvement 2002-01-01 00:01:00" in text for text in texts)
    next(w for w in app.selectbox if w.label.startswith("Observations d")).set_value(
        "Groupe · Régime A"
    )
    next(w for w in app.button if w.label == "Ajuster le modèle ACP").click().run()
    assert not app.exception and any("10 observations complètes" in w.value for w in app.caption)
    app.radio(key=f"diag_page_{key}").set_value("Indicateurs T² et SPE").run()
    chart = json.loads(app.get("plotly_chart")[-1].proto.spec)
    texts = [point for trace in chart["data"] for point in trace.get("text", [])]
    assert any(
        "Observation 2<br>" in text and "Prélèvement 2002-01-01 00:01:00" in text for text in texts
    )
    app.button(key=f"max_{key}_SPE").click().run()
    assert not app.exception
    assert len(app.session_state[f"observation_selection_{key}"]) == 1
    app.radio(key=f"diag_page_{key}").set_value("Contributions et mesures").run()
    assert not app.exception
    assert app.selectbox(key=f"diag_target_{key}").value == "Sélection active"
    assert any("Horodatages" in e.label for e in app.expander)
    app.selectbox(key=f"diag_contrib_{key}").set_value("T² signé").run()
    app.selectbox(key=f"diag_measure_{key}").set_value("B").run()
    app.button(key=f"diag_monitor_{key}").click().run()
    assert not app.exception
    model = ExploratoryPCA.model_validate_json(app.session_state["monitor_pending_pca"])
    assert model.training_rows == 10
    assert model.variables == ["A", "B", "C"]


def test_reopen_saved_analysis_with_frozen_reference_in_fresh_session(
    tmp_path: Path, monkeypatch
) -> None:
    data = pd.DataFrame(
        {
            "Time": pd.date_range("2001", periods=16, freq="h"),
            "A": np.arange(16.0),
            "B": np.sin(np.arange(16.0)),
            "C": np.cos(np.arange(16.0)),
        }
    )
    source = save_source_snapshot(tmp_path, "historique.csv", data.to_csv(index=False).encode())
    key = observation_source_key(source, None, None)
    group = ObservationGroup(name="Référence", color="#221100", rows=list(range(2, 12)))
    step = FixedLimits(variable="A", lower=1, reason="Première ligne exclue")
    save_observation_groups(tmp_path, key, ObservationGroups(groups=[group], steps=[step]))
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))

    def launch() -> AppTest:
        app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30).run()
        app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
        return app.radio(key="analysis_kind").set_value("Diagnostics ACP").run()

    first = launch()
    first.radio(key=f"exploration_stage_{key}").set_value("Préparées").run()
    next(w for w in first.selectbox if w.label.startswith("Observations d")).set_value(
        "Groupe · Référence"
    )
    next(w for w in first.button if w.label == "Ajuster le modèle ACP").click().run()
    first.selectbox(key=f"diag_axis1_{key}").set_value("CP2").run()
    first.text_input(key=f"diag_name_{key}").set_value("Contrôle du procédé")
    first.button(key=f"diag_store_{key}").click().run()
    assert not first.exception and any("enregistrée" in s.value for s in first.success)
    [file] = (tmp_path / "exploration" / "acp").glob("*.json")
    record = SavedPCA.model_validate_json(file.read_bytes())
    assert record.reference_rows == list(range(2, 12))
    assert record.display.x_component == "CP2"
    with pytest.raises(ConfigurationError, match="source"):
        record.restore(("0" * 64, record.preparation_steps), data)
    assert len(record.validation_r2) == len(record.validation_q2) == 2
    # A later change to a group cannot change the training observations already saved.
    group = group.model_copy(update={"rows": [2, 3, 4]})
    save_observation_groups(tmp_path, key, ObservationGroups(groups=[group], steps=[step]))
    second = launch()
    second.button(key=f"diag_restore_{key}").click().run()
    assert not second.exception and any("préparation" in w.value for w in second.error)
    second.radio(key=f"exploration_stage_{key}").set_value("Préparées").run()
    # Reopening must project with saved coefficients even if fitting is unavailable.
    import advanced_pca_view

    def reject_refit(*args, **kwargs):
        raise AssertionError("Reopening must not refit the PCA")

    monkeypatch.setattr(advanced_pca_view, "fit_exercise_pca", reject_refit)
    second.button(key=f"diag_restore_{key}").click().run()
    assert not second.exception and not second.error
    assert any("rouverte" in w.value for w in second.success)
    assert any("10 observations complètes" in w.value for w in second.caption)
    _, model, _, validation, reference, _ = second.session_state[f"advanced_model_{key}"]
    assert model == record.model
    assert reference.tolist() == record.reference_rows
    assert validation["Q²"].tolist() == record.validation_q2
    assert second.selectbox(key=f"diag_axis1_{key}").value == "CP2"
