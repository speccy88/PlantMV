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
    second.radio(key=f"exploration_stage_{key}").set_value("Brutes").run()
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


def test_diagnostic_sheets_restore_their_own_axes_and_loading_zoom(
    tmp_path: Path, monkeypatch
) -> None:
    import hashlib

    from plant_energy_modeler.analysis_sheets import create_sheet, open_sheet

    x = np.arange(20.0)
    data = pd.DataFrame({"A": x, "B": np.sin(x), "C": np.cos(x)})
    source = save_source_snapshot(tmp_path, "source.csv", data.to_csv(index=False).encode())
    key = observation_source_key(source, None, None)
    first_sheet = create_sheet(tmp_path, "Premier plan", "diagnostics")
    second_sheet = create_sheet(tmp_path, "Second plan", "diagnostics")
    open_sheet(tmp_path, first_sheet.id)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))

    def launch() -> AppTest:
        app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30).run()
        return app.radio(key="workspace_radio").set_value("Analyse multivariée").run()

    def select(app, label):
        return next(widget for widget in app.selectbox if widget.label == label)

    def loading(app):
        assert not app.exception and not app.error
        return next(
            json.loads(chart.proto.spec)
            for chart in app.get("plotly_chart")
            if "advanced_loadings_" in chart.proto.id
        )

    first = launch()
    select(first, "Composante horizontale").set_value("CP2").run()
    assert select(first, "Composante verticale").value == "CP1"
    layout = loading(first)["layout"]
    _, identity = first.session_state["_plantmv_plot_presentation"]
    host = hashlib.sha256(f"{identity}/advanced_loadings_{key}_CP2_CP1".encode()).hexdigest()
    # Replay the same viewport record created by a native Plotly zoom on this chart.
    path = tmp_path / "exploration" / "zoom" / f"{host}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    title = layout["xaxis"]["title"]["text"]
    signature = json.dumps([None, None, None, title, []], ensure_ascii=False)
    path.write_text(json.dumps({"axes": {"xaxis": {"baseline": signature, "limits": [-0.2, 0.3]}}}))
    second = select(first, "Feuille active").set_value(second_sheet.id).run()
    assert select(second, "Composante horizontale").value == "CP1"
    assert "range" not in loading(second)["layout"]["xaxis"]

    open_sheet(tmp_path, first_sheet.id)
    reopened = launch()
    assert select(reopened, "Composante horizontale").value == "CP2"
    assert select(reopened, "Composante verticale").value == "CP1"
    assert loading(reopened)["layout"]["xaxis"]["range"] == [-0.2, 0.3]
    next(w for w in reopened.number_input if w.label == "Nombre de composantes retenues").set_value(
        3
    )
    next(w for w in reopened.button if w.label == "Ajuster le modèle ACP").click().run()
    select(reopened, "Composante horizontale").set_value("CP3").run()
    # A fresh session starts with a two-component model. Preserve the third-axis
    # preference so it becomes available again when a three-component model is fitted.
    fresh = launch()
    assert select(fresh, "Composante horizontale").value == "CP1"
    next(w for w in fresh.number_input if w.label == "Nombre de composantes retenues").set_value(3)
    next(w for w in fresh.button if w.label == "Ajuster le modèle ACP").click().run()
    assert select(fresh, "Composante horizontale").value == "CP3"
    assert not fresh.error and not fresh.exception
