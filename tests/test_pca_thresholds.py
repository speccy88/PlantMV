# ruff: noqa: RUF001
"""Thresholds use fixed source rows and distinguish statistical and labelled outcomes."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups
from plant_energy_modeler.pca_library import SavedPCA
from plant_energy_modeler.pca_threshold_validation import (
    event_detection_summary,
    threshold_sensitivity,
)
from plant_energy_modeler.pca_thresholds import (
    REGIONS,
    assessment_protocol,
    indicator_regions,
    indicator_summary,
    percentile_at,
)
from plant_energy_modeler.workbench import (
    observation_source_key,
    save_observation_groups,
    save_source_snapshot,
)


def protocol_for(data, train, cal, val, evaluation):
    return assessment_protocol(
        data,
        pd.Index(train),
        pd.Index(cal),
        pd.Index(val),
        pd.Index(evaluation),
        calibration_scope="C",
        validation_scope="V",
        analysis_scope="E",
    )


def test_region_boundaries_nonconsecutive_ids_and_tied_percentiles():
    readings = pd.DataFrame(
        {"T²": [1.0, 2.0, 0.0, 2.0, np.nan], "SPE": [1.0, 0.0, 2.0, 2.0, 4.0]},
        index=[9, 15, 21, 29, 30],
    )
    limits = pd.Series({"T²": 1.0, "SPE": 1.0})
    regions = indicator_regions(readings, limits)
    assert regions.iloc[:4].tolist() == list(REGIONS)
    assert pd.isna(regions.iloc[-1])
    assert percentile_at(pd.Series([1.0, 1.0, 2.0, np.nan]), 1.0) == pytest.approx(200 / 3)
    summary = indicator_summary(readings, readings.iloc[:2], limits)
    assert summary.loc[0, "Analyse non évaluable"] == 1
    assert summary.loc[0, "Analyse au-dessus (%)"] == 50


def test_thresholds_learn_on_calibration_alone_and_require_disjoint_sets():
    data = pd.DataFrame({"T²": [0.0, 1.0, 2.0, 4.0, 100.0], "SPE": [1.0, 1.0, 2.0, 8.0, 1.0]})
    protocol = protocol_for(data, [0, 1], [2, 3], [4], [3, 4])
    assert protocol.limits.to_numpy() == pytest.approx([3.9, 7.7])
    with pytest.raises(ConfigurationError, match="disjoints"):
        protocol_for(data, [0, 1], [1, 2], [3], [4])
    with pytest.raises(ConfigurationError, match="validation"):
        protocol_for(data, [0], [1, 2], [2], [4])
    with pytest.raises(ConfigurationError, match="deux valeurs"):
        protocol_for(data, [0], [2], [3], [4])


def test_labelled_events_and_quantile_comparisons_respect_missing_boundaries():
    axis = pd.Series(pd.date_range("2025-01-01", periods=12, freq="15min"))
    readings = pd.DataFrame(
        {"T²": [0.1, 0.5, 1.0, 2.0, 0.0, 3.0, 0.0, 2.0, 0.0, 3.0, 3.0, 0.0], "SPE": [0.0] * 12}
    )
    calibration = readings.iloc[2:4]
    validation = readings.iloc[4:].drop(index=8)
    protocol = protocol_for(readings, [0, 1], [2, 3], validation.index, validation.index)
    events = pd.Series([True, True, False, False, True, True, False, False], index=range(4, 12))
    table = threshold_sensitivity(protocol, calibration, validation, axis)
    assert len(table) == 7
    assert table.loc[0, "Épisodes"] == 3
    assert table.loc[0, "Durée cumulée (h)"] == pytest.approx(0.25)
    outcomes = event_detection_summary(validation, events, protocol.limits, axis)
    assert outcomes.loc[0, "Épisodes réels"] == 2
    assert outcomes.loc[0, "Épisodes détectés"] == 2
    assert outcomes.loc[0, "Faux positifs (observations)"] == 2
    assert outcomes.loc[0, "Délai médian (s)"] == 450
    unordered = pd.Series(np.arange(12) + 1)
    no_time = event_detection_summary(validation, events, protocol.limits, unordered)
    assert no_time.loc[0, "Délai médian (observations)"] == 0.5


def test_real_event_durations_and_coverage_survive_missing_indicators():
    axis = pd.Series(pd.date_range("2026", periods=4, freq="min"))
    validation = pd.DataFrame({"T²": [np.nan, 2.0, 0.0, np.nan], "SPE": [np.nan, 0.0, 0.0, np.nan]})
    result = event_detection_summary(
        validation, pd.Series([True, True, False, True]), pd.Series({"T²": 1.0, "SPE": 1.0}), axis
    ).iloc[0]
    assert result["Épisodes réels"] == 2
    assert result["Épisodes sans indicateur évaluable"] == 1
    assert result["Détection des épisodes (%)"] == 50
    assert result["Détection des épisodes évaluables (%)"] == 100
    assert result["Délai médian (s)"] == 60


def test_protocol_app_freezes_groups_calibration_and_manual_zero(tmp_path: Path, monkeypatch):
    x = np.arange(30, dtype=float)
    df = pd.DataFrame({"A": x, "B": np.sin(x), "C": np.cos(x / 3)})
    df.loc[17, "B"] = np.nan
    source = save_source_snapshot(tmp_path, "essai.csv", df.to_csv(index=False).encode())
    key = observation_source_key(source, None, None)
    groups = [
        ObservationGroup(name=role, color="#125483", rows=list(rows))
        for role, rows in [("App", range(10)), ("Cal", range(10, 20)), ("Val", range(20, 25))]
    ]
    save_observation_groups(tmp_path, key, ObservationGroups(groups=groups))
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=40).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    app.radio(key="analysis_kind").set_value("Diagnostics ACP").run()

    def widget(collection, label):
        return next(w for w in collection if w.label == label)

    for label, group in [
        ("Observations d’apprentissage", "App"),
        ("Calibration des seuils", "Cal"),
        ("Validation indépendante", "Val"),
    ]:
        widget(app.selectbox, label).set_value(f"Groupe · {group}")
    widget(app.button, "Ajuster le modèle ACP").click().run()
    assert not app.exception and not app.error
    active = app.session_state[f"diag_protocol_{key}"]
    assert active.validation_rows == list(range(20, 25))
    assert active.calibration_rows == list(range(10, 20))
    app.radio(key=f"diag_page_{key}").set_value("Indicateurs T² et SPE").run()
    app.checkbox(key=f"diag_validate_{key}").check().run()
    assert not app.exception
    app.selectbox(key=f"diag_method_{key}").set_value("Seuil numérique manuel").run()
    app.number_input(key=f"diag_manual_{key}_T²").set_value(0.0)
    app.button(key=f"diag_apply_limits_{key}").click().run()
    app.toggle(key=f"diag_log_{key}").set_value(True).run()
    assert not app.exception
    assert app.toggle(key=f"diag_normalized_{key}").disabled
    assert app.session_state[f"diag_protocol_{key}"].t2_limit == 0.0
    app.selectbox(key=f"diag_region_{key}").set_value(REGIONS[1]).run()
    app.button(key=f"diag_select_region_{key}").click().run()
    rows = app.session_state[f"observation_selection_{key}"]
    assert len(rows) > 0 and 17 not in rows
    app.text_input(key=f"diag_name_{key}").set_value("Essai seuils")
    app.button(key=f"diag_store_{key}").click().run()
    assert not app.exception and not app.error
    [archive] = (tmp_path / "exploration" / "acp").glob("*.json")
    snapshot = SavedPCA.model_validate_json(archive.read_bytes())
    assert snapshot.protocol.t2_limit == 0.0
    assert snapshot.protocol.calibration_rows == list(range(10, 20))
    app.button(key=f"diag_monitor_{key}").click().run()
    app.radio(key="analysis_kind").set_value("Surveillance").run()
    assert not app.exception
    widget(app.text_input, "Nom de la vue de surveillance").set_value("Essai")
    widget(app.button, "Préparer la vue de surveillance").click().run()
    assert not app.exception and not app.error
    draft = app.session_state[f"monitor_{key}_draft"]
    assert {
        limit.signal: limit.upper for limit in draft.limits
    } == snapshot.protocol.limits.to_dict()


def test_period_and_categorical_cohorts_keep_preparation_row_ids(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    app = AppTest.from_string("""
import pandas as pd
import streamlit as st
from pca_threshold_view import extend_sample_origins
times = pd.to_datetime(["2000-01-01 08:00:01", "2000-01-01 08:00:45",
                        "2020-01-01 08:01:20", "2020-01-01 08:01:50"])
frame = pd.DataFrame({"Instant": times, "Lot": ["A", "A", "B", "B"]})
origins = {}
extend_sample_origins(frame, pd.Index([0,2,3]), origins, "test", 0)
st.session_state["cohorts"] = origins
""").run()
    app.checkbox(key="diag_setup_sample_test").check().run()
    assert not app.exception
    app.button(key="diag_add_sample_test").click().run()
    [period] = list(app.session_state["cohorts"].values())
    assert period.tolist() == [0, 2, 3]
    app.radio(key="diag_mode_sample_test").set_value("Catégorie").run()
    app.selectbox(key="diag_sample_category_test").set_value("Lot").run()
    app.multiselect(key="diag_sample_values_test_Lot").set_value(["B"]).run()
    app.button(key="diag_add_sample_test").click().run()
    assert app.session_state["cohorts"]["Lot · B"].tolist() == [2, 3]
    assert not app.exception
