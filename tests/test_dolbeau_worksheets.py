# ruff: noqa: RUF001
"""Exercise outage and multichannel paths from an actual project worksheet."""

from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.analysis_catalog import create_analysis
from plant_energy_modeler.analysis_sheets import create_sheet
from plant_energy_modeler.workbench import save_source_snapshot


def field(elements, name):
    return next(item for item in elements if item.label == name)


def test_outage_and_multichannel_worksheet_navigation(tmp_path, monkeypatch):
    t = np.arange(720)
    frame = pd.DataFrame(
        {
            "Date": pd.date_range("2025-01-01", periods=len(t), freq="h", tz="UTC"),
            "Débit": np.sin(t / 8),
            "Température": 28 + 4 * np.sin(t / 8) + np.sin(t / 6),
            "Pression": 23 + np.cos(t / 20),
        }
    )
    source = save_source_snapshot(tmp_path, "capteurs.parquet", frame.to_parquet(index=False))
    analysis = create_analysis(tmp_path, "Prédictif", source=source)
    create_sheet(analysis.workspace_root(tmp_path), "Essais", "predictive")
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=45).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    field(app.radio, "Objectif").set_value("Simuler une panne de capteur").run()
    field(app.selectbox, "Capteur en panne").set_value("Température").run()
    field(app.multiselect, "Capteurs disponibles pendant la panne").set_value(
        ["Débit", "Pression"]
    ).run()
    field(app.button, "Évaluer la reconstitution").click().run()
    assert not app.exception and not app.error
    table = next(t.value for t in app.dataframe if "Coupures simulées" in t.value)
    assert table["Coupures simulées"].min() >= 1
    field(app.selectbox, "Durée de panne à examiner (pas)").set_value(1).run()
    assert not app.exception and not app.error
    field(app.radio, "Informations utilisées").set_value(
        "Historiques multicanaux avec Granite TTM"
    ).run()
    field(app.multiselect, "Cibles multicanales à prévoir").set_value(["Température"]).run()
    field(app.multiselect, "Autres capteurs disponibles à l’origine").set_value(
        ["Débit", "Pression"]
    ).run()
    field(app.button, "Évaluer sur les observations de test").click().run()
    assert not app.exception and not app.error
    metrics = next(
        t.value for t in app.dataframe if {"Cible", "Horizon", "Méthode", "MAE"} <= set(t.value)
    )
    assert metrics["Horizon"].tolist() == [1, 6, 24]
    field(app.button, "Prévoir les prochaines observations").click().run()
    assert not app.exception and not app.error
    future = next(
        t.value for t in app.dataframe if {"Cible", "Date cible", "Prévision"} <= set(t.value)
    )
    assert future["Date cible"].min() > frame["Date"].max()
    field(app.text_input, "Horizons multicanaux (pas)").set_value("1, 6").run()
    assert not any("Date cible" in t.value for t in app.dataframe)


def test_outage_uses_original_measurements_and_excludes_prepared_copies(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    app = AppTest.from_string("""
import numpy as np
import pandas as pd
from plant_energy_modeler.exploration_transforms import TimeShift
from sensor_outage_view import render_sensor_outages
i = np.arange(240)
raw = pd.DataFrame({"Horloge":pd.date_range("2025-01-01", periods=240, freq="h"),
                    "Capteur":np.sin(i/7), "Charge":np.sin(i/13)})
raw.index=np.arange(1000,1240)
prepared=raw.reset_index(drop=True)
prepared["Capteur"]+=100
prepared["Retard du capteur"]=prepared["Capteur"].shift(1)
steps=[TimeShift(variable="Capteur",time_column="Horloge",name="Retard du capteur",minutes=60)]
render_sensor_outages(prepared, prepared.index, ["Horloge"], "dataset", "test", raw, steps)
""").run()
    assert field(app.selectbox, "Capteur en panne").options == ["Capteur", "Charge"]
    assert field(app.multiselect, "Capteurs disponibles pendant la panne").options == ["Charge"]
    field(app.multiselect, "Capteurs disponibles pendant la panne").set_value(["Charge"]).run()
    field(app.button, "Évaluer la reconstitution").click().run()
    assert not app.exception and not app.error
    results = app.session_state["outage_result_test"][1]
    assert results.observations["Mesure"].abs().max() <= 1
