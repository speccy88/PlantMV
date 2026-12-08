# ruff: noqa: RUF001
"""Compare the smoothing preview, saved worksheet, and reopened source rows."""

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.analysis_catalog import analysis_observation_key, create_analysis
from plant_energy_modeler.analysis_sheets import create_sheet
from plant_energy_modeler.exploration import ObservationGroups
from plant_energy_modeler.preprocessing import SelectionTrim
from plant_energy_modeler.workbench import (
    load_observation_groups,
    observation_source_key,
    save_observation_groups,
    save_source_snapshot,
)

_ROOT = Path(__file__).parents[1]


def _widget(widgets, label):
    return next(w for w in widgets if w.label == label)


def _set(widgets, label, value):
    return _widget(widgets, label).set_value(value).run()


def _launch():
    app = AppTest.from_file(str(_ROOT / "app.py"), default_timeout=40).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    assert not app.exception and not app.error
    return app


def _decode(data):
    if not isinstance(data, dict):
        return np.asarray(data)
    values = np.frombuffer(base64.b64decode(data["bdata"]), dtype=data["dtype"])
    return values.reshape(tuple(map(int, data["shape"].split(",")))) if "shape" in data else values


def _preview(app):
    assert not app.exception and not app.error
    for chart in app.get("plotly_chart"):
        traces = {t.get("name"): t for t in json.loads(chart.proto.spec)["data"]}
        if {"Entrée", "Après lissage"} <= set(traces):
            series = {}
            for name in ("Entrée", "Après lissage"):
                trace = traces[name]
                ids = _decode(trace["customdata"]).reshape(len(_decode(trace["y"])), -1)[:, 0]
                series[name] = dict(zip(ids.astype(int), _decode(trace["y"]), strict=True))
            return series
    raise AssertionError("Aperçu du lissage absent")


def _cursor_time(app):
    plot = json.loads(app.get("plotly_chart")[0].proto.spec)
    line = next(shape for shape in plot["layout"]["shapes"] if shape["type"] == "line")
    return pd.Timestamp(line["x0"])


def test_sliders_update_preview_and_the_saved_sheet_uses_the_same_observations(
    tmp_path, monkeypatch
):
    order = np.array([2, 1, 4, 5, 0, 6, 3])
    frame = pd.DataFrame(
        {
            "Lot": [f"L{i}" for i in range(len(order))],
            "Time": pd.Timestamp("2025-03-01") + pd.to_timedelta(order, unit="h"),
            "Air": [6, 8, 12, 16, 4, 24, 20],
            "Vapeur": [40, 52, 31, 46, 51, 43, 48],
        }
    )
    source = save_source_snapshot(tmp_path, "Four.parquet", frame.to_parquet(index=False))
    source_bytes = source.read_bytes()
    create_analysis(tmp_path, "Témoin", source=source)
    study = create_analysis(tmp_path, "Lissage", source=source)
    root = study.workspace_root(tmp_path)
    identity = analysis_observation_key(study, observation_source_key(source, None, None))
    trim = SelectionTrim(rows=[3], reason="Maintenance")
    save_observation_groups(root, identity, ObservationGroups(steps=[trim]))
    create_sheet(root, "Mesures du four", "data")
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = _launch()
    _set(app.radio, "Espace de l’analyse", "Prétraitement")
    _set(app.radio, "Rubrique de prétraitement", "Lissage")
    _set(app.selectbox, "Variable à lisser", "Air")
    _set(app.selectbox, "Horodatage du lissage", "Time")
    _set(app.selectbox, "Méthode de lissage", "EWMA")
    _set(app.slider, "Fenêtre de lissage (observations)", 2)
    _set(app.slider, "Poids de la dernière valeur", 0.5)
    chronological_ids = [4, 1, 0, 6, 2, 5]
    raw = [4, 8, 6, 20, 12, 24]
    preview = _preview(app)
    assert preview["Entrée"] == dict(zip(chronological_ids, raw, strict=True))
    assert preview["Après lissage"] == dict(
        zip(chronological_ids, [4, 6, 7, 13, 16, 18], strict=True)
    )
    # A change of weight or window takes effect without creating or applying a step.
    _set(app.slider, "Poids de la dernière valeur", 1.0)
    assert _preview(app)["Après lissage"] == preview["Entrée"]
    _set(app.slider, "Poids de la dernière valeur", 0.5)
    _set(app.slider, "Fenêtre de lissage (observations)", 3)
    _set(app.slider, "Observations affichées", (3, 5))
    _set(app.slider, "Observation repère", 3)
    assert _cursor_time(app) == frame.at[0, "Time"]
    _set(app.slider, "Observation repère", 4)
    assert _cursor_time(app) == frame.at[6, "Time"]
    assert any("13,5" in c.value and "3 observations" in c.value for c in app.caption)
    preview = _preview(app)
    assert list(preview["Entrée"]) == [0, 6, 2]
    np.testing.assert_allclose(list(preview["Après lissage"].values()), [6, 13.5, 12.5])
    assert load_observation_groups(root, identity).steps == [trim]

    _set(app.selectbox, "Méthode de lissage", "Moyenne mobile")
    assert all(w.label != "Poids de la dernière valeur" for w in app.slider)
    _set(app.slider, "Fenêtre de lissage (observations)", 3)
    mean = _preview(app)["Après lissage"]
    assert mean[6] == np.mean([8, 6, 20])
    _set(app.selectbox, "Méthode de lissage", "Médiane mobile")
    _set(app.slider, "Fenêtre de lissage (observations)", 3)
    median = _preview(app)["Après lissage"]
    assert median[6] == 8 and mean[6] != median[6]
    assert load_observation_groups(root, identity).steps == [trim]

    _widget(app.button, "Enregistrer le lissage").click().run()
    _widget(app.button, "Revenir à la feuille").click().run()
    expected = {
        f"L{i}": value for i, value in zip(chronological_ids, [4, 6, 6, 8, 12, 20], strict=True)
    }
    for current in (app, _launch()):
        assert not current.exception and not current.error
        assert _widget(current.radio, "Données à afficher").value == "Préparées"
        table = next(df.value for df in current.dataframe if {"Lot", "Groupe"} <= set(df.value))
        assert table.set_index("Lot")["Air"].to_dict() == expected
        for row, smoothed in median.items():
            assert table.set_index("Lot").at[f"L{row}", "Air"] == smoothed
    assert len(load_observation_groups(root, identity).steps) == 2
    next(b for b in app.button if b.label.startswith("**Témoin**")).click().run()
    _set(app.radio, "Espace de l’analyse", "Prétraitement")
    _set(app.radio, "Rubrique de prétraitement", "Lissage")
    _set(app.selectbox, "Variable à lisser", "Air")
    assert len(_preview(app)["Entrée"]) == len(frame)
    assert source.read_bytes() == source_bytes
