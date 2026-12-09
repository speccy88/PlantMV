"""The optional Kumo evaluation follows the selected data and invalidates changed settings."""

import numpy as np
from test_predictive_comparison_view import _field, _open

import kumo_view
from plant_energy_modeler import kumo_tabular


def test_kumo_evaluation_is_explicit_and_results_match_controls(tmp_path, monkeypatch):
    app = _open(tmp_path, monkeypatch, goal="predictive")
    _field(app.radio, "Objectif").set_value("Évaluer Kumo Tabular").run()
    monkeypatch.setattr(kumo_view, "find_spec", lambda name: None)
    app.run()
    assert _field(app.button, "Évaluer Kumo sur les observations").disabled
    monkeypatch.setattr(kumo_view, "find_spec", lambda name: True)
    calls = []

    def predict(context, target, query, stypes, size, device):
        calls.append((len(context), list(query.columns), size))
        return np.full(len(query), target.mean().iloc[0]), "cuda" if device == "cuda" else "cpu"

    monkeypatch.setattr(kumo_tabular, "_predict", predict)
    app.run()
    assert not calls
    _field(app.selectbox, "Variable à prédire (Y)").set_value("Y").run()
    _field(app.button, "Évaluer Kumo sur les observations").click().run()
    assert not app.exception and not app.error
    assert calls == [(80, ["X"], "small")]
    assert "Télécharger les résultats Kumo (CSV)" in [b.label for b in app.get("download_button")]
    _field(app.selectbox, "Processeur pour Kumo").set_value("cuda").run()
    _field(app.button, "Évaluer Kumo sur les observations").click().run()
    assert not app.exception and not app.error
    timings = next(item.value for item in app.dataframe if "Durée (s)" in item.value.columns)
    assert timings["Moteur"].tolist() == ["CPU", "CUDA"]
    _field(app.slider, "Validation chronologique (%)").set_value(25).run()
    assert "Télécharger les résultats Kumo (CSV)" not in [
        b.label for b in app.get("download_button")
    ]
    assert len(calls) == 2
    device = _field(app.selectbox, "Processeur pour Kumo")
    assert "GPU Windows (DirectML, expérimental)" in device.options
    device.set_value("directml").run()
    assert not app.exception
    _field(app.selectbox, "Taille du modèle Kumo").set_value("medium").run()
    assert (
        "GPU Windows (DirectML, expérimental)"
        not in _field(app.selectbox, "Processeur pour Kumo").options
    )
    assert len(calls) == 2
