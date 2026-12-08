# ruff: noqa: RUF001
"""Follow a region through the inspector, masked reconstruction and a project archive."""

import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.analysis_catalog import get_project_source
from plant_energy_modeler.workbench import observation_source_key

ROOT = Path(__file__).resolve().parents[1]


def test_training_workshop_independent_scopes_selection_and_archived_evidence():
    example = ROOT / "examples/fixtures/diagnostics_acp.csv"
    frame = pd.read_csv(example)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40)
    app.query_params["vue"] = "tutoriel"
    app.run()
    app.radio(key="tutorial_track").set_value("Fonctions de PlantMV").run()
    app.selectbox(key="tutorial_function").set_value(
        "Mener une investigation avec les diagnostics ACP"
    ).run()
    app.button(key="course_open").click().run()
    assert not app.exception and not app.error
    workshop = Path(app.session_state["active_project_root"])
    source = get_project_source(workshop)
    assert source is not None
    key = observation_source_key(source, None, None)

    def widget(items, label):
        return next(w for w in items if w.label == label)

    def open_page(label):
        app.radio(key=f"diag_page_{key}").set_value(label).run()
        assert not app.exception and not app.error

    widget(app.checkbox, "Définir un ensemble d’observations").check().run()
    widget(app.radio, "Définition de l’ensemble").set_value("Catégorie").run()
    widget(app.selectbox, "Colonne catégorielle").set_value("Ensemble").run()
    for scope in frame.Ensemble.unique():
        widget(app.multiselect, "Valeurs incluses").set_value([scope]).run()
        widget(app.button, "Ajouter aux choix d’ensembles").click().run()
    for label, scope in [
        ("Observations d’apprentissage", "Apprentissage"),
        ("Calibration des seuils", "Calibration"),
        ("Validation indépendante", "Validation"),
        ("Ensemble à analyser", "Analyse"),
    ]:
        widget(app.selectbox, label).set_value(f"Ensemble · {scope}")
    widget(app.number_input, "Nombre de composantes retenues").set_value(1)
    widget(app.button, "Ajuster le modèle ACP").click().run()
    model = app.session_state[f"advanced_model_{key}"][1]
    open_page("Indicateurs T² et SPE")
    protocol = app.session_state[f"diag_protocol_{key}"]
    assert protocol.t2_limit == pytest.approx(1.783432, rel=1e-5)
    assert protocol.spe_limit == pytest.approx(0.017584, rel=1e-4)
    widget(app.selectbox, "Région à sélectionner").set_value(
        "Déplacement et erreur de reconstruction"
    ).run()
    widget(app.button, "Sélectionner les observations de cette région").click().run()
    selected = app.session_state[f"observation_selection_{key}"]
    assert len(selected) == 24 and set(range(400, 416)).issubset(selected)
    widget(app.button, "Examiner la sélection dans l’inspecteur").click().run()
    assert app.radio(key=f"diag_page_{key}").value == "Inspecteur d’observations"
    assert widget(app.selectbox, "Observation à examiner").value in selected
    open_page("Reconstruction des mesures")
    widget(app.selectbox, "Variable à reconstruire").set_value("X03")
    widget(app.radio, "Méthode de reconstruction").set_value(
        "Estimation à partir des autres variables"
    ).run()
    assert app.session_state[f"observation_selection_{key}"] == selected
    assert app.session_state[f"advanced_model_{key}"][1] is model
    open_page("Rapport d’investigation")
    widget(app.text_input, "Titre de l’investigation").set_value("Exercice synthétique")
    widget(app.button, "Enregistrer l’investigation").click().run()
    assert not app.exception and not app.error
    [path] = (workshop / "exploration/investigations").glob("*.zip")
    with ZipFile(path) as archive:
        record = json.loads(archive.read("investigation.json"))
        assert record["examined_rows"] == list(selected)
        assert record["training_rows"] == list(range(160))
        assert record["protocol"]["validation_rows"] == list(range(256, 352))
        rows = pd.read_csv(archive.open("observations.csv"))
        assert len(rows) == len(selected)
        assert rows["T²"].gt(protocol.t2_limit).all() and rows["SPE"].gt(protocol.spe_limit).all()
        measures = pd.read_csv(archive.open("mesures.csv")).set_index("Observation")
        assert measures.at[401, "X01"] == pytest.approx(frame.at[400, "X01"])
    assert source.read_bytes() == example.read_bytes()
