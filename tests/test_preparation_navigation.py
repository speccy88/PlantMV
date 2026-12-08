# ruff: noqa: RUF001
"""A worksheet evaluates its own branch; the analysis prepares the unfiltered observations."""

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.analysis_catalog import analysis_observation_key, create_analysis
from plant_energy_modeler.analysis_sheets import create_sheet
from plant_energy_modeler.display_filters import DisplayFilters, update_display_filters
from plant_energy_modeler.preprocessing import RollingSmooth
from plant_energy_modeler.workbench import (
    load_observation_groups,
    observation_source_key,
    save_source_snapshot,
)

_APP = Path(__file__).parents[1] / "app.py"


def _field(elements, name):
    return next(item for item in elements if item.label == name)


def _open():
    app = AppTest.from_file(str(_APP), default_timeout=30).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    assert not app.exception and not app.error
    return app


def _values(app):
    return next(table.value["A"].tolist() for table in app.dataframe if "Groupe" in table.value)


def test_analysis_preparation_is_separate_from_worksheet_and_display_filters(tmp_path, monkeypatch):
    frame = pd.DataFrame(
        {"Time": pd.date_range("2026-01-01", periods=5, freq="h"), "A": [10, 30, 20, 50, 90]}
    )
    source = save_source_snapshot(tmp_path, "four.parquet", frame.to_parquet(index=False))
    analysis = create_analysis(tmp_path, "Conduite du four", source=source)
    workspace = analysis.workspace_root(tmp_path)
    key = analysis_observation_key(analysis, observation_source_key(source, None, None))
    first = create_sheet(workspace, "Données du four", "data")
    second = create_sheet(workspace, "Contrôle", "data")
    update_display_filters(
        workspace, key, lambda _: DisplayFilters(ranges={"A": (20.0, None)}, selection=[0, 2])
    )
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))

    app = _open()
    assert _field(app.selectbox, "Feuille active").value == second.id
    assert _values(app) == [30, 20, 50, 90]
    assert not any(item.label == "Rubrique de prétraitement" for item in app.radio)
    assert not any(item.label == "Vue de la feuille principale" for item in app.radio)
    _field(app.radio, "Espace de l’analyse").set_value("Prétraitement").run()
    assert not app.exception and not app.error
    assert not any(item.label == "Feuille active" for item in app.selectbox)
    assert not any(item.label == "Données à afficher" for item in app.radio)
    assert not any(item.label == "Filtres d’affichage de l’analyse" for item in app.expander)
    assert any("Lignes source ciblées · 2" in c.value for c in app.caption)
    _field(app.radio, "Rubrique de prétraitement").set_value("Lissage").run()
    _field(app.selectbox, "Méthode de lissage").set_value("Médiane mobile").run()
    _field(app.slider, "Fenêtre de lissage (observations)").set_value(3).run()
    _field(app.button, "Enregistrer le lissage").click().run()
    assert not app.exception and not app.error
    assert load_observation_groups(workspace, key).steps == [
        RollingSmooth(variable="A", time_column="Time", method="median", window=3)
    ]
    _field(app.button, "Revenir à la feuille").click().run()
    assert not app.exception and not app.error
    stage = _field(app.radio, "Données à afficher")
    assert stage.value == "Préparées"
    # The new browser radio must also mount with that choice checked on its first render.
    assert stage.proto.HasField("default") and stage.options[stage.proto.default] == "Préparées"
    # The discarded first display row (A=10) still contributes to the rolling median.
    assert _values(app) == [20, 20, 30, 50]
    reopened = _open()
    assert _field(reopened.selectbox, "Feuille active").value == second.id
    assert _values(reopened) == [20, 20, 30, 50]
    _field(reopened.selectbox, "Feuille active").set_value(first.id).run()
    assert _field(reopened.radio, "Données à afficher").value == "Brutes"
    assert _values(reopened) == [30, 20, 50, 90]
