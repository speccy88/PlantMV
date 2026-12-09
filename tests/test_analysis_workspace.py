# ruff: noqa: RUF001
"""Integration of shared project sources, named analyses and retained analysis state."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from worksheet_navigation import open_view, sheet_kind

from plant_energy_modeler.analysis_catalog import (
    analysis_observation_key,
    configure_analysis,
    create_analysis,
    get_active_analysis,
    get_project_source,
    set_active_analysis,
)
from plant_energy_modeler.dataset_library import import_dataset
from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups
from plant_energy_modeler.exploration_transforms import CalculatedMeasurement
from plant_energy_modeler.workbench import (
    observation_source_key,
    save_observation_groups,
    save_source_snapshot,
)


def test_named_analyses_share_source_with_distinct_measures_and_saved_views(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    measurements = pd.DataFrame(
        {
            "Heure": pd.date_range("2025-02-01", periods=30, freq="h"),
            "Vapeur": np.arange(30) ** 1.2,
            "Air": np.sin(np.arange(30)),
            "Aux": np.arange(30) ** 2,
        }
    )
    stream = BytesIO()
    with pd.ExcelWriter(stream, engine="openpyxl") as writer:
        measurements.to_excel(writer, index=False, sheet_name="Data")
        measurements.rename(columns={"Vapeur": "Niveau"}).to_excel(
            writer, index=False, sheet_name="Pression"
        )
    source = save_source_snapshot(tmp_path, "source.xlsx", stream.getvalue())
    first = create_analysis(tmp_path, "Combustion", source=source, sheet="Data")
    second = create_analysis(
        tmp_path, "Pression", source=source, sheet="Pression", columns=["Niveau", "Aux"]
    )
    key = analysis_observation_key(first, observation_source_key(source, "Data", None))
    settings = ObservationGroups(
        groups=[ObservationGroup(name="Régime A", color="#005566", rows=[1, 2])],
        steps=[
            CalculatedMeasurement(
                name="Rapport", operation="difference", reference="Vapeur", operands=["Aux"]
            )
        ],
    )
    save_observation_groups(first.workspace_root(tmp_path), key, settings)
    configure_analysis(tmp_path, first.id, source=source, sheet="Data", columns=["Vapeur", "Air"])
    set_active_analysis(tmp_path, first.id)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app_file = Path(__file__).parents[1] / "app.py"

    def launch():
        app = AppTest.from_file(str(app_file), default_timeout=40).run()
        return app.radio(key="workspace_radio").set_value("Analyse multivariée").run()

    def field(collection, label):
        return next(widget for widget in collection if widget.label == label)

    def switch(app, entry):
        next(
            btn for btn in app.button if btn.key and btn.key.endswith("_open_" + entry.id)
        ).click().run()
        assert not app.exception and not app.error

    app = launch()
    assert not app.exception and not app.error
    open_view(app, "ACP")
    assert field(app.multiselect, "Variables de l’ACP").options == ["Vapeur", "Air"]
    assert "Régime A" in field(app.multiselect, "Groupes masqués").options
    field(app.radio, "Données à afficher").set_value("Préparées").run()
    assert field(app.multiselect, "Variables de l’ACP").options == ["Vapeur", "Air", "Rapport"]
    field(app.multiselect, "Variables de l’ACP").set_value(["Vapeur", "Rapport"]).run()
    open_view(app, "Séries temporelles")
    field(app.radio, "Données à afficher").set_value("Préparées").run()
    assert field(app.selectbox, "Colonne d’horodatage").value == "Heure"
    assert field(app.multiselect, "Variables à tracer").options == ["Vapeur", "Air", "Rapport"]
    assert field(app.radio, "Présentation").value == "Grille des variables"
    assert field(app.multiselect, "Variables à tracer").value == ["Vapeur", "Air"]
    field(app.multiselect, "Variables à tracer").set_value(["Air", "Rapport"]).run()
    field(app.selectbox, "Tri de la grille").set_value("Ordre alphabétique").run()
    field(app.radio, "Présentation").set_value("Vue détaillée").run()
    field(app.selectbox, "Variable affichée").set_value("Rapport").run()
    assert field(app.radio, "Présentation").value == "Vue détaillée"
    field(app.number_input, "Nombre de classes").set_value(24).run()

    start = field(app.datetime_input, "Début")
    date = pd.Timestamp("2025-02-01 05:00").to_pydatetime()
    start.set_value(date).run()
    field(app.number_input, "Y minimum").set_value(1.2).run()
    app.session_state["monitor_pending_pca"] = "transfer-a"
    switch(app, second)
    assert get_project_source(tmp_path) == source
    assert field(app.selectbox, "Feuille XLSX").value == "Pression"
    assert sheet_kind(app) == "custom"
    open_view(app, "ACP")
    assert field(app.multiselect, "Variables de l’ACP").options == ["Niveau", "Aux"]
    assert "Régime A" not in field(app.multiselect, "Groupes masqués").options
    assert "monitor_pending_pca" not in app.session_state
    switch(app, first)
    assert sheet_kind(app) == "grid"
    assert field(app.radio, "Données à afficher").value == "Préparées"
    assert field(app.multiselect, "Variables à tracer").value == ["Air", "Rapport"]
    assert app.session_state["monitor_pending_pca"] == "transfer-a"
    reopened = launch()
    assert not reopened.exception and not reopened.error
    assert field(reopened.selectbox, "Feuille XLSX").value == "Data"
    assert sheet_kind(reopened) == "grid"
    assert field(reopened.multiselect, "Variables à tracer").value == ["Air", "Rapport"]
    assert field(reopened.radio, "Présentation").value == "Vue détaillée"
    assert field(reopened.selectbox, "Variable affichée").value == "Rapport"
    assert field(reopened.number_input, "Nombre de classes").value == 24
    assert field(reopened.datetime_input, "Début").value == date
    assert field(reopened.number_input, "Y minimum").value == 1.2
    field(reopened.button, "Revenir à la grille").click().run()
    assert field(reopened.selectbox, "Tri de la grille").value == "Ordre alphabétique"
    assert get_active_analysis(tmp_path).id == first.id


def test_time_column_detection_requires_valid_dates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]))
    from analysis_display import time_columns

    source = pd.DataFrame(
        {
            "Mesure": [2.0, 3.0],
            "Instant": ["2018-12-01T03:00:00", "2018-12-02T03:00:00"],
            "Date vide": pd.Series([pd.NaT, pd.NaT], dtype="datetime64[ns]"),
            "Champ": ["A", "B"],
            "Mélangé": ["2015-04-01", "2015-04-02T00:00:00+00:00"],
        }
    )
    assert time_columns(source, "Champ") == ["Instant"]


def test_switching_the_project_source_applies_to_all_named_analyses(tmp_path, monkeypatch):
    time = pd.date_range("2025-01-01", periods=12, freq="h")
    a = import_dataset(
        "a.csv",
        pd.DataFrame(
            {
                "Date": time,
                "Débit": np.arange(12),
                "Niveau": np.sin(np.arange(12)),
                "Air": np.arange(12) ** 2,
            }
        )
        .to_csv(index=False)
        .encode(),
    )
    b = import_dataset(
        "b.csv",
        pd.DataFrame(
            {"Horodatage": time, "Température": np.arange(12), "Pression": np.sin(np.arange(12))}
        )
        .to_csv(index=False)
        .encode(),
    )
    first = create_analysis(tmp_path, "Débit et niveau", source=a, columns=["Débit", "Niveau"])
    second = create_analysis(tmp_path, "Niveau et air", source=a, columns=["Niveau", "Air"])
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=40).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()

    def variables():
        if sheet_kind(app) == "custom":
            open_view(app, "ACP")
        assert not app.exception and not app.error
        return next(e for e in app.multiselect if e.label == "Variables de l’ACP").options

    def open_analysis(entry):
        next(x for x in app.button if x.key and x.key.endswith("_open_" + entry.id)).click().run()

    assert variables() == ["Niveau", "Air"]
    app.selectbox(key="pca_source").set_value(str(b)).run()
    assert get_project_source(tmp_path) == b
    assert variables() == ["Température", "Pression"]
    open_analysis(first)
    assert get_project_source(tmp_path) == b
    assert variables() == ["Température", "Pression"]
    app.selectbox(key="pca_source").set_value(str(a)).run()
    assert variables() == ["Débit", "Niveau"]
    open_analysis(second)
    assert variables() == ["Niveau", "Air"]


def test_primary_time_calendar_histogram_and_detail_persist_without_catalog_migration(
    tmp_path, monkeypatch
):
    frame = pd.DataFrame(
        {
            "Date": pd.date_range("2025-02-01", periods=20, freq="h"),
            "Température": np.arange(20),
            "Pression": np.cos(np.arange(20)),
        }
    )
    save_source_snapshot(tmp_path, "Historique.csv", frame.to_csv(index=False).encode())
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))

    def open_project():
        app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=40).run()
        return app.radio(key="workspace_radio").set_value("Analyse multivariée").run()

    def find(widgets, label):
        return next(w for w in widgets if w.label == label)

    app = open_project()
    assert sheet_kind(app) == "custom"
    assert not (tmp_path / "analyses" / "catalog.json").exists()
    assert not list((tmp_path / "exploration").glob("display-*.json"))
    open_view(app, "Séries temporelles")
    new_start = pd.Timestamp("2025-02-01 08:00").to_pydatetime()
    find(app.datetime_input, "Début").set_value(new_start).run()
    find(app.number_input, "Nombre de classes").set_value(15).run()
    find(app.multiselect, "Variables à tracer").set_value(["Température", "Pression"]).run()
    find(app.radio, "Présentation").set_value("Vue détaillée").run()
    find(app.selectbox, "Variable affichée").set_value("Pression").run()
    reopened = open_project()
    assert not reopened.exception and not reopened.error
    assert sheet_kind(reopened) == "grid"
    assert find(reopened.selectbox, "Variable affichée").value == "Pression"
    assert find(reopened.datetime_input, "Début").value == new_start
    assert find(reopened.number_input, "Nombre de classes").value == 15
    assert not (tmp_path / "analyses" / "catalog.json").exists()


def test_creating_analysis_on_identical_source_starts_without_groups(tmp_path, monkeypatch):
    x = np.arange(16.0)
    frame = pd.DataFrame({"A": x, "B": np.sin(x), "C": np.cos(x)})
    source = save_source_snapshot(tmp_path, "Mesures.csv", frame.to_csv(index=False).encode())
    first = create_analysis(tmp_path, "Première analyse", source=source)
    identity = observation_source_key(source, None, None)
    save_observation_groups(
        first.workspace_root(tmp_path),
        analysis_observation_key(first, identity),
        ObservationGroups(groups=[ObservationGroup(name="Arrêt", color="#123456", rows=[2])]),
    )
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=40).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()

    def group_names():
        if sheet_kind(app) == "custom":
            open_view(app, "Tableau des données")
        assert not app.exception and not app.error
        return next(w for w in app.multiselect if w.label == "Groupes masqués").options

    assert "Arrêt" in group_names()
    next(w for w in app.text_input if w.label == "Nom de l’analyse").input("Deuxième analyse")
    next(w for w in app.button if w.label == "Créer l’analyse").click().run()
    assert group_names() == ["Sans groupe"]
    active = get_active_analysis(tmp_path)
    assert active.name == "Deuxième analyse"
    save_observation_groups(
        active.workspace_root(tmp_path),
        analysis_observation_key(active, identity),
        ObservationGroups(groups=[ObservationGroup(name="Essai", color="#123456", rows=[2])]),
    )
    app.run()
    assert "Essai" in group_names()
    next(b for b in app.button if b.key and b.key.endswith("_open_" + first.id)).click().run()
    assert "Arrêt" in group_names() and "Essai" not in group_names()
