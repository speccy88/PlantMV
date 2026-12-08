# ruff: noqa: RUF001
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.analysis_catalog import get_active_analysis
from plant_energy_modeler.timeseries import prepare_observed_series
from plant_energy_modeler.variable_catalog import matching_variables, variable_catalog
from plant_energy_modeler.workbench import save_source_snapshot


def test_variable_profiles_count_finite_measurements_and_filter_names_literally() -> None:
    sample = pd.DataFrame(
        {
            "Débit [1]": [2, 6, np.inf, 4],
            "Pression": [np.nan] * 4,
            "Équipe": ["  ", "jour", None, "nuit"],
            "Automatique": pd.Series([True, False, True, False], dtype="boolean"),
        }
    )
    catalog = variable_catalog(sample)
    flow = catalog.loc["Débit [1]"]
    assert flow["Observations"] == 3
    assert flow[["Minimum", "Maximum", "Moyenne", "Médiane", "Écart-type"]].tolist() == [
        2,
        6,
        4,
        4,
        2,
    ]
    assert matching_variables(catalog, "debit [", "Numérique", "Partielles").index.tolist() == [
        "Débit [1]"
    ]
    assert matching_variables(catalog, "", "Numérique", "Sans données").index.tolist() == [
        "Pression"
    ]
    assert matching_variables(catalog, "", "Booléenne", "Complètes").index.tolist() == [
        "Automatique"
    ]
    assert catalog.loc["Équipe", "Observations"] == 2
    assert pd.isna(catalog.loc["Équipe", "Médiane"])
    empty = variable_catalog(pd.DataFrame())
    assert matching_variables(empty, "FIC").empty


def test_dated_selector_profiles_include_only_eligible_rows() -> None:
    dates = pd.date_range("2025-01-01", periods=4, freq="h")
    frame = pd.DataFrame({"Time": dates, "m": [1, np.inf, 5, 400]})
    series = prepare_observed_series(frame, "Time")
    result = series.availability(visible_rows=pd.Index([0, 1, 2])).loc["m"]
    assert result["Observations"] == 2 and result["Disponibilité"] == "Partielles"
    assert result["Moyenne"] == result["Médiane"] == 3
    assert result["Écart-type"] == pytest.approx(2.8284271247)
    assert (result["Premier relevé"], result["Dernier relevé"]) == (dates[0], dates[2])


def test_search_and_batch_selection_in_analysis_and_time_series(
    tmp_path: Path, monkeypatch
) -> None:
    tags = ["FIC_vapeur", "FIC_air1", "FIC_air2", "FIC_air3", "FIC_LiqueurNoire"]
    frame = pd.DataFrame({name: [i + 2, i + 5, i + 1] for i, name in enumerate(tags)})
    frame["SO2"] = [1, 5, 3]
    frame["Mode"] = ["jour", "jour", "nuit"]
    frame["Indisponible"] = [np.nan] * 3
    frame["Time"] = pd.date_range("2025-01-01", periods=3, freq="h")
    save_source_snapshot(tmp_path, "mesures.parquet", frame.to_parquet(index=False))
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()

    def section(label: str):
        return next(w for w in app.expander if w.label == label)

    def widget(elements, label: str):
        return next(w for w in elements if w.label == label)

    panel = section("Nouvelle analyse")
    widget(panel.radio, "Variables disponibles").set_value("Choisir les variables").run()
    panel = section("Nouvelle analyse")
    chosen = widget(panel.multiselect, "Variables à inclure").key
    query = widget(panel.text_input, "Rechercher par nom").key
    app.multiselect(key=chosen).set_value(["SO2"]).run()
    app.text_input(key=query).set_value("fic").run()
    panel = section("Nouvelle analyse")
    assert "5 / 8 variables" in [c.value for c in panel.caption]
    assert panel.dataframe[0].value["Variable"].tolist() == tags
    widget(panel.button, "Ajouter les correspondances").click().run()
    assert app.multiselect(key=chosen).value == ["SO2", *tags]
    app.text_input(key=query).set_value("air2").run()
    assert app.multiselect(key=chosen).value == ["SO2", *tags]
    widget(section("Nouvelle analyse").button, "Retirer les correspondances").click().run()
    assert app.multiselect(key=chosen).value == [
        "SO2",
        *[name for name in tags if name != "FIC_air2"],
    ]
    widget(section("Nouvelle analyse").button, "Ajouter les correspondances").click().run()
    app.multiselect(key=chosen).set_value(tags).run()
    app.text_input(key=query).set_value("introuvable").run()
    panel = section("Nouvelle analyse")
    assert widget(panel.button, "Ajouter les correspondances").disabled
    assert app.multiselect(key=chosen).value == tags
    widget(panel.text_input, "Nom de l’analyse").set_value("Air et vapeur")
    widget(panel.button, "Créer l’analyse").click().run()
    assert not app.exception and not app.error
    active = get_active_analysis(tmp_path)
    assert active and active.columns == ["Time", *tags]

    widget(app.radio, "Vue de la feuille principale").set_value("Séries temporelles").run()
    panel = section("Variables et horodatage")
    visible = widget(panel.multiselect, "Variables à tracer").key
    search = widget(panel.text_input, "Rechercher par nom").key
    app.multiselect(key=visible).set_value(["FIC_vapeur"]).run()
    app.text_input(key=search).set_value("air").run()
    panel = section("Variables et horodatage")
    assert "3 / 5 variables" in [c.value for c in panel.caption]
    assert not any(w.label == "Type de variable" for w in panel.selectbox)
    widget(panel.button, "Ajouter les correspondances").click().run()
    assert app.multiselect(key=visible).value == ["FIC_vapeur", "FIC_air1", "FIC_air2", "FIC_air3"]
    assert not app.exception and not app.error
