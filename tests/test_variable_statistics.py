from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from worksheet_navigation import open_view

from plant_energy_modeler.exploration import ObservationGroup, ObservationGroups
from plant_energy_modeler.variable_statistics import variable_statistics
from plant_energy_modeler.workbench import (
    observation_source_key,
    save_observation_groups,
    save_source_snapshot,
)


def test_statistics_use_finite_measurements_and_explicit_conventions():
    data = pd.DataFrame(
        {
            "X": [1.0, 2.0, 2.0, 3.0, 7.0, np.inf, np.nan],
            "Unique": [1, 2, 3, 4, 5, 6, 7],
            "Ex æquo": [1, 1, 2, 2, np.nan, np.inf, np.nan],
            "Constante": [6.0] * 7,
            "Vide": [np.nan] * 7,
            "Texte": ["v"] * 7,
        }
    )
    table = variable_statistics(data).set_index("Nom")
    assert "Texte" not in table.index
    row = table.loc["X"]
    assert row[["Compte", "Minimum", "Maximum", "Mode"]].tolist() == [5, 1, 7, 2]
    assert row["Moyenne"] == 3 and row["Médiane"] == 2 and row["Écart médian absolu"] == 1
    assert row["Variance"] == 5.5
    assert row["Asymétrie"] == pytest.approx(3 / np.sqrt(5.5))
    assert row["Aplatissement"] == pytest.approx(402 / 121)
    assert row[
        ["Minimum statistique", "Premier quartile", "Troisième quartile", "Maximum statistique"]
    ].tolist() == [0.5, 2, 3, 4.5]
    assert pd.isna(table.loc["Ex æquo", "Mode"])
    assert pd.isna(table.loc["Unique", "Mode"])
    assert table.loc["Constante", "Écart-type"] == 0
    assert pd.isna(table.loc["Constante", "Aplatissement"])
    assert table.loc["Vide", "Compte"] == 0 and pd.isna(table.loc["Vide", "Moyenne"])


def test_statistics_table_switches_population_groups_and_columns(tmp_path, monkeypatch):
    source = save_source_snapshot(tmp_path, "a.csv", b"Air,Vapeur\n1,6\n2,9\n4,\n8,12\n")
    key = observation_source_key(source, None, None)
    save_observation_groups(
        tmp_path,
        key,
        ObservationGroups(
            groups=[
                ObservationGroup(name="Quart A", color="#123456", rows=[0, 2]),
                ObservationGroup(name="Quart B", color="#654321", rows=[0, 1]),
            ]
        ),
    )
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    entry = str(Path(__file__).parents[1] / "app.py")

    def launch():
        app = AppTest.from_file(entry, default_timeout=30).run()
        app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
        open_view(app, "Statistiques des variables")
        assert not app.exception and not app.error
        return app

    def table(app):
        return next(df.value for df in app.dataframe if "Nom" in df.value and "Compte" in df.value)

    app = launch()
    assert table(app).set_index("Nom")["Compte"].to_dict() == {"Air": 4, "Vapeur": 3}
    next(r for r in app.radio if r.label == "Calcul des statistiques").set_value("Par groupe").run()
    assert table(app).query("Nom == 'Air'").set_index("Groupe")["Compte"].to_dict() == {
        "Quart A": 2,
        "Quart B": 2,
        "Sans groupe": 1,
    }
    next(w for w in app.multiselect if w.label == "Groupes à comparer").set_value(["Quart A"]).run()
    result = table(app).set_index("Nom")
    assert result["Groupe"].tolist() == ["Quart A", "Quart A"]
    assert result.loc["Air", "Moyenne"] == 2.5 and result.loc["Vapeur", "Compte"] == 1
    next(w for w in app.checkbox if w.label == "Variance").uncheck().run()
    assert "Variance" not in table(app)
    app = launch()
    assert next(r for r in app.radio if r.label == "Calcul des statistiques").value == "Par groupe"
    assert "Variance" not in table(app)
    assert not app.exception and not app.error
