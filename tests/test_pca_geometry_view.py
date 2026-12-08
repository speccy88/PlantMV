"""Verify that a descriptive component name survives reopening a diagnostic sheet."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.analysis_sheets import create_sheet, open_sheet
from plant_energy_modeler.workbench import save_source_snapshot


def test_circle_biplot_and_named_component_persistence(tmp_path, monkeypatch):
    rng = np.random.default_rng(3378)
    data = pd.DataFrame(rng.normal(size=(30, 4)), columns=list("ABCD"))
    save_source_snapshot(tmp_path, "mesures.csv", data.to_csv(index=False).encode())
    sheet = create_sheet(tmp_path, "Projection", "diagnostics")
    open_sheet(tmp_path, sheet.id)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))

    def open_diagnostics():
        app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30).run()
        return app.radio(key="workspace_radio").set_value("Analyse multivariée").run()

    def field(widgets, label):
        return next(w for w in widgets if w.label == label)

    def chart(app, identifier):
        assert not app.exception
        return next(
            json.loads(c.proto.spec) for c in app.get("plotly_chart") if identifier in c.proto.id
        )

    app = open_diagnostics()
    field(app.radio, "Coordonnées des variables").set_value("Cercle des corrélations").run()
    assert chart(app, "advanced_circle_")["layout"]["yaxis"]["scaleanchor"] == "x"
    field(app.checkbox, "Afficher le biplot").check().run()
    assert len(chart(app, "pca_biplot_")["layout"]["annotations"]) == 4
    field(app.multiselect, "Variables du biplot").set_value(["B", "D"]).run()
    assert len(chart(app, "pca_biplot_")["layout"]["annotations"]) == 2
    field(app.checkbox, "Examiner une composante").check().run()
    field(app.text_input, "Nom descriptif de CP1").set_value("Nom choisi").run()
    assert not app.exception
    again = open_diagnostics()
    assert "Nom choisi" in chart(again, "advanced_loadings_")["layout"]["xaxis"]["title"]["text"]
    field(again.checkbox, "Examiner la validation du modèle").check().run()
    field(again.selectbox, "Plan de validation croisée").set_value(
        "Observations indépendantes"
    ).run()
    field(again.checkbox, "Calculer le Q² selon ce plan").check().run()
    assert not again.exception and not again.error
