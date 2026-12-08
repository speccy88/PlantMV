# ruff: noqa: RUF001
"""Archive integrity and investigation navigation through the normal Streamlit entry point."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.exercise_pca import fit_exercise_pca
from plant_energy_modeler.investigation import Investigation, save_investigation
from plant_energy_modeler.pca_thresholds import assessment_protocol
from plant_energy_modeler.workbench import observation_source_key, save_source_snapshot


def test_archive_contains_measures_mask_groups_and_frozen_model(tmp_path):
    x = np.arange(20.0)
    frame = pd.DataFrame({"A": x, "B": np.cos(x), "C": np.sin(x)})
    frame.loc[17, "A"] = np.nan
    train = frame.index[:9]
    model = fit_exercise_pca(frame.loc[train], list(frame), 2)
    proj = model.project(frame)
    rows = frame.index[15:]
    protocol = assessment_protocol(
        proj.indicators,
        train,
        frame.index[9:12],
        frame.index[12:15],
        rows,
        calibration_scope="Lot B",
        validation_scope="Lot C",
        analysis_scope="Lot D",
    )
    record = Investigation(
        title="Essai",
        source="Données.csv",
        source_key="9" * 64,
        preparation_steps=(),
        model=model,
        training_scope="Lot A",
        training_rows=train.tolist(),
        protocol=protocol,
        examined_rows=rows.tolist(),
        notes="<b>hypothèse à vérifier</b>",
    )

    def save():
        return save_investigation(
            tmp_path, record, proj, frame, pd.Series(x), {15: ["Groupe A", "Groupe B"]}, ""
        )

    path = save()
    original = path.read_bytes()
    assert save() != path and original == path.read_bytes()
    with ZipFile(path) as archive:
        assert Investigation.model_validate_json(archive.read("investigation.json")) == record
        calibration = pd.read_csv(archive.open("calibration.csv"))
        np.testing.assert_allclose(calibration[["T²", "SPE"]].quantile(0.95), protocol.limits)
        validation = pd.read_csv(archive.open("validation.csv"))
        assert validation["Observation"].tolist() == [13, 14, 15]
        observed = pd.read_csv(archive.open("observations.csv")).set_index("Observation")
        assert observed.at[16, "Groupes"] == '["Groupe A", "Groupe B"]'
        assert observed.at[18, "Évaluable"] == False  # noqa: E712
        assert np.isnan(observed.at[18, "T²"])
        assert observed.at[20, "T²"] == proj.indicators.at[19, "T²"]
        measures = pd.read_csv(archive.open("mesures.csv")).set_index("Observation")
        assert np.isclose(measures.at[18, "B"], frame.at[17, "B"])
        assert pd.isna(measures.at[18, "A"])
        assert "&lt;b&gt;hypothèse" in archive.read("rapport.html").decode()
        contributions = pd.read_csv(archive.open("contributions-spe.csv"), index_col=0).dropna()
        np.testing.assert_allclose(contributions.sum(axis=1), observed["SPE"].dropna())


def test_inspection_from_a_different_sheet_keeps_selection_and_saves_report(tmp_path, monkeypatch):
    data = pd.DataFrame(
        {"X": np.arange(18.0), "Y": np.sin(np.arange(18.0)), "Z": np.cos(np.arange(18.0))}
    )
    source = save_source_snapshot(tmp_path, "observations.csv", data.to_csv(index=False).encode())
    key = observation_source_key(source, None, None)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=40).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    app.radio(key="analysis_kind").set_value("Diagnostics ACP").run()
    app.radio(key=f"diag_page_{key}").set_value("Indicateurs T² et SPE").run()
    app.button(key=f"max_{key}_SPE").click().run()
    selection = app.session_state[f"observation_selection_{key}"]
    app.radio(key="analysis_kind").set_value("Séries temporelles").run()
    app.button(key=f"open_diagnostic_selection_{key}").click().run()
    assert not app.exception
    assert app.radio(key=f"diag_page_{key}").value == "Inspecteur d’observations"
    assert app.session_state[f"observation_selection_{key}"] == selection
    app.selectbox(key=f"diag_goal_{key}").select("Consigner les résultats").run()
    app.button(key=f"diag_navigate_{key}").click().run()
    assert app.radio(key=f"diag_page_{key}").value == "Rapport d’investigation"
    app.radio(key=f"diag_page_{key}").set_value("Contributions et mesures").run()
    app.button(key=f"diag_attach_{key}").click().run()
    assert app.radio(key=f"diag_page_{key}").value == "Rapport d’investigation"

    next(field for field in app.text_input if field.label == "Titre de l’investigation").input(
        "Cas"
    )
    next(b for b in app.button if b.label == "Enregistrer l’investigation").click().run()
    assert not app.exception
    [path] = (tmp_path / "exploration" / "investigations").glob("*.zip")
    with ZipFile(path) as archive:
        evidence = Investigation.model_validate_json(archive.read("investigation.json"))
        assert tuple(evidence.examined_rows) == tuple(selection)
        attached = [member for member in archive.namelist() if member.startswith("tableaux/")]
        assert attached and all(archive.read(member).strip() for member in attached)
        assert evidence.chart_page == "Contributions et mesures"
        assert "plotly.js" in archive.read("rapport.html").decode()
