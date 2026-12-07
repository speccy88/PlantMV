from datetime import date
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.frozen_energy_archive import saved_energy_archive

_APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _open_view() -> AppTest:
    app = AppTest.from_file(_APP, default_timeout=30).run()
    app.radio(key="workspace_radio").set_value("Analyse énergétique").run()
    app.radio(key="energy_step").set_value("Modèle énergétique figé").run()
    return app


def _widget(widgets, label: str):
    return next(w for w in widgets if w.label == label)


def _upload(app: AppTest, data: bytes) -> None:
    app.file_uploader[0].set_value(("modele.zip", data, "application/zip")).run()
    _widget(app.button, "Importer le paquet").click().run()


def test_import_reopen_filters_and_reject_invalid_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frozen_energy_zip: bytes
) -> None:
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = _open_view()
    assert _widget(app.button, "Importer le paquet").disabled
    source = tmp_path / "source" / "existant.csv"
    source.parent.mkdir(exist_ok=True)
    source.write_text("a,b\n1,3\n")

    with_comparison = BytesIO(frozen_energy_zip)
    with ZipFile(with_comparison, "a") as package:
        package.writestr(
            "Exemple/resultats/comparatif_suivi_2026.csv",
            "modele,perimetre,jours,reel_MWh,predit_MWh,economies_MWh,subvention_CAD\n"
            "Essai,admissibles_modele,1,1100,1069.5,-30.5,-3050\n",
        )
    _upload(app, with_comparison.getvalue())
    assert not app.exception and not app.error
    assert _widget(app.metric, "Jours retenus").value == "1 / 5"
    assert _widget(app.metric, "Économies (MWh)").value == "-30,50"
    assert _widget(app.metric, "FSU nominale (%)").value == "Indisponible"
    assert len(app.get("plotly_chart")) == 1
    control = next(t.value for t in app.dataframe if "Contrôle" in t.value)
    assert control["Contrôle"].eq("Concordant").all()
    assert app.get("download_button")[0].label == "Exporter les résultats quotidiens (CSV)"
    _widget(app.selectbox, "Journées du tableau").set_value("Journées exclues").run()
    assert len(app.dataframe[-1].value) == 4
    _widget(app.date_input, "Début du suivi").set_value(date(2026, 3, 9)).run()
    assert _widget(app.metric, "Jours retenus").value == "0 / 4"
    _widget(app.date_input, "Fin du suivi").set_value(date(2026, 3, 8)).run()
    assert any("date de début" in e.value for e in app.error)
    _widget(app.button, "Toute la période").click().run()
    assert not app.error and _widget(app.metric, "Jours retenus").value == "1 / 5"

    fresh = AppTest.from_file(_APP, default_timeout=30).run()
    assert fresh.radio(key="energy_step").value == "Modèle énergétique figé"
    assert _widget(fresh.metric, "Jours retenus").value == "1 / 5"
    path = saved_energy_archive(tmp_path)
    assert path is not None
    before = path.read_bytes()
    _upload(fresh, b"archive illisible")
    assert any("Importation impossible" in e.value for e in fresh.error)
    assert path.read_bytes() == before
    assert _widget(fresh.metric, "Jours retenus").value == "1 / 5"
    _widget(fresh.radio, "Données à évaluer").set_value("Référence fournie dans le paquet").run()
    assert not fresh.exception and not fresh.error
    assert _widget(fresh.metric, "Jours retenus").value == "4 / 5"
    assert _widget(fresh.metric, "Écart de référence (MWh)").value == "-72,00"
    assert all("Économies" not in w.label for w in fresh.metric)
    assert source.read_text() == "a,b\n1,3\n"
