from pathlib import Path

from streamlit.testing.v1 import AppTest

from plant_energy_modeler.analysis_sheets import get_active_sheet, list_sheets

_APP = """
from pathlib import Path
import os
import streamlit as st
from sheet_view import render_sheet_picker

sheet = render_sheet_picker(Path(os.environ["TEST_SHEET_WORKSPACE"]), key="sample")
st.caption(sheet.name)
"""


def test_open_create_cancel_and_reopen_sheet(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    monkeypatch.setenv("TEST_SHEET_WORKSPACE", str(tmp_path))
    app = AppTest.from_string(_APP).run()
    assert app.caption[0].value == "Feuille principale"
    assert not (tmp_path / "sheets").exists()

    app.button(key="sheet_add_sample").click().run()
    app.text_input(key="sheet_name_sample").set_value("Étude vapeur")
    app.selectbox(key="sheet_kind_sample").set_value("overlay")
    next(b for b in app.button if b.label == "Créer la feuille").click().run()
    created = get_active_sheet(tmp_path)
    assert (created.name, created.kind) == ("Étude vapeur", "overlay")
    assert app.caption[0].value == "Étude vapeur"

    app.button(key="sheet_add_sample").click().run()
    app.text_input(key="sheet_name_sample").set_value("étude vapeur")
    next(b for b in app.button if b.label == "Créer la feuille").click().run()
    assert "déjà utilisé" in app.error[0].value
    next(b for b in app.button if b.label == "Annuler").click().run()
    assert len(list_sheets(tmp_path)) == 2
    assert not app.text_input and not app.error

    app.selectbox(key="sheet_active_sample").set_value("main").run()
    assert app.caption[0].value == "Feuille principale"
    app.selectbox(key="sheet_active_sample").set_value(created.id).run()
    assert get_active_sheet(tmp_path).id == created.id
    reopened = AppTest.from_string(_APP).run()
    assert reopened.selectbox(key="sheet_active_sample").value == created.id
    assert not app.exception and not reopened.exception
