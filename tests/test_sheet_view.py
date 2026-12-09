from pathlib import Path

from streamlit.testing.v1 import AppTest

from plant_energy_modeler.analysis_sheets import create_sheet, get_active_sheet, list_sheets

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


def _add_sheet(app, analysis_key, name):
    app.button(key=f"sheet_add_{analysis_key}").click().run()
    app.text_input(key=f"sheet_name_{analysis_key}").set_value(name)
    next(b for b in app.button if b.label == "Créer la feuille").click().run()
    assert not app.error and not app.exception


def test_sheet_suggests_type_name_and_keeps_custom_name(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_SHEET_WORKSPACE", str(tmp_path))
    create_sheet(tmp_path, "grille des variables", "grid")
    app = AppTest.from_string(_APP).run()
    app.button(key="sheet_add_sample").click().run()
    assert app.text_input(key="sheet_name_sample").value == "Feuille 1"
    app.selectbox(key="sheet_kind_sample").set_value("grid").run()
    assert app.text_input(key="sheet_name_sample").value == "Grille des variables (2)"
    next(b for b in app.button if b.label == "Créer la feuille").click().run()
    assert get_active_sheet(tmp_path).name == "Grille des variables (2)"

    app.button(key="sheet_add_sample").click().run()
    app.text_input(key="sheet_name_sample").set_value("Débits de référence").run()
    app.selectbox(key="sheet_kind_sample").set_value("overlay").run()
    assert app.text_input(key="sheet_name_sample").value == "Débits de référence"
    app.text_input(key="sheet_name_sample").set_value("")
    next(b for b in app.button if b.label == "Créer la feuille").click().run()
    assert get_active_sheet(tmp_path).name == "Superposition de variables"
    assert not app.exception and not app.error


def test_grid_shortcut_creates_once_and_reopens_the_same_sheet(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    monkeypatch.setenv("TEST_SHEET_WORKSPACE", str(tmp_path))
    scores = create_sheet(tmp_path, "Grille des variables", "pca")
    app = AppTest.from_string(
        _APP
        + """
from sheet_view import render_group_grid_link
if sheet.kind == "pca":
    render_group_grid_link(Path(os.environ["TEST_SHEET_WORKSPACE"]), key="source")
"""
    ).run()
    shortcut = app.button(key="group_grid_source")
    assert shortcut.label == "Créer une grille pour examiner les groupes"
    shortcut.click().run()
    grid = get_active_sheet(tmp_path)
    assert grid.kind == "grid" and grid.name == "Grille des variables (2)"
    app.selectbox(key="sheet_active_sample").set_value(scores.id).run()
    shortcut = app.button(key="group_grid_source")
    assert grid.name in shortcut.label
    shortcut.click().run()
    assert not app.exception and not app.error
    assert get_active_sheet(tmp_path) == grid and len(list_sheets(tmp_path)) == 3


def test_delayed_selector_event_after_sheet_creation_loses_its_session_key(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    monkeypatch.setenv("TEST_SHEET_WORKSPACE", str(tmp_path))
    app = AppTest.from_string(_APP).run()
    _add_sheet(app, "sample", "Débits du four")
    active = get_active_sheet(tmp_path)

    # A delayed browser event still identifies the widget by its protobuf id after
    # Streamlit has discarded the user key during the navigation rerun.
    picker = app.selectbox(key="sheet_active_sample")
    event = app._tree.get_widget_states()
    next(w for w in event.widgets if w.id == picker.id).string_value = "Feuille principale"
    del app.session_state[picker.key]
    app._run(event)

    assert not app.exception, [error.value for error in app.exception]
    assert not app.error
    assert app.caption[0].value == active.name
    assert get_active_sheet(tmp_path).id == active.id
    app.selectbox(key="sheet_active_sample").select_index(0).run()
    assert app.caption[0].value == "Feuille principale"


def test_previous_analysis_selector_event_does_not_change_either_analysis(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    monkeypatch.setenv("TEST_SHEET_WORKSPACE", str(tmp_path))
    app = AppTest.from_string(
        """
from pathlib import Path
import os
import streamlit as st
from sheet_view import render_sheet_picker

analysis = st.radio("Analyse", ["Cuve", "Four"])
sheet = render_sheet_picker(Path(os.environ["TEST_SHEET_WORKSPACE"]) / analysis, key=analysis)
st.caption(sheet.name)
"""
    ).run()
    _add_sheet(app, "Cuve", "Mesures")
    first = get_active_sheet(tmp_path / "Cuve")
    previous = app.selectbox(key="sheet_active_Cuve")
    app.radio[0].set_value("Four").run()
    _add_sheet(app, "Four", "Mesures")
    second = get_active_sheet(tmp_path / "Four")
    assert first.id != second.id

    # A queued event for Cuve arrives alongside the current Four widgets.
    event = app._tree.get_widget_states()
    event.widgets.add(id=previous.id, string_value="Feuille principale")
    app._run(event)

    assert not app.exception, [error.value for error in app.exception]
    assert not app.error
    assert get_active_sheet(tmp_path / "Four").id == second.id
    assert get_active_sheet(tmp_path / "Cuve").id == first.id
    app.radio[0].set_value("Cuve").run()
    assert app.selectbox(key="sheet_active_Cuve").value == first.id
