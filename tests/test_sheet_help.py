import base64
import json
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.analysis_sheets import SHEET_LABELS, get_active_sheet, list_sheets

_ROOT = Path(__file__).parents[1]
_PREVIEWS = _ROOT / "ui_assets" / "sheet_previews"


def test_each_sheet_type_has_descriptive_text_and_a_distinct_png(monkeypatch):
    monkeypatch.syspath_prepend(str(_ROOT))
    from sheet_help_content import SHEET_HELP

    assert SHEET_HELP.keys() == SHEET_LABELS.keys()
    thumbnails = set()
    for kind, help_text in SHEET_HELP.items():
        fields = (help_text.purpose, help_text.contents, help_text.image_alt)
        assert all(text.strip() and text != SHEET_LABELS[kind] for text in fields), kind
        assert len(set(fields)) == len(fields), kind
        with Image.open(_PREVIEWS / f"{kind}.png") as image:
            assert image.format == "PNG", kind
            image.load()
            thumb = image.convert("RGB").resize((64, 64))
            assert any(low < high for low, high in thumb.getextrema()), kind
            assert thumb.tobytes() not in thumbnails, kind
            thumbnails.add(thumb.tobytes())


def test_help_supplies_native_form_options_and_keeps_explicit_creation(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(_ROOT))
    monkeypatch.setenv("TEST_SHEET_WORKSPACE", str(tmp_path))
    from sheet_help_content import SHEET_HELP

    app = AppTest.from_string(
        """
import os
from pathlib import Path
from sheet_view import render_sheet_picker

render_sheet_picker(Path(os.environ["TEST_SHEET_WORKSPACE"]), key="sample")
"""
    ).run()
    app.button(key="sheet_add_sample").click().run()
    assert not app.exception and not app.error
    selector = app.selectbox(key="sheet_kind_sample")
    form_id = app.text_input(key="sheet_name_sample").proto.form_id
    assert form_id and selector.proto.form_id == form_id
    assert selector.options == list(SHEET_LABELS.values())
    help_component = next(
        item.proto
        for item in app.get("bidi_component")
        if item.proto.component_name == "plantmv_sheet_help"
    )
    payload = json.loads(help_component.json)
    assert payload["widget"] == selector.key
    assert payload["selected"] == SHEET_LABELS[selector.value]
    assert [item["label"] for item in payload["options"]] == selector.options
    for kind, item in zip(SHEET_LABELS, payload["options"], strict=True):
        description = SHEET_HELP[kind]
        assert item["purpose"] == description.purpose
        assert item["contents"] == description.contents
        assert item["image_alt"] == description.image_alt
        header, data = item["image"].split(",", 1)
        assert header == "data:image/png;base64"
        assert base64.b64decode(data, validate=True) == (_PREVIEWS / f"{kind}.png").read_bytes()

    selector.set_value("scatter")
    app.text_input(key="sheet_name_sample").set_value("Mesures de vapeur")
    assert [sheet.name for sheet in list_sheets(tmp_path)] == ["Feuille principale"]
    next(b for b in app.button if b.label == "Créer la feuille").click().run()
    assert not app.exception and not app.error
    sheet = get_active_sheet(tmp_path)
    assert (sheet.name, sheet.kind) == ("Mesures de vapeur", "scatter")
    assert not app.get("bidi_component")
