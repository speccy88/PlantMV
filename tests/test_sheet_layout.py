"""Persistence and layout rules for customized analysis sheets."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from plant_energy_modeler.errors import ConfigurationError, PersistenceError
from plant_energy_modeler.sheet_layout import (
    ScoreStyle,
    SheetBlock,
    SheetLayout,
    load_layout,
    save_layout,
)

CATALOG = {"pca_scores": "Projection des observations (scores)", "data": "Tableau des données"}


def test_legacy_defaults_are_stable_until_an_explicit_save(tmp_path: Path) -> None:
    workspace = tmp_path / "analyse"
    kinds = ["pca_scores", "data"]
    old = SheetLayout.from_defaults("main", kinds, CATALOG)
    assert old == SheetLayout.from_defaults("main", kinds, CATALOG)
    assert load_layout(workspace, "main") is None
    assert not workspace.exists()
    assert save_layout(workspace, "main", old).revision == 1
    assert [block.kind for block in load_layout(workspace, "main").blocks] == kinds


def test_copies_keep_independent_styles_and_source_settings(tmp_path: Path) -> None:
    layout = SheetLayout.from_defaults("main", ["pca_scores"], CATALOG)
    original = layout.blocks[0]
    original.score_styles["file-a"] = ScoreStyle(color_mode="value", color_variable="Température")
    copy = layout.duplicate(0)
    copy.score_styles["file-a"].groups = ["Nuit", ""]
    assert original.score_style("file-a").groups is None
    assert copy.score_style("file-b") == ScoreStyle()
    assert copy.id != original.id and copy.title != original.title
    assert save_layout(tmp_path, "main", layout) == load_layout(tmp_path, "main")
    assert load_layout(tmp_path, "a" * 32) is None
    assert load_layout(tmp_path / "autre", "main") is None


def test_rows_respect_order_visibility_and_two_column_limit() -> None:
    blocks = [SheetBlock(kind="data", title=str(i), beside_previous=True) for i in range(6)]
    blocks[1].enabled = False
    blocks[5].beside_previous = False
    layout = SheetLayout(blocks=blocks)
    assert [[b.title for b in row] for row in layout.rows()] == [["0", "2"], ["3", "4"], ["5"]]
    layout.blocks.reverse()
    assert [[b.title for b in row] for row in layout.rows()] == [["5", "4"], ["3", "2"], ["0"]]
    for block in layout.blocks:
        block.enabled = False
    assert layout.rows() == []


def test_two_editors_cannot_overwrite_another_revision(tmp_path: Path) -> None:
    initial = save_layout(tmp_path, "main", SheetLayout())

    def update(title: str) -> bool:
        edit = initial.model_copy(deep=True)
        edit.blocks.append(SheetBlock(kind="data", title=title))
        try:
            save_layout(tmp_path, "main", edit)
        except PersistenceError as exc:
            assert "modifiée" in str(exc)
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(update, ["Première", "Autre"]))
    assert results.count(True) == 1
    assert load_layout(tmp_path, "main").revision == 2


def test_invalid_or_corrupt_layout_cannot_replace_existing_data(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        save_layout(tmp_path, "../other", SheetLayout())
    good = save_layout(tmp_path, "main", SheetLayout())
    path = tmp_path / "sheets" / "layout-main.json"
    path.write_text('{"schema_version": "2.0"}')
    with pytest.raises(PersistenceError, match="Lecture"):
        save_layout(tmp_path, "main", good)
    assert path.read_text() == '{"schema_version": "2.0"}'


def test_classic_score_color_is_kept_and_hidden_scores_can_be_reconfigured(tmp_path: Path) -> None:
    from streamlit.testing.v1 import AppTest

    script = f"""
from pathlib import Path
from analysis_display import AnalysisDisplay, AnalysisDisplayStore
from plant_energy_modeler.analysis_sheets import get_active_sheet
from sheet_composer import render_sheet_composer

workspace = Path({str(tmp_path)!r})
sheet = get_active_sheet(workspace)
display = AnalysisDisplayStore(
    workspace, "source", observation_key="source", named=False,
    defaults=AnalysisDisplay(pca_color="Puissance")
)
render_sheet_composer(
    workspace, sheet, "source", catalog={CATALOG!r},
    variables=["Débit", "Puissance"], groups=["Nuit"], default_kinds=["pca_scores"],
    sheet_display=display,
)
"""
    app = AppTest.from_string(script).run()

    def widget(widgets, label):
        return next(item for item in widgets if item.label == label)

    def apply():
        widget(app.button, "Appliquer à la feuille").click().run()
        assert not app.exception and not app.error

    assert widget(app.radio, "Coloration").value == "value"
    assert widget(app.selectbox, "Variable de coloration de la projection").value == "Puissance"
    apply()
    assert load_layout(tmp_path, "main").blocks[0].score_style("source") == ScoreStyle(
        color_mode="value", color_variable="Puissance"
    )
    widget(app.checkbox, "Projection des observations (scores)").uncheck()
    apply()
    assert load_layout(tmp_path, "main").rows() == []
    widget(app.checkbox, "Projection des observations (scores)").check()
    widget(app.radio, "Coloration").set_value("group")
    widget(app.checkbox, "Tous les groupes de l'analyse").uncheck()
    widget(app.multiselect, "Groupes à afficher").set_value(["Nuit"])
    apply()
    [[restored]] = load_layout(tmp_path, "main").rows()
    assert restored.score_style("source") == ScoreStyle(color_variable="Puissance", groups=["Nuit"])


def test_every_available_panel_has_one_catalog_section_and_an_explanation() -> None:
    from composed_sheet_view import PANEL_CATALOG
    from sheet_help_content import PANEL_HELP, PANEL_SECTIONS

    classified = [kind for kinds in PANEL_SECTIONS.values() for kind in kinds]
    assert sorted(classified) == sorted(PANEL_CATALOG)
    assert all(PANEL_HELP[kind] != PANEL_CATALOG[kind] for kind in classified)
