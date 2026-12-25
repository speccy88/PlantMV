"""Localising a saved report must preserve its chronology, identifiers and values."""

from dataclasses import replace
from io import BytesIO
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from plant_energy_modeler.reporting import (
    build_report_tables,
    render_html_report,
    render_xlsx_report,
)
from plant_energy_modeler.workbench import SavedCandidate, run_sanitized_walkthrough
from plantmv_ui import english


@pytest.fixture(scope="module")
def candidate(tmp_path_factory: pytest.TempPathFactory) -> SavedCandidate:
    root: Path = tmp_path_factory.mktemp("export-language") / "Review"
    item = run_sanitized_walkthrough(root, english=True).candidate
    return replace(item, run_name="Résultat")


def test_export_language_keeps_user_names_and_saved_status(candidate: SavedCandidate) -> None:
    tables = build_report_tables(candidate)
    initial = render_html_report(candidate, tables)
    limits = tables.reference_limits.copy()
    document = render_html_report(candidate, tables, translate=english).decode()
    assert '<html lang="en">' in document
    assert "Candidate Résultat" in document
    assert "PlantMV — Candidate report" in document
    assert "Warnings and limitations" in document
    assert "Maximum VIF is " in document
    assert "Review OLS multicollinearity" in document
    assert english(tables.ols_status_label) in document
    assert "Checks awaiting review or evaluation" in document
    assert f'class="card {tables.ols_level}"' in document
    assert "Actual and predicted values in shared chronological order" in document
    assert f"Predictions — {len(tables.predictions)} rows" in document
    assert "Training · n = 74" in document
    assert "Combined descriptive sample (training and validation) · n = 102" in document
    assert "Flag references before filtering" in document
    assert "Periods used to calculate each threshold" in document
    assert "Candidat détaillé" not in document
    assert "Drapeau" not in document
    assert "Avertissements et limites" in initial.decode()
    assert render_html_report(candidate, tables) == initial
    pd.testing.assert_frame_equal(limits, tables.reference_limits)


def test_workbook_translation_preserves_measurements_and_identifiers(
    candidate: SavedCandidate,
) -> None:
    tables = build_report_tables(candidate)
    tables.reference_limits.loc[0, "Drapeau"] = "Mesure"
    tables.reference_limits.loc[0, "Variable"] = "Qualité"
    reference = openpyxl.load_workbook(BytesIO(render_xlsx_report(candidate, tables)))
    translated = openpyxl.load_workbook(
        BytesIO(render_xlsx_report(candidate, tables, translate=english))
    )
    assert reference.sheetnames == translated.sheetnames
    for sheet in reference.sheetnames:
        if sheet not in {"Summary", "Limitations", "Warnings", "Flag_References"}:
            assert list(reference[sheet].values) == list(translated[sheet].values)
    summary = dict(translated["Summary"].values)
    assert summary["candidate"] == "Résultat"
    assert summary["candidate_id"] == candidate.candidate_id
    assert summary["ols_status"] == english(tables.ols_status_label)
    assert summary["Correlation"] == "Training · n = 74"
    assert summary["Correlation_Validation"] == "Validation · n = 28"
    assert translated["Warnings"]["C2"].value == english(tables.warnings[0].title_fr)
    assert translated["Limitations"]["A2"].value == english(tables.limitations[0])
    headings, *rows = translated["Flag_References"].values
    flags = dict(zip(headings, rows[0], strict=True))
    assert flags["Flag"] == "Mesure"
    assert flags["Variable"] == "Qualité"
    assert flags["Lower limit"] == reference["Flag_References"]["J2"].value
    assert "Drapeau" in tables.reference_limits


def test_translated_text_is_escaped_in_each_export(candidate: SavedCandidate) -> None:
    def untranslated_or_unsafe(text: str) -> str:
        if text == "Avertissements et limites":
            return "<script>sample</script>"
        if text == "Multicolinéarité OLS à revoir":
            return "=2+2"
        return english(text)

    document = render_html_report(candidate, translate=untranslated_or_unsafe).decode()
    assert "&lt;script&gt;sample&lt;/script&gt;" in document
    assert "<script>" not in document
    workbook = openpyxl.load_workbook(
        BytesIO(render_xlsx_report(candidate, translate=untranslated_or_unsafe))
    )
    warnings = list(workbook["Warnings"].values)
    assert any(row[2] == "'=2+2" for row in warnings)
    assert all(cell.data_type != "f" for row in workbook["Warnings"] for cell in row)


def test_legacy_warnings_keep_supplied_flag_names(candidate: SavedCandidate) -> None:
    tables = build_report_tables(candidate)
    item = tables.warnings[0].model_copy(
        update={
            "code": "unprotected_exclusion",
            "title_fr": "Référence d’exclusion hors entraînement",  # noqa: RUF001
            "message_fr": (
                "« Mesure » doit commencer au plus tôt le 2025-03-01 (début de l'entraînement). "
                "« A. B » doit avoir une fin de référence exclusive au plus tard "
                "le 2025-04-01 (fin de l'entraînement). "
                "Le candidat historique est affiché sans réajustement."
            ),
        }
    )
    translated = render_html_report(
        candidate, replace(tables, warnings=(item,)), translate=english
    ).decode()
    assert "“Mesure” must start on or after 2025-03-01" in translated
    assert "“A. B” requires an exclusive reference end" in translated
    assert "The historical candidate is shown without refitting." in translated
