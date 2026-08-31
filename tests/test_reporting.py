from __future__ import annotations

from dataclasses import replace
from io import BytesIO

import openpyxl
import pandas as pd
import pytest

from plant_energy_modeler.model_config import ChronologicalSplit
from plant_energy_modeler.pls import PLS_HQ_STATUS
from plant_energy_modeler.reporting import (
    build_report_tables,
    render_html_report,
    render_xlsx_report,
)
from plant_energy_modeler.workbench import (
    load_prepared_table,
    load_saved_candidate,
    run_features_and_filters,
    run_sanitized_walkthrough,
    save_candidate,
)


@pytest.fixture(scope="module")
def report_project(tmp_path_factory: pytest.TempPathFactory):
    return run_sanitized_walkthrough(tmp_path_factory.mktemp("feature004-reports") / "project")


def test_report_tables_cover_required_results_and_warnings(report_project) -> None:
    tables = build_report_tables(report_project.candidate)

    assert len(tables.comparison) == 4
    assert {
        "term",
        "estimate",
        "standard_error",
        "t_statistic",
        "p_value",
        "confidence_interval_lower",
        "confidence_interval_upper",
    }.issubset(tables.ols_coefficients.columns)
    assert {"term", "value", "status"}.issubset(tables.ols_vif.columns)
    assert {"term", "coefficient_original_space", "vip"}.issubset(tables.pls_terms.columns)
    assert "t_statistic" not in tables.pls_terms.columns
    assert tables.pls_status_label == PLS_HQ_STATUS
    assert {item.code for item in tables.warnings}.issuperset({"high_vif", "pls_method_review"})
    assert len(tables.predictions) == len(tables.residuals)
    assert not tables.correlation.empty
    assert not tables.charts.vip.empty
    assert {"component", "term", "x_loading"}.issubset(tables.charts.loadings.columns)
    assert {"component_001", "component_002"}.issubset(tables.charts.scores.columns)


def test_html_report_is_readable_self_contained_and_statistically_honest(report_project) -> None:
    payload = render_html_report(report_project.candidate)
    document = payload.decode("utf-8")

    assert document.startswith("<!doctype html>")
    assert '<meta charset="utf-8">' in document
    assert "<style>" in document
    assert "<svg" in document
    assert "http://" not in document
    assert "https://" not in document
    assert "script src=" not in document
    assert "Configuration effective" in document
    assert "Audit des exclusions" in document
    assert "Comparaison partagée OLS / PLS" in document
    assert "Student-t" in document
    assert "coefficients et VIP" in document
    assert "Mise à l'échelle, constante et métriques PLS" in document
    assert "pls.intercept_original_space" in document
    assert "Standard variable-count candidate" in document
    assert "Chronological validation not declared as reused for tuning" in document
    assert "exemple-assaini-plantmv" in document
    assert PLS_HQ_STATUS in document
    assert "Prédictions" in document
    assert "Résidus" in document
    assert "ne constitue ni une base officielle" in document


def test_xlsx_report_contains_required_sheets_and_no_formulas(report_project) -> None:
    payload = render_xlsx_report(report_project.candidate)
    workbook = openpyxl.load_workbook(BytesIO(payload), read_only=False, data_only=False)
    required = {
        "Summary",
        "Configuration",
        "Dataset_Context",
        "Validation_Context",
        "Quality",
        "Features",
        "Filters",
        "Exclusions",
        "Comparison",
        "OLS_Coefficients",
        "OLS_Statistics",
        "OLS_VIF",
        "OLS_Checks",
        "PLS_Terms",
        "PLS_Scaling",
        "Predictions",
        "Residuals",
        "Model_Rows",
        "PLS_Scores",
        "PLS_Components",
        "Correlation",
        "Warnings",
        "Limitations",
    }

    assert required.issubset(workbook.sheetnames)
    assert workbook["Comparison"].max_row == 5
    assert workbook["Predictions"].max_row == len(report_project.candidate.predictions) + 1
    summary_values = [cell.value for cell in workbook["Summary"]["B"]]
    assert PLS_HQ_STATUS in summary_values
    assert "exemple-assaini-plantmv" in summary_values
    assert "Standard variable-count candidate" in summary_values
    assert "Chronological validation not declared as reused for tuning" in summary_values
    assert workbook["Summary"]["B5"].alignment.wrap_text is True
    assert workbook["Configuration"]["B2"].alignment.wrap_text is True
    for worksheet in workbook.worksheets:
        for row in worksheet.iter_rows():
            assert all(cell.data_type != "f" for cell in row)


def test_html_normalizes_missing_values_and_includes_every_large_table_row(
    report_project,
) -> None:
    tables = build_report_tables(report_project.candidate)
    predictions = pd.concat([tables.predictions] * 6, ignore_index=True).iloc[:501].copy()
    residuals = pd.concat([tables.residuals] * 6, ignore_index=True).iloc[:501].copy()
    model_rows = pd.concat([tables.model_rows] * 6, ignore_index=True).iloc[:501].copy()
    predictions.loc[predictions.index[-1], "split"] = "row-501-sentinel"
    pls_terms = tables.pls_terms.copy()
    pls_terms.loc[0, "vip"] = None
    enlarged = replace(
        tables,
        predictions=predictions,
        residuals=residuals,
        model_rows=model_rows,
        pls_terms=pls_terms,
    )

    document = render_html_report(report_project.candidate, enlarged).decode("utf-8")

    assert "Prédictions — 501 lignes" in document
    assert "Résidus — 501 lignes" in document
    assert "Lignes du modèle — 501 lignes" in document
    assert "row-501-sentinel" in document
    assert ">None<" not in document


def test_saved_candidate_reports_use_candidate_local_immutable_inputs(tmp_path) -> None:
    walkthrough = run_sanitized_walkthrough(tmp_path / "immutable-reports")
    root = walkthrough.layout.root
    candidate_a_id = walkthrough.candidate.candidate_id
    before = build_report_tables(walkthrough.candidate)

    run_features_and_filters(root, [], [], [])
    prepared = load_prepared_table(root)
    cutoff = pd.Timestamp(prepared["period_start_utc"].iloc[80]).to_pydatetime()
    _, candidate_b = save_candidate(
        root,
        run_name="Candidat B après modification",
        target_column="target_energy_mwh",
        model_terms=["production_t_day"],
        split=ChronologicalSplit(kind="cutoff", cutoff_utc=cutoff),
        pls_components=1,
        validation_used_iteratively=False,
    )

    candidate_a = load_saved_candidate(root, candidate_a_id)
    after = build_report_tables(candidate_a)
    html_report = render_html_report(candidate_a).decode("utf-8")
    workbook = openpyxl.load_workbook(
        BytesIO(render_xlsx_report(candidate_a)), read_only=True, data_only=True
    )

    pd.testing.assert_frame_equal(before.features, after.features)
    pd.testing.assert_frame_equal(before.filters, after.filters)
    pd.testing.assert_frame_equal(before.correlation, after.correlation)
    assert "production_x_temperature" in html_report
    feature_values = [cell.value for row in workbook["Features"].iter_rows() for cell in row]
    filter_values = [cell.value for row in workbook["Filters"].iter_rows() for cell in row]
    assert "production_x_temperature" in feature_values
    assert "target_iqr_flag" in filter_values
    assert build_report_tables(candidate_b).features.empty
