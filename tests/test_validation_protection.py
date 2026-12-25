"""Regression tests for temporal separation and the saved-candidate report."""

from copy import deepcopy
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import openpyxl
import pandas as pd
import pytest

from plant_energy_modeler.errors import ModelingError
from plant_energy_modeler.model_config import ChronologicalSplit
from plant_energy_modeler.modeling import split_reference_issues
from plant_energy_modeler.project import replay_model_run, run_feature_pipeline, run_model_pipeline
from plant_energy_modeler.recipes import FilterSetRecipe, ReferencePopulation
from plant_energy_modeler.reporting import (
    _correlation,
    build_report_tables,
    render_html_report,
    render_xlsx_report,
    screening_status,
)
from plant_energy_modeler.workbench import run_sanitized_walkthrough


def _recipe(start, end, *, exclude=True):
    return FilterSetRecipe.model_validate(
        {
            "project_name": "test",
            "flags": [
                {
                    "name": "review",
                    "order": 0,
                    "method": "iqr",
                    "column": "target",
                    "rationale": "test",
                    "reference": (
                        {"kind": "date_range", "start_utc": start, "end_utc": end}
                        if start or end
                        else {"kind": "all_nonmissing"}
                    ),
                }
            ],
            "filters": [
                {
                    "name": "reviewed",
                    "order": 0,
                    "operation": "exclude_flagged",
                    "active": exclude,
                    "flag_name": "review",
                    "reason": "test",
                }
            ],
        }
    )


def test_clock_change_and_training_gap():
    t = pd.date_range("2026-11-01", periods=7, freq="h", tz="America/Toronto")
    assert t[1].hour == t[2].hour and t[1].utcoffset() != t[2].utcoffset()
    cutoff = ChronologicalSplit.model_validate({"kind": "cutoff", "cutoff_utc": t[1]})
    assert not split_reference_issues(_recipe(t[0], t[1]), cutoff)
    assert split_reference_issues(_recipe(t[0], t[2]), cutoff)
    split = ChronologicalSplit.model_validate(
        {
            "kind": "explicit_ranges",
            "train_start_utc": t[1],
            "train_end_utc": t[3],
            "validation_start_utc": t[4],
            "validation_end_utc": t[6],
        }
    )
    assert not split_reference_issues(_recipe(t[1], t[3]), split)
    assert split_reference_issues(_recipe(t[0], t[3]), split)
    assert split_reference_issues(_recipe(t[1], t[4]), split)
    assert split_reference_issues(_recipe(None, None), split)
    assert not split_reference_issues(_recipe(None, None, exclude=False), split)


@pytest.mark.parametrize("method", ["iqr", "standard_deviation"])
def test_future_readings_cannot_change_filter_and_training_fits(tmp_path: Path, method: str):
    demo = run_sanitized_walkthrough(tmp_path)
    source = demo.features.feature_recipe
    filters = demo.features.filter_recipe.model_dump(mode="json")
    filters["flags"][0].update(method=method, multiplier=None)
    flags = FilterSetRecipe.model_validate(filters)
    raw = demo.preparation.prepared.copy()
    limits, trains, ols, pls = [], [], [], []
    for replacement in [700.0, 3000.0]:
        raw.loc[raw.index[-5:-1], "target_energy_mwh"] = replacement
        raw.to_parquet(source.prepared_data_path, index=False)
        features = run_feature_pipeline(source, flags, demo.layout.features)
        run = run_model_pipeline(demo.model.recipe)
        limits.append(features.filter_manifest["result"]["outlier_flag_audits"][0]["thresholds"])
        trains.append(run.dataset.row_mask.iloc[:80].copy())
        ols.append(run.ols.summary.coefficients)
        pls.append(run.pls.summary.coefficients)
    assert limits[0] == limits[1]
    pd.testing.assert_frame_equal(*trains)
    assert ols[0] == ols[1] and pls[0] == pls[1]


def test_reject_new_unprotected_exclusions_and_open_historical_candidate(tmp_path: Path):
    demo = run_sanitized_walkthrough(tmp_path)
    assert (
        replay_model_run(demo.candidate.directory / "model_run.json").manifest[
            "validation_context"
        ]["exclusion_reference_policy"]
        == "training_window_v1"
    )
    recipe = demo.features.filter_recipe
    recipe.flags[0].reference = ReferencePopulation()
    saved = run_feature_pipeline(demo.features.feature_recipe, recipe, demo.layout.features)
    with pytest.raises(ModelingError, match="référence"):
        run_model_pipeline(demo.model.recipe)
    # A read-only legacy report may still show its original population with a warning.
    original = demo.candidate
    old = replace(
        original,
        report_inputs=replace(
            original.report_inputs,
            filter_manifest=saved.filter_manifest,
            prepared_features=saved.prepared_features,
        ),
    )
    assert "unprotected_exclusion" in {w.code for w in build_report_tables(old).warnings}
    assert "unprotected_exclusion" not in {w.code for w in build_report_tables(original).warnings}


def test_training_is_default_and_pooling_can_hide_reversal():
    times = pd.date_range("2026-02-01", periods=21, freq="h", tz="UTC")
    x = np.arange(10)
    frame = pd.DataFrame(dict(period_start_utc=times, x=np.r_[x, x, 50], y=np.r_[x, 9 - x, 120]))
    mask = pd.DataFrame(
        dict(
            period_start_utc=times,
            selected_for_model=[True] * 20 + [False],
            split=["train"] * 10 + ["validation"] * 10 + ["not_eligible"],
        )
    )
    candidate = SimpleNamespace(
        report_inputs=SimpleNamespace(prepared_features=frame.iloc[::-1]), model_rows=mask
    )
    recipe = dict(target_column="y", model_terms=["x"])
    for scope, expected in [((), 1), (("validation",), -1), (("pooled",), 0)]:
        assert _correlation(candidate, recipe, *scope).at["x", "y"] == pytest.approx(expected)


def test_exports_use_the_same_failed_status_counts_and_reference_ids(tmp_path: Path):
    demo = run_sanitized_walkthrough(tmp_path)
    manifest = deepcopy(demo.candidate.manifest)
    manifest["results"]["ols"]["hq_assessment"]["overall_status"] = "failed"
    candidate = replace(demo.candidate, manifest=manifest)
    report = build_report_tables(candidate)
    assert report.ols_level == "error"
    assert report.reference_limits.iloc[0]["Unité"] == "MWh"
    ref = report.reference_membership
    assert ref.iloc[:, 1].sum() == report.reference_limits.iloc[0]["N"]
    assert ref.loc[ref.iloc[:, 1], "period_start_utc"].max() < demo.model.recipe.split.cutoff_utc
    html = render_html_report(candidate, report).decode("utf-8")
    book = openpyxl.load_workbook(BytesIO(render_xlsx_report(candidate, report)))
    summary = dict(book["Summary"].values)
    assert 'class="card error"' in html
    assert summary["ols_status"] == report.ols_status_label
    assert report.ols_status_label in html
    assert book["Flag_Reference_Rows"].max_row == len(ref) + 1
    for key, sheet in zip(
        ["train", "validation", "pooled"],
        ["Correlation", "Correlation_Validation", "Correlation_Ensemble"],
        strict=True,
    ):
        assert summary[sheet] in html and summary[sheet] == report.correlation_labels[key]
        data = np.array(list(book[sheet].values)[1:])[:, 1:].astype(float)
        np.testing.assert_allclose(data, report.correlations[key], atol=1e-12)


def test_only_fully_assessed_passes_are_green():
    for status, level in (
        ("failed", "error"),
        ("not_evaluated", "info"),
        ("manual_review", "warning"),
        ("passed", "success"),
        ("other", "info"),
    ):
        assert screening_status({"overall_status": status})[0] == level
    checks = [{"name": "DW", "status": "manual_review"}]
    level, message = screening_status({"overall_status": "passed", "checks": checks})
    assert level == "warning" and "DW" in message
