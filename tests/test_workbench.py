from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd
import pytest

import plant_energy_modeler.workbench as workbench_module
from plant_energy_modeler.config import CsvOptions, SourceFormat
from plant_energy_modeler.errors import ConfigurationError, PersistenceError
from plant_energy_modeler.ingestion import preview_source
from plant_energy_modeler.model_config import ChronologicalSplit
from plant_energy_modeler.project import replay_model_run
from plant_energy_modeler.recipes import FeatureDefinition
from plant_energy_modeler.workbench import (
    ProjectLayout,
    compare_saved_candidates,
    discover_project,
    load_history,
    load_prepared_table,
    load_saved_candidate,
    run_features_and_filters,
    run_sanitized_walkthrough,
    save_candidate,
    save_source_snapshot,
)


@pytest.fixture(scope="module")
def completed_project(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("feature004-complete") / "sanitized"
    return run_sanitized_walkthrough(root)


def test_preview_source_supports_csv_xlsx_and_parquet(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "timestamp": ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"],
            "target": [4.0, 5.0],
            "process": [10.0, 12.0],
        }
    )
    csv_path = tmp_path / "source.csv"
    xlsx_path = tmp_path / "source.xlsx"
    parquet_path = tmp_path / "source.parquet"
    frame.to_csv(csv_path, index=False, sep=";")
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        frame.to_excel(writer, sheet_name="Mesures", index=False)
        frame.iloc[:1].to_excel(writer, sheet_name="Autre", index=False)
    frame.to_parquet(parquet_path, index=False, engine="pyarrow")

    csv = preview_source(
        csv_path,
        SourceFormat.CSV,
        csv_options=CsvOptions(delimiter=";"),
        row_limit=1,
    )
    xlsx = preview_source(xlsx_path, SourceFormat.XLSX, sheet="Mesures")
    parquet = preview_source(parquet_path, SourceFormat.PARQUET)

    assert csv.columns == ("timestamp", "target", "process")
    assert len(csv.sample) == 1
    assert xlsx.sheet_names == ("Mesures", "Autre")
    assert xlsx.selected_sheet == "Mesures"
    assert parquet.total_row_count == 2
    assert parquet.dtypes["target"].startswith("float")


def test_source_snapshot_is_safe_and_content_addressed(tmp_path: Path) -> None:
    root = tmp_path / "project"
    first = save_source_snapshot(root, "../../mes données.csv", b"a,b\n1,2\n")
    repeated = save_source_snapshot(root, "../../mes données.csv", b"a,b\n1,2\n")

    assert first == repeated
    assert first.parent == ProjectLayout.at(root).source
    assert first.name.startswith("mes-donnees-")
    assert first.read_bytes() == b"a,b\n1,2\n"
    with pytest.raises(ConfigurationError, match="CSV, XLSX ou Parquet"):
        save_source_snapshot(root, "source.txt", b"not accepted")


def test_sanitized_walkthrough_persists_complete_p0_project(completed_project) -> None:
    root = completed_project.layout.root
    state = discover_project(root)
    layout = state.layout

    assert state.preparation_recipe is not None
    assert state.preparation_recipe.schema_version == "0.1"
    assert state.preparation_recipe.application_version == "0.1.0"
    assert state.feature_recipe is not None
    assert state.filter_recipe is not None
    assert len({item.candidate_id for item in state.history}) == 1
    assert {item.method.value for item in state.history} == {"ols", "pls"}
    assert len(state.history) == 2
    assert layout.project_json.is_file()
    assert (layout.prepared / "prepared_data.parquet").is_file()
    assert (layout.features / "prepared_features.parquet").is_file()
    assert (layout.features / "included_rows.parquet").is_file()

    prepared = load_prepared_table(root)
    assert len(prepared) == 109
    assert 23.0 in prepared["expected_duration_hours"].tolist()
    assert int(completed_project.features.included_rows["included"].sum()) == 102
    assert {item.operation.value for item in state.filter_recipe.filters} == {
        "date_range",
        "require_nonmissing",
        "minimum",
        "maximum",
        "production_stop",
        "exclude_flagged",
        "manual_exclusion",
    }
    audits = completed_project.features.filter_manifest["result"]["filter_audits"]
    assert all(item["rows_before"] >= item["rows_after"] for item in audits)
    assert all(item["reason"] for item in audits)
    flag_audit = completed_project.features.feature_manifest["result"]["outlier_flag_audits"][0]
    assert flag_audit["name"] == "target_iqr_flag"
    assert flag_audit["thresholds"]
    assert flag_audit["flagged_row_count"] == len(flag_audit["flagged_timestamps"])
    assert flag_audit["flagged_row_count"] > 0
    assert completed_project.candidate.report_inputs.directory.is_dir()
    assert completed_project.candidate.report_inputs.prepared_features.equals(
        completed_project.features.prepared_features
    )


def test_saved_candidate_load_and_comparison_never_refit(
    completed_project, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = completed_project.layout.root
    candidate_id = completed_project.candidate.candidate_id

    def fail_refit(*args: object, **kwargs: object) -> None:
        raise AssertionError("saved candidate comparison must not refit")

    monkeypatch.setattr(workbench_module, "run_model_pipeline", fail_refit)
    loaded = load_saved_candidate(root, candidate_id)
    comparison = compare_saved_candidates(root, [candidate_id])

    assert loaded.candidate_id == candidate_id
    assert len(loaded.predictions) == len(completed_project.candidate.predictions)
    assert len(comparison) == 4
    assert set(comparison["method"]) == {"ols", "pls"}
    assert set(comparison["period"]) == {"train", "validation"}
    assert set(comparison["split_kind"]) == {"cutoff"}
    assert comparison["split_cutoff_utc"].notna().all()


def test_history_appends_new_paired_candidate_without_rewriting(tmp_path: Path) -> None:
    root = tmp_path / "append-only"
    first = run_sanitized_walkthrough(root)
    before = first.layout.history.read_bytes()
    prepared = load_prepared_table(root)
    cutoff = pd.Timestamp(prepared["period_start_utc"].iloc[82]).to_pydatetime()

    _, second = save_candidate(
        root,
        run_name="Deuxième candidat",
        target_column="target_energy_mwh",
        model_terms=["production_t_day", "ambient_temperature_c"],
        split=ChronologicalSplit.model_validate(
            {"kind": "cutoff", "cutoff_utc": cutoff.isoformat()}
        ),
        pls_components=2,
        validation_used_iteratively=True,
    )
    after = first.layout.history.read_bytes()

    assert after.startswith(before)
    assert len(after) > len(before)
    assert len(load_history(root)) == 4
    assert len(compare_saved_candidates(root)) == 8
    assert second.run_name == "Deuxième candidat"
    with pytest.raises(PersistenceError, match="existe déjà"):
        save_candidate(
            root,
            run_name="Deuxième candidat",
            target_column="target_energy_mwh",
            model_terms=["production_t_day", "ambient_temperature_c"],
            split=ChronologicalSplit.model_validate(
                {"kind": "cutoff", "cutoff_utc": cutoff.isoformat()}
            ),
            pls_components=1,
            validation_used_iteratively=False,
        )


def test_saved_unchanged_candidate_replays_with_declared_tolerance(completed_project) -> None:
    replayed = replay_model_run(completed_project.candidate.directory / "model_run.json")

    assert replayed.manifest["replay_contract"]["relative"] == 1e-9
    assert replayed.manifest["replay_contract"]["absolute"] == 1e-12
    assert len(replayed.predictions) == len(completed_project.candidate.predictions)


def test_reusable_package_has_no_streamlit_import() -> None:
    package = Path(__file__).parents[1] / "src" / "plant_energy_modeler"
    offenders: list[str] = []
    for path in package.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(
                alias.name == "streamlit" for alias in node.names
            ):
                offenders.append(path.name)
            if isinstance(node, ast.ImportFrom) and node.module == "streamlit":
                offenders.append(path.name)
    assert offenders == []


def test_history_is_strict_json_lines(completed_project) -> None:
    lines = completed_project.layout.history.read_text(encoding="utf-8").splitlines()
    payloads = [json.loads(line) for line in lines]

    assert len(lines) == 2
    assert all(item["artifact_kind"] == "candidate_history_entry" for item in payloads)
    assert all(item["schema_version"] == "0.1" for item in payloads)


def test_candidate_rejects_any_feature_derived_from_target(tmp_path: Path) -> None:
    walkthrough = run_sanitized_walkthrough(tmp_path / "target-leakage")
    root = walkthrough.layout.root
    run_features_and_filters(
        root,
        [
            FeatureDefinition(
                name="target_lag_1",
                operation="lag",
                inputs=["target_energy_mwh"],
                unit_label="MWh",
                rationale="Terme volontairement interdit pour le test de fuite.",
                order=0,
                periods=1,
            )
        ],
        [],
        [],
    )
    prepared = load_prepared_table(root)
    cutoff = pd.Timestamp(prepared["period_start_utc"].iloc[80]).to_pydatetime()

    with pytest.raises(ConfigurationError, match="dériver de la cible Y"):
        save_candidate(
            root,
            run_name="Fuite cible interdite",
            target_column="target_energy_mwh",
            model_terms=["target_lag_1"],
            split=ChronologicalSplit(kind="cutoff", cutoff_utc=cutoff),
            pls_components=1,
            validation_used_iteratively=False,
        )
