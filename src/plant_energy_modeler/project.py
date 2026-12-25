"""Deterministic Feature 001-003 orchestration and file-based persistence."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import tempfile
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import pandas as pd

from plant_energy_modeler.aggregation import AggregatedDataset, aggregate_intervals
from plant_energy_modeler.config import PreparationRecipe
from plant_energy_modeler.energy import TargetIntervals, build_target_intervals
from plant_energy_modeler.errors import ModelingError, PersistenceError
from plant_energy_modeler.features import (
    FeatureAudit,
    FeatureExecutionResult,
    OutlierFlagAudit,
    apply_feature_recipe,
    apply_outlier_flags,
)
from plant_energy_modeler.filters import FilterAudit, apply_filter_recipe
from plant_energy_modeler.ingestion import LoadedSource, load_source
from plant_energy_modeler.metrics import (
    ComparisonRow,
    ModelMethod,
    ModelPeriod,
    comparison_row,
)
from plant_energy_modeler.model_config import ModelRunRecipe, load_model_recipe
from plant_energy_modeler.modeling import (
    SharedModelDataset,
    build_lineage,
    build_shared_model_dataset,
    model_dataset_manifest,
    split_reference_issues,
)
from plant_energy_modeler.ols import OLSFit, fit_ols
from plant_energy_modeler.pls import PLSFit, fit_pls
from plant_energy_modeler.quality import QualitySummary, build_quality_summary
from plant_energy_modeler.recipes import (
    FeatureSetRecipe,
    FilterSetRecipe,
    load_feature_recipe,
    load_filter_recipe,
)
from plant_energy_modeler.timebase import NormalizedSource, normalize_source

PREPARED_FILENAME = "prepared_data.parquet"
QUALITY_FILENAME = "quality_summary.json"
MANIFEST_FILENAME = "preparation_manifest.json"
FEATURE_RECIPE_FILENAME = "feature_recipe.json"
FILTER_RECIPE_FILENAME = "filter_recipe.json"
PREPARED_FEATURES_FILENAME = "prepared_features.parquet"
INCLUDED_ROWS_FILENAME = "included_rows.parquet"
MODEL_RUN_FILENAME = "model_run.json"
MODEL_ROWS_FILENAME = "model_rows.parquet"
PREDICTIONS_FILENAME = "predictions.parquet"
RESIDUALS_FILENAME = "residuals.parquet"
PLS_TERMS_FILENAME = "pls_terms.parquet"
PLS_SCORES_FILENAME = "pls_scores.parquet"
PLS_COMPONENTS_FILENAME = "pls_components.parquet"


@dataclass(frozen=True)
class PreparationArtifacts:
    output_directory: Path
    prepared_data: Path
    quality_summary: Path
    preparation_manifest: Path


@dataclass(frozen=True)
class PreparationRun:
    recipe: PreparationRecipe
    prepared: pd.DataFrame
    quality: QualitySummary
    manifest: dict[str, Any]
    artifacts: PreparationArtifacts | None


@dataclass(frozen=True)
class FeaturePipelineArtifacts:
    output_directory: Path
    feature_recipe: Path
    filter_recipe: Path
    prepared_features: Path
    included_rows: Path


@dataclass(frozen=True)
class FeaturePipelineRun:
    feature_recipe: FeatureSetRecipe
    filter_recipe: FilterSetRecipe
    prepared_features: pd.DataFrame
    included_rows: pd.DataFrame
    feature_manifest: dict[str, Any]
    filter_manifest: dict[str, Any]
    artifacts: FeaturePipelineArtifacts | None


@dataclass(frozen=True)
class ModelPipelineArtifacts:
    output_directory: Path
    model_run: Path
    model_rows: Path
    predictions: Path
    residuals: Path
    pls_terms: Path
    pls_scores: Path
    pls_components: Path


@dataclass(frozen=True)
class ModelPipelineRun:
    recipe: ModelRunRecipe
    dataset: SharedModelDataset
    ols: OLSFit
    pls: PLSFit
    comparison: list[ComparisonRow]
    predictions: pd.DataFrame
    residuals: pd.DataFrame
    manifest: dict[str, Any]
    artifacts: ModelPipelineArtifacts | None


def source_fingerprint(path: Path) -> dict[str, Any]:
    """Return portable source metadata and a streaming SHA-256 digest."""

    try:
        stat = path.stat()
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise PersistenceError(f"Could not fingerprint source {path}: {exc}") from exc
    return {
        "path": str(path),
        "size_bytes": stat.st_size,
        "modified_time_ns": stat.st_mtime_ns,
        "sha256": digest.hexdigest(),
    }


def _package_version(distribution: str) -> str:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return "not-installed"


def library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "plant_energy_modeler": _package_version("plant-energy-modeler"),
        "pandas": _package_version("pandas"),
        "numpy": _package_version("numpy"),
        "pydantic": _package_version("pydantic"),
        "pyarrow": _package_version("pyarrow"),
        "openpyxl": _package_version("openpyxl"),
        "scipy": _package_version("scipy"),
        "scikit-learn": _package_version("scikit-learn"),
        "statsmodels": _package_version("statsmodels"),
    }


def _optional_float(value: float) -> float | None:
    return None if pd.isna(value) else float(value)


def _time_range(frame: pd.DataFrame, column: str) -> dict[str, str | None]:
    if frame.empty:
        return {"minimum": None, "maximum": None}
    return {
        "minimum": frame[column].min().isoformat(),
        "maximum": frame[column].max().isoformat(),
    }


def build_manifest(
    recipe: PreparationRecipe,
    loaded: LoadedSource,
    normalized: NormalizedSource,
    intervals: TargetIntervals,
    aggregated: AggregatedDataset,
    quality: QualitySummary,
) -> dict[str, Any]:
    """Build a complete effective-settings manifest without hidden UI state."""

    prepared = aggregated.frame
    integration_methods = sorted(set(intervals.frame["integration_kind"].astype(str)))
    return {
        "schema_version": recipe.schema_version,
        "manifest_kind": "prepared_dataset",
        "project_name": recipe.project_name,
        "recipe": recipe.model_dump(mode="json"),
        "source": source_fingerprint(recipe.data.path),
        "row_counts": {
            "source": loaded.stats.source_rows,
            "parsed_after_timestamp_and_duplicates": normalized.stats.parsed_rows,
            "constructed_intervals": intervals.stats.constructed_intervals,
            "output": aggregated.stats.output_periods,
        },
        "canonical_columns": list(prepared.columns),
        "output": {
            "prepared_data": PREPARED_FILENAME,
            "quality_summary": QUALITY_FILENAME,
            "row_count": len(prepared),
        },
        "target_semantics": {
            "quantity_kind": recipe.target.quantity_kind.value,
            "timestamp_role": recipe.target.timestamp_role.value,
            "source_unit": recipe.target.source_unit.value,
            "output_unit": "MWh",
            "integration_methods": integration_methods,
            "edge_policy": recipe.target.last_interval_policy.value,
        },
        "time_ranges": {
            "period_start_utc": _time_range(prepared, "period_start_utc"),
            "period_start_local": _time_range(prepared, "period_start_local"),
        },
        "duration_summary": {
            "valid_hours": aggregated.stats.total_valid_duration_hours,
            "expected_hours": aggregated.stats.total_expected_duration_hours,
            "target_energy_mwh": _optional_float(aggregated.stats.total_target_energy_mwh),
            "incomplete_periods": aggregated.stats.incomplete_periods_before_drop,
        },
        "quality_warning_count": len(quality.warnings),
        "library_versions": library_versions(),
    }


def _json_bytes(payload: dict[str, Any]) -> bytes:
    try:
        return (
            json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise PersistenceError(f"Artifact contains a non-JSON value: {exc}") from exc


def save_artifacts(
    output_directory: Path,
    prepared: pd.DataFrame,
    quality: QualitySummary,
    manifest: dict[str, Any],
) -> PreparationArtifacts:
    """Write exactly three Feature 001 artifacts through staging files."""

    output_directory = output_directory.resolve()
    try:
        output_directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".plantmv-stage-", dir=output_directory.parent
        ) as temporary:
            stage = Path(temporary)
            prepared_stage = stage / PREPARED_FILENAME
            quality_stage = stage / QUALITY_FILENAME
            manifest_stage = stage / MANIFEST_FILENAME
            prepared.to_parquet(prepared_stage, index=False, engine="pyarrow")
            quality_stage.write_bytes(_json_bytes(quality.model_dump(mode="json")))
            manifest_stage.write_bytes(_json_bytes(manifest))
            for staged in (prepared_stage, quality_stage, manifest_stage):
                os.replace(staged, output_directory / staged.name)
    except (OSError, ValueError, ImportError) as exc:
        raise PersistenceError(
            f"Could not write preparation artifacts to {output_directory}: {exc}"
        ) from exc
    return PreparationArtifacts(
        output_directory=output_directory,
        prepared_data=output_directory / PREPARED_FILENAME,
        quality_summary=output_directory / QUALITY_FILENAME,
        preparation_manifest=output_directory / MANIFEST_FILENAME,
    )


def prepare(recipe: PreparationRecipe, output_directory: Path | None = None) -> PreparationRun:
    """Run the deterministic Feature 001 pipeline and optionally persist its artifacts."""

    loaded = load_source(recipe.data, recipe.target)
    normalized = normalize_source(loaded.frame, recipe)
    intervals = build_target_intervals(normalized.frame, recipe)
    aggregated = aggregate_intervals(intervals, recipe)
    coverage = aggregated.frame["coverage_fraction"].astype(float).tolist()
    quality = build_quality_summary(
        recipe,
        loaded.stats,
        normalized.stats,
        intervals.stats,
        aggregated.stats,
        coverage,
    )
    manifest = build_manifest(recipe, loaded, normalized, intervals, aggregated, quality)
    artifacts = (
        save_artifacts(output_directory, aggregated.frame, quality, manifest)
        if output_directory is not None
        else None
    )
    return PreparationRun(
        recipe=recipe,
        prepared=aggregated.frame,
        quality=quality,
        manifest=manifest,
        artifacts=artifacts,
    )


def _model_list(
    items: list[FeatureAudit] | list[OutlierFlagAudit] | list[FilterAudit],
) -> list[Any]:
    return [item.model_dump(mode="json") for item in items]


def _load_prepared_features_input(path: Path) -> pd.DataFrame:
    try:
        return pd.read_parquet(path, engine="pyarrow")
    except (OSError, ValueError, ImportError) as exc:
        raise PersistenceError(f"Could not read Feature 001 prepared data {path}: {exc}") from exc


def _build_feature_manifest(
    recipe: FeatureSetRecipe,
    execution: FeatureExecutionResult,
    flag_audits: list[OutlierFlagAudit],
    warning_payload: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": recipe.schema_version,
        "artifact_kind": "feature_recipe",
        "recipe": recipe.model_dump(mode="json"),
        "result": {
            "input_row_count": len(execution.frame),
            "output_row_count": len(execution.frame),
            "output_file": PREPARED_FEATURES_FILENAME,
            "output_columns": list(execution.frame.columns),
            "feature_audits": _model_list(execution.audits),
            "outlier_flag_audits": _model_list(flag_audits),
            "warnings": warning_payload,
        },
    }


def _build_filter_manifest(
    recipe: FilterSetRecipe,
    flag_audits: list[OutlierFlagAudit],
    filter_audits: list[FilterAudit],
    included_rows: pd.DataFrame,
    warning_payload: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": recipe.schema_version,
        "artifact_kind": "filter_recipe",
        "recipe": recipe.model_dump(mode="json"),
        "result": {
            "input_row_count": len(included_rows),
            "included_row_count": int(included_rows["included"].sum()),
            "excluded_row_count": int((~included_rows["included"]).sum()),
            "output_file": INCLUDED_ROWS_FILENAME,
            "outlier_flag_audits": _model_list(flag_audits),
            "filter_audits": _model_list(filter_audits),
            "warnings": warning_payload,
        },
    }


def save_feature_pipeline_artifacts(
    output_directory: Path,
    prepared_features: pd.DataFrame,
    included_rows: pd.DataFrame,
    feature_manifest: dict[str, Any],
    filter_manifest: dict[str, Any],
) -> FeaturePipelineArtifacts:
    """Stage all four Feature 002 files, then atomically replace each destination file."""

    output_directory = output_directory.resolve()
    try:
        output_directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".plantmv-feature-stage-", dir=output_directory.parent
        ) as temporary:
            stage = Path(temporary)
            feature_json_stage = stage / FEATURE_RECIPE_FILENAME
            filter_json_stage = stage / FILTER_RECIPE_FILENAME
            features_stage = stage / PREPARED_FEATURES_FILENAME
            included_stage = stage / INCLUDED_ROWS_FILENAME
            feature_json_stage.write_bytes(_json_bytes(feature_manifest))
            filter_json_stage.write_bytes(_json_bytes(filter_manifest))
            prepared_features.to_parquet(features_stage, index=False, engine="pyarrow")
            included_rows.to_parquet(included_stage, index=False, engine="pyarrow")
            for staged in (
                feature_json_stage,
                filter_json_stage,
                features_stage,
                included_stage,
            ):
                os.replace(staged, output_directory / staged.name)
    except (OSError, ValueError, ImportError) as exc:
        raise PersistenceError(
            f"Could not write feature/filter artifacts to {output_directory}: {exc}"
        ) from exc
    return FeaturePipelineArtifacts(
        output_directory=output_directory,
        feature_recipe=output_directory / FEATURE_RECIPE_FILENAME,
        filter_recipe=output_directory / FILTER_RECIPE_FILENAME,
        prepared_features=output_directory / PREPARED_FEATURES_FILENAME,
        included_rows=output_directory / INCLUDED_ROWS_FILENAME,
    )


def run_feature_pipeline(
    feature_recipe: FeatureSetRecipe,
    filter_recipe: FilterSetRecipe,
    output_directory: Path | None = None,
) -> FeaturePipelineRun:
    """Replay Feature 002 from one Feature 001 prepared Parquet and optional artifact output."""

    if feature_recipe.project_name != filter_recipe.project_name:
        raise PersistenceError(
            "Feature and filter recipes must have the same project_name; "
            f"got {feature_recipe.project_name!r} and {filter_recipe.project_name!r}"
        )
    prepared = _load_prepared_features_input(feature_recipe.prepared_data_path)
    feature_result = apply_feature_recipe(prepared, feature_recipe)
    flag_result = apply_outlier_flags(feature_result.frame, filter_recipe)
    filter_result = apply_filter_recipe(flag_result.frame, filter_recipe)
    warnings = [
        item.model_dump(mode="json") for item in [*feature_result.warnings, *flag_result.warnings]
    ]
    feature_manifest = _build_feature_manifest(
        feature_recipe,
        FeatureExecutionResult(
            frame=flag_result.frame,
            audits=feature_result.audits,
            warnings=feature_result.warnings,
        ),
        flag_result.audits,
        warnings,
    )
    filter_manifest = _build_filter_manifest(
        filter_recipe,
        flag_result.audits,
        filter_result.audits,
        filter_result.included_rows,
        warnings,
    )
    artifacts = (
        save_feature_pipeline_artifacts(
            output_directory,
            flag_result.frame,
            filter_result.included_rows,
            feature_manifest,
            filter_manifest,
        )
        if output_directory is not None
        else None
    )
    return FeaturePipelineRun(
        feature_recipe=feature_recipe,
        filter_recipe=filter_recipe,
        prepared_features=flag_result.frame,
        included_rows=filter_result.included_rows,
        feature_manifest=feature_manifest,
        filter_manifest=filter_manifest,
        artifacts=artifacts,
    )


def _read_model_input_parquet(path: Path, name: str) -> pd.DataFrame:
    try:
        return pd.read_parquet(path, engine="pyarrow")
    except (OSError, ValueError, ImportError) as exc:
        raise PersistenceError(f"Could not read {name} {path}: {exc}") from exc


def _read_json_object(path: Path, name: str) -> dict[str, Any]:
    try:
        payload: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PersistenceError(f"Could not read {name} {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise PersistenceError(f"{name} {path} must contain a JSON object")
    return payload


def _validate_feature_002_inputs(
    recipe: ModelRunRecipe,
    feature_recipe: FeatureSetRecipe,
    filter_recipe: FilterSetRecipe,
    prepared_features: pd.DataFrame,
    included_rows: pd.DataFrame,
) -> None:
    if feature_recipe.project_name != recipe.project_name:
        raise PersistenceError(
            "Model and Feature 002 feature recipes must have the same project_name"
        )
    if filter_recipe.project_name != recipe.project_name:
        raise PersistenceError(
            "Model and Feature 002 filter recipes must have the same project_name"
        )
    feature_wrapper = _read_json_object(recipe.feature_recipe_path, "feature recipe")
    filter_wrapper = _read_json_object(recipe.filter_recipe_path, "filter recipe")
    feature_kind = feature_wrapper.get("artifact_kind")
    if feature_kind != "feature_recipe":
        raise PersistenceError(
            f"Expected feature_recipe artifact, got artifact_kind={feature_kind!r}"
        )
    if feature_wrapper.get("schema_version") != feature_recipe.schema_version:
        raise PersistenceError(
            "Feature recipe wrapper schema_version disagrees with the supported embedded recipe"
        )
    filter_kind = filter_wrapper.get("artifact_kind")
    if filter_kind != "filter_recipe":
        raise PersistenceError(
            f"Expected filter_recipe artifact, got artifact_kind={filter_kind!r}"
        )
    if filter_wrapper.get("schema_version") != filter_recipe.schema_version:
        raise PersistenceError(
            "Filter recipe wrapper schema_version disagrees with the supported embedded recipe"
        )

    feature_result = feature_wrapper.get("result")
    if not isinstance(feature_result, dict):
        raise PersistenceError("Feature 003 requires a saved Feature 002 feature result audit")
    declared_rows = feature_result.get("output_row_count")
    if declared_rows is not None and declared_rows != len(prepared_features):
        raise PersistenceError(
            "Feature recipe output_row_count disagrees with prepared_features; "
            f"declared={declared_rows}, actual={len(prepared_features)}"
        )
    declared_columns = feature_result.get("output_columns")
    if declared_columns is not None and declared_columns != list(prepared_features.columns):
        raise PersistenceError(
            "Feature recipe output_columns disagree with prepared_features columns"
        )
    audits = feature_result.get("feature_audits")
    if not isinstance(audits, list):
        raise PersistenceError("Feature recipe is missing its saved feature lineage audits")
    audit_by_name = {item.get("name"): item for item in audits if isinstance(item, dict)}
    definition_names = {item.name for item in feature_recipe.features}
    if set(audit_by_name) != definition_names or len(audits) != len(definition_names):
        raise PersistenceError(
            "Feature recipe definitions and saved feature lineage audits disagree"
        )
    selected_derived = definition_names.intersection(recipe.model_terms)
    for term in selected_derived:
        expected = build_lineage([term], feature_recipe).terms[0].raw_source_columns
        if audit_by_name[term].get("raw_source_columns") != expected:
            raise PersistenceError(
                f"Saved raw-source lineage for selected feature {term!r} disagrees "
                "with its Feature 002 recipe"
            )
    filter_result = filter_wrapper.get("result")
    if not isinstance(filter_result, dict):
        raise PersistenceError("Feature 003 requires a saved Feature 002 filter result audit")
    declared_rows = filter_result.get("input_row_count")
    if declared_rows is not None and declared_rows != len(included_rows):
        raise PersistenceError(
            "Filter recipe input_row_count disagrees with included_rows; "
            f"declared={declared_rows}, actual={len(included_rows)}"
        )
    if "included" in included_rows.columns:
        declared_included = filter_result.get("included_row_count")
        actual_included = int(included_rows["included"].sum())
        if declared_included is not None and declared_included != actual_included:
            raise PersistenceError(
                "Filter recipe included_row_count disagrees with included_rows; "
                f"declared={declared_included}, actual={actual_included}"
            )

    reproduced = run_feature_pipeline(feature_recipe, filter_recipe)
    if feature_result != reproduced.feature_manifest["result"]:
        raise PersistenceError(
            "Saved Feature 002 feature audits do not reproduce from the embedded feature recipe"
        )
    if filter_result != reproduced.filter_manifest["result"]:
        raise PersistenceError(
            "Saved Feature 002 filter audits do not reproduce from the embedded filter recipe"
        )

    def canonical_by_utc_key(frame: pd.DataFrame, artifact_name: str) -> pd.DataFrame:
        if "period_start_utc" not in frame.columns:
            raise PersistenceError(f"Saved Feature 002 {artifact_name} is missing period_start_utc")
        timestamps = frame["period_start_utc"]
        if not isinstance(timestamps.dtype, pd.DatetimeTZDtype):
            raise PersistenceError(
                f"Saved Feature 002 {artifact_name}.period_start_utc must be timezone-aware UTC"
            )
        if str(timestamps.dtype.tz) != "UTC":
            raise PersistenceError(
                f"Saved Feature 002 {artifact_name}.period_start_utc must use UTC, "
                f"got {timestamps.dtype.tz!s}"
            )
        if timestamps.isna().any() or timestamps.duplicated().any():
            raise PersistenceError(
                f"Saved Feature 002 {artifact_name}.period_start_utc must be complete and unique"
            )
        return frame.sort_values("period_start_utc", kind="stable").reset_index(drop=True)

    try:
        pd.testing.assert_frame_equal(
            canonical_by_utc_key(prepared_features, "prepared_features"),
            canonical_by_utc_key(reproduced.prepared_features, "reproduced prepared_features"),
            check_exact=True,
            check_dtype=True,
        )
        pd.testing.assert_frame_equal(
            canonical_by_utc_key(included_rows, "included_rows"),
            canonical_by_utc_key(reproduced.included_rows, "reproduced included_rows"),
            check_exact=True,
            check_dtype=True,
        )
    except AssertionError as exc:
        raise PersistenceError(
            "Saved Feature 002 Parquet artifacts do not reproduce from their embedded recipes"
        ) from exc


def _build_model_tables(
    dataset: SharedModelDataset, ols: OLSFit, pls: PLSFit
) -> tuple[pd.DataFrame, pd.DataFrame]:
    timestamps = dataset.train_timestamps.append(dataset.validation_timestamps)
    splits = [ModelPeriod.TRAIN.value] * len(dataset.y_train) + [
        ModelPeriod.VALIDATION.value
    ] * len(dataset.y_validation)
    actual = pd.Series([*dataset.y_train.tolist(), *dataset.y_validation.tolist()], dtype="float64")
    ols_predictions = pd.Series(
        [*ols.train_predictions.tolist(), *ols.validation_predictions.tolist()],
        dtype="float64",
    )
    pls_predictions = pd.Series(
        [*pls.train_predictions.tolist(), *pls.validation_predictions.tolist()],
        dtype="float64",
    )
    predictions = pd.DataFrame(
        {
            "observation_index": pd.Series(range(len(timestamps)), dtype="int64"),
            "period_start_utc": timestamps,
            "split": pd.Series(splits, dtype="string"),
            "actual": actual,
            "ols_predicted": ols_predictions,
            "pls_predicted": pls_predictions,
        }
    )
    residuals = pd.DataFrame(
        {
            "observation_index": predictions["observation_index"].copy(),
            "period_start_utc": predictions["period_start_utc"].copy(),
            "split": predictions["split"].copy(),
            "ols_residual_actual_minus_predicted": actual - ols_predictions,
            "pls_residual_actual_minus_predicted": actual - pls_predictions,
        }
    )
    return predictions, residuals


def _comparison_rows(ols: OLSFit, pls: PLSFit) -> list[ComparisonRow]:
    return [
        comparison_row(ModelMethod.OLS, ModelPeriod.TRAIN, ols.summary.train_prediction_metrics),
        comparison_row(
            ModelMethod.OLS,
            ModelPeriod.VALIDATION,
            ols.summary.validation_prediction_metrics,
        ),
        comparison_row(ModelMethod.PLS, ModelPeriod.TRAIN, pls.summary.train_prediction_metrics),
        comparison_row(
            ModelMethod.PLS,
            ModelPeriod.VALIDATION,
            pls.summary.validation_prediction_metrics,
        ),
    ]


def _build_model_manifest(
    recipe: ModelRunRecipe,
    dataset: SharedModelDataset,
    ols: OLSFit,
    pls: PLSFit,
    comparison: list[ComparisonRow],
    predictions: pd.DataFrame,
) -> dict[str, Any]:
    validation_label = (
        "Development validation used for tuning"
        if recipe.validation_used_iteratively
        else "Chronological validation not declared as reused for tuning"
    )
    return {
        "schema_version": recipe.schema_version,
        "artifact_kind": "model_run",
        "project_name": recipe.project_name,
        "created_at": recipe.created_at.isoformat(),
        "application_version": recipe.application_version,
        "recipe": recipe.model_dump(mode="json"),
        "dataset": model_dataset_manifest(dataset),
        "validation_context": {
            "used_iteratively_for_selection": recipe.validation_used_iteratively,
            "label": validation_label,
        },
        "results": {
            "ols": ols.summary.model_dump(mode="json"),
            "pls": pls.summary.model_dump(mode="json"),
            "comparison": [row.model_dump(mode="json") for row in comparison],
            "method_specific_context": {
                "ols_maximum_vif": ols.summary.maximum_vif,
                "ols_maximum_vif_is_infinite": ols.summary.maximum_vif_is_infinite,
                "ols_coefficient_signs": {
                    key: value.value for key, value in ols.summary.coefficient_signs.items()
                },
                "pls_component_count": pls.summary.algorithm.component_count,
                "pls_vip": {item.term: item.vip for item in pls.summary.coefficients},
                "pls_coefficient_signs": {
                    key: value.value for key, value in pls.summary.coefficient_signs.items()
                },
            },
        },
        "artifacts": {
            "model_rows": {"file": MODEL_ROWS_FILENAME, "row_count": len(dataset.row_mask)},
            "predictions": {"file": PREDICTIONS_FILENAME, "row_count": len(predictions)},
            "residuals": {"file": RESIDUALS_FILENAME, "row_count": len(predictions)},
            "pls_terms": {"file": PLS_TERMS_FILENAME, "row_count": len(pls.terms_table)},
            "pls_scores": {"file": PLS_SCORES_FILENAME, "row_count": len(pls.scores_table)},
            "pls_components": {
                "file": PLS_COMPONENTS_FILENAME,
                "row_count": len(pls.components_table),
            },
        },
        "replay_contract": {
            **recipe.replay_tolerance.model_dump(mode="json"),
            "identity_comparison": "exact canonical UTC row identifiers and split labels",
            "numeric_dtype": "float64",
            "scope": [
                "coefficients",
                "intercepts",
                "metrics",
                "predictions",
                "residuals",
                "VIP",
                "scaling_parameters",
                "latent_tables",
            ],
            "input_assumption": "unchanged referenced Feature 002 inputs; no content hash in P0",
        },
        "library_versions": library_versions(),
    }


def save_model_pipeline_artifacts(
    output_directory: Path,
    dataset: SharedModelDataset,
    predictions: pd.DataFrame,
    residuals: pd.DataFrame,
    pls: PLSFit,
    manifest: dict[str, Any],
) -> ModelPipelineArtifacts:
    """Stage Feature 003 files and replace the JSON commit marker last."""

    output_directory = output_directory.resolve()
    try:
        output_directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".plantmv-model-stage-", dir=output_directory.parent
        ) as temporary:
            stage = Path(temporary)
            staged_tables = {
                MODEL_ROWS_FILENAME: dataset.row_mask,
                PREDICTIONS_FILENAME: predictions,
                RESIDUALS_FILENAME: residuals,
                PLS_TERMS_FILENAME: pls.terms_table,
                PLS_SCORES_FILENAME: pls.scores_table,
                PLS_COMPONENTS_FILENAME: pls.components_table,
            }
            for filename, table in staged_tables.items():
                table.to_parquet(stage / filename, index=False, engine="pyarrow")
            manifest_stage = stage / MODEL_RUN_FILENAME
            manifest_stage.write_bytes(_json_bytes(manifest))
            for filename in staged_tables:
                os.replace(stage / filename, output_directory / filename)
            os.replace(manifest_stage, output_directory / MODEL_RUN_FILENAME)
    except (OSError, ValueError, ImportError) as exc:
        raise PersistenceError(
            f"Could not write model artifacts to {output_directory}: {exc}"
        ) from exc
    return ModelPipelineArtifacts(
        output_directory=output_directory,
        model_run=output_directory / MODEL_RUN_FILENAME,
        model_rows=output_directory / MODEL_ROWS_FILENAME,
        predictions=output_directory / PREDICTIONS_FILENAME,
        residuals=output_directory / RESIDUALS_FILENAME,
        pls_terms=output_directory / PLS_TERMS_FILENAME,
        pls_scores=output_directory / PLS_SCORES_FILENAME,
        pls_components=output_directory / PLS_COMPONENTS_FILENAME,
    )


def run_model_pipeline(
    recipe: ModelRunRecipe, output_directory: Path | None = None
) -> ModelPipelineRun:
    """Fit and compare OLS/PLS on one shared Feature 002 dataset and split."""

    return _fit_model_pipeline(recipe, output_directory, legacy_replay=False)


def _fit_model_pipeline(
    recipe: ModelRunRecipe, output_directory: Path | None, *, legacy_replay: bool
) -> ModelPipelineRun:
    recipe = recipe.resolved(Path.cwd())
    feature_recipe = load_feature_recipe(recipe.feature_recipe_path)
    filter_recipe = load_filter_recipe(recipe.filter_recipe_path)
    issues = split_reference_issues(filter_recipe, recipe.split)
    if issues and not legacy_replay:
        raise ModelingError(
            " ".join(issues) + " Corrigez la référence puis appliquez de nouveau les filtres."
        )
    prepared_features = _read_model_input_parquet(
        recipe.prepared_features_path, "prepared feature table"
    )
    included_rows = _read_model_input_parquet(recipe.included_rows_path, "included-row mask")
    _validate_feature_002_inputs(
        recipe,
        feature_recipe,
        filter_recipe,
        prepared_features,
        included_rows,
    )
    dataset = build_shared_model_dataset(prepared_features, included_rows, feature_recipe, recipe)
    ols = fit_ols(dataset)
    pls = fit_pls(dataset)
    comparison = _comparison_rows(ols, pls)
    predictions, residuals = _build_model_tables(dataset, ols, pls)
    manifest = _build_model_manifest(recipe, dataset, ols, pls, comparison, predictions)
    if filter_recipe.flags and not legacy_replay:
        manifest["validation_context"]["exclusion_reference_policy"] = "training_window_v1"
    artifacts = (
        save_model_pipeline_artifacts(
            output_directory, dataset, predictions, residuals, pls, manifest
        )
        if output_directory is not None
        else None
    )
    return ModelPipelineRun(
        recipe=recipe,
        dataset=dataset,
        ols=ols,
        pls=pls,
        comparison=comparison,
        predictions=predictions,
        residuals=residuals,
        manifest=manifest,
        artifacts=artifacts,
    )


def _replay_failure(location: str, detail: str) -> NoReturn:
    raise PersistenceError(f"Model replay parity failed at {location}: {detail}")


def _compare_replay_json(
    expected: object,
    actual: object,
    *,
    location: str,
    relative: float,
    absolute: float,
) -> None:
    """Compare JSON-like values exactly except for declared-tolerance finite floats."""

    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            _replay_failure(location, f"expected object, got {type(actual).__name__}")
        expected_keys = set(expected)
        actual_keys = set(actual)
        if expected_keys != actual_keys:
            _replay_failure(
                location,
                f"object keys differ; missing={sorted(expected_keys - actual_keys)}, "
                f"unexpected={sorted(actual_keys - expected_keys)}",
            )
        for key in sorted(expected_keys):
            _compare_replay_json(
                expected[key],
                actual[key],
                location=f"{location}.{key}",
                relative=relative,
                absolute=absolute,
            )
        return
    if isinstance(expected, list):
        if not isinstance(actual, list):
            _replay_failure(location, f"expected array, got {type(actual).__name__}")
        if len(expected) != len(actual):
            _replay_failure(
                location, f"array length differs; expected={len(expected)}, actual={len(actual)}"
            )
        for index, (expected_item, actual_item) in enumerate(zip(expected, actual, strict=True)):
            _compare_replay_json(
                expected_item,
                actual_item,
                location=f"{location}[{index}]",
                relative=relative,
                absolute=absolute,
            )
        return
    if isinstance(expected, bool) or isinstance(expected, int):
        if type(actual) is not type(expected) or actual != expected:
            _replay_failure(location, f"expected {expected!r}, got {actual!r}")
        return
    if isinstance(expected, float):
        if type(actual) is not float:
            _replay_failure(
                location,
                f"JSON numeric type differs; expected float, got {type(actual).__name__}",
            )
        actual_float = actual
        if not math.isfinite(expected) or not math.isfinite(actual_float):
            _replay_failure(location, "non-finite values are not valid replay evidence")
        difference = abs(actual_float - expected)
        allowed = absolute + relative * abs(expected)
        if difference > allowed:
            _replay_failure(
                location,
                f"numeric value differs; expected={expected!r}, actual={actual_float!r}, "
                f"difference={difference!r}, allowed={allowed!r}, "
                f"rtol={relative}, atol={absolute}",
            )
        return
    if actual != expected:
        _replay_failure(location, f"expected {expected!r}, got {actual!r}")


def _compare_replay_frame(
    expected: pd.DataFrame,
    actual: pd.DataFrame,
    *,
    artifact_name: str,
    relative: float,
    absolute: float,
) -> None:
    """Compare Parquet evidence with exact structure/identity and tolerant float values."""

    if list(expected.columns) != list(actual.columns):
        _replay_failure(
            artifact_name,
            f"columns differ; expected={list(expected.columns)}, actual={list(actual.columns)}",
        )
    if len(expected) != len(actual):
        _replay_failure(
            artifact_name, f"row count differs; expected={len(expected)}, actual={len(actual)}"
        )

    tolerant_float_columns = {
        PREDICTIONS_FILENAME: {"actual", "ols_predicted", "pls_predicted"},
        RESIDUALS_FILENAME: {
            "ols_residual_actual_minus_predicted",
            "pls_residual_actual_minus_predicted",
        },
        PLS_TERMS_FILENAME: {
            "coefficient_original_space",
            "vip",
            "x_center_training",
            "x_scale_sample_std_training",
        },
        PLS_COMPONENTS_FILENAME: {
            "x_weight",
            "x_loading",
            "x_rotation",
            "y_loading",
        },
    }
    for column in expected.columns:
        expected_column = expected[column]
        actual_column = actual[column]
        location = f"{artifact_name}.{column}"
        if expected_column.dtype != actual_column.dtype:
            _replay_failure(
                location,
                f"dtype differs; expected={expected_column.dtype!s}, "
                f"actual={actual_column.dtype!s}",
            )
        if column == "period_start_utc":
            if not isinstance(expected_column.dtype, pd.DatetimeTZDtype):
                _replay_failure(location, "saved row identity must be timezone-aware")
            if str(expected_column.dtype.tz) != "UTC":
                _replay_failure(
                    location,
                    f"saved row identity timezone must be UTC, got {expected_column.dtype.tz!s}",
                )
        tolerant = column in tolerant_float_columns.get(artifact_name, set()) or (
            artifact_name == PLS_SCORES_FILENAME and column.startswith("component_")
        )
        if tolerant:
            if expected_column.dtype != np.dtype("float64"):
                _replay_failure(
                    location,
                    "tolerance is only valid for float64 result columns, "
                    f"got {expected_column.dtype!s}",
                )
            expected_values = expected_column.to_numpy(dtype=np.float64)
            actual_values = actual_column.to_numpy(dtype=np.float64)
            if not np.isfinite(expected_values).all() or not np.isfinite(actual_values).all():
                _replay_failure(location, "non-finite values are not valid replay evidence")
            differences = np.abs(actual_values - expected_values)
            allowed = absolute + relative * np.abs(expected_values)
            if np.any(differences > allowed):
                worst = int(np.argmax(differences - allowed))
                _replay_failure(
                    location,
                    f"values differ at row {worst}; difference={differences[worst]!r}, "
                    f"allowed={allowed[worst]!r}, rtol={relative}, atol={absolute}",
                )
            continue
        if not expected_column.equals(actual_column):
            expected_values = expected_column.astype(object).tolist()
            actual_values = actual_column.astype(object).tolist()
            first_difference = next(
                (
                    index
                    for index, (expected_item, actual_item) in enumerate(
                        zip(expected_values, actual_values, strict=True)
                    )
                    if expected_item != actual_item
                ),
                None,
            )
            _replay_failure(location, f"identity values differ at row {first_difference}")


def _validate_model_replay(
    model_run_path: Path,
    reference_manifest: dict[str, Any],
    replayed: ModelPipelineRun,
) -> None:
    """Validate a refit against all saved Feature 003 results and table artifacts."""

    tolerance = replayed.recipe.replay_tolerance
    _compare_replay_json(
        reference_manifest,
        replayed.manifest,
        location="model_run.json",
        relative=tolerance.relative,
        absolute=tolerance.absolute,
    )
    artifact_tables = {
        "model_rows": replayed.dataset.row_mask,
        "predictions": replayed.predictions,
        "residuals": replayed.residuals,
        "pls_terms": replayed.pls.terms_table,
        "pls_scores": replayed.pls.scores_table,
        "pls_components": replayed.pls.components_table,
    }
    declarations = reference_manifest.get("artifacts")
    if not isinstance(declarations, dict):
        _replay_failure("model_run.json.artifacts", "saved artifact declarations are missing")
    for name, actual_table in artifact_tables.items():
        declaration = declarations.get(name)
        if not isinstance(declaration, dict) or not isinstance(declaration.get("file"), str):
            _replay_failure(f"model_run.json.artifacts.{name}", "saved file declaration is missing")
        artifact_path = model_run_path.parent / declaration["file"]
        expected_table = _read_model_input_parquet(artifact_path, f"saved {name} artifact")
        _compare_replay_frame(
            expected_table,
            actual_table,
            artifact_name=declaration["file"],
            relative=tolerance.relative,
            absolute=tolerance.absolute,
        )


def replay_model_run(path: Path, output_directory: Path | None = None) -> ModelPipelineRun:
    """Refit a saved run, verify parity, and only then optionally persist the replay."""

    path = path.resolve()
    reference_manifest = _read_json_object(path, "saved model run")
    # Only this parity-checked path may reproduce the pre-protection exclusion mask.
    context = reference_manifest.get("validation_context")
    legacy = isinstance(context, dict) and "exclusion_reference_policy" not in context
    replayed = _fit_model_pipeline(load_model_recipe(path), None, legacy_replay=legacy)
    _validate_model_replay(path, reference_manifest, replayed)
    if output_directory is None:
        return replayed
    artifacts = save_model_pipeline_artifacts(
        output_directory,
        replayed.dataset,
        replayed.predictions,
        replayed.residuals,
        replayed.pls,
        replayed.manifest,
    )
    return replace(replayed, artifacts=artifacts)
