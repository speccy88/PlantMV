# ruff: noqa: E501, RUF001
"""Read-only Feature 004 result views and self-contained report exports."""

from __future__ import annotations

import html
import io
import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC
from typing import Any, Literal

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from pydantic import Field

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import PersistenceError
from plant_energy_modeler.features import flag_reference_rows
from plant_energy_modeler.model_config import ChronologicalSplit
from plant_energy_modeler.modeling import split_reference_issues
from plant_energy_modeler.pls import PLS_HQ_STATUS
from plant_energy_modeler.recipes import FilterOperation, FilterSetRecipe
from plant_energy_modeler.workbench import SavedCandidate

KNOWN_LIMITATIONS_FR = (
    "Le statut d'acceptation Hydro-Québec de la méthode PLS demeure à confirmer.",
    "Le décompte Hydro-Québec des variables composites demeure une décision ouverte.",
    "Une seule séparation chronologique entraînement/validation est offerte en P0.",
    "Les filtres sont choisis par l'ingénieur; ils ne sont pas optimisés automatiquement.",
    "La référence des drapeaux utilise les mesures non manquantes avant les filtres. "
    "Une exclusion selon la cible peut modifier la population évaluée en validation.",
    "Les unités sont des étiquettes et ne font pas l'objet d'une validation dimensionnelle.",
    "Les bandes VIF sont des heuristiques de l'application; le guide ne fixe pas un seuil unique.",
    "Durbin-Watson est présenté pour revue; le guide demande une valeur approximativement égale à 2.",
    "Les artefacts P0 sont lisibles et rejouables, mais ne constituent pas un gel cryptographique.",
    "Aucun calcul de CUSUM, FSU ou d'économies vérifiées n'est inclus dans ce prototype.",
)

CORRELATION_SCOPES = {
    "train": "Entraînement",
    "validation": "Validation",
    "pooled": "Ensemble descriptif (entraînement et validation)",
}
CORRELATION_SHEETS = {
    "train": "Correlation",
    "validation": "Correlation_Validation",
    "pooled": "Correlation_Ensemble",
}


class WorkbenchWarning(StrictModel):
    code: str = Field(min_length=1)
    level: Literal["info", "warning", "error"]
    title_fr: str = Field(min_length=1)
    message_fr: str = Field(min_length=1)
    provenance: str = Field(min_length=1)


@dataclass(frozen=True)
class ChartFrames:
    prediction_time: pd.DataFrame
    prediction_scatter: pd.DataFrame
    residual_time: pd.DataFrame
    correlation_long: pd.DataFrame
    vip: pd.DataFrame
    loadings: pd.DataFrame
    scores: pd.DataFrame


@dataclass(frozen=True)
class ReportTables:
    configuration: pd.DataFrame
    dataset_context: pd.DataFrame
    validation_context: pd.DataFrame
    quality: pd.DataFrame
    features: pd.DataFrame
    filters: pd.DataFrame
    exclusions: pd.DataFrame
    comparison: pd.DataFrame
    ols_coefficients: pd.DataFrame
    ols_statistics: pd.DataFrame
    ols_vif: pd.DataFrame
    ols_checks: pd.DataFrame
    pls_terms: pd.DataFrame
    pls_scaling: pd.DataFrame
    predictions: pd.DataFrame
    residuals: pd.DataFrame
    model_rows: pd.DataFrame
    pls_scores: pd.DataFrame
    pls_components: pd.DataFrame
    correlation: pd.DataFrame
    warnings: tuple[WorkbenchWarning, ...]
    limitations: tuple[str, ...]
    charts: ChartFrames
    ols_status_label: str
    pls_status_label: str
    ols_level: str
    correlations: dict[str, pd.DataFrame]
    correlation_labels: dict[str, str]
    reference_limits: pd.DataFrame
    reference_membership: pd.DataFrame


def screening_status(assessment: object) -> tuple[str, str]:
    """Render the saved screening state without reapplying statistical thresholds."""
    fields = assessment if isinstance(assessment, dict) else {}
    status = fields.get("overall_status")
    checks = fields.get("checks")
    pending = [
        str(item.get("name", "contrôle"))
        for item in (checks if isinstance(checks, list) else [])
        if isinstance(item, dict) and item.get("status") in ("manual_review", "not_evaluated")
    ]
    failed = any(
        isinstance(item, dict) and item.get("status") == "failed"
        for item in (checks if isinstance(checks, list) else [])
    )
    if status == "failed" or failed:
        level, summary = "error", "Au moins un critère OLS a échoué."
    elif status == "passed":
        level = "warning" if pending else "success"
        summary = "Les critères quantitatifs OLS évalués sont satisfaits."
    elif status == "manual_review":
        level, summary = "warning", "Les critères OLS exigent une revue manuelle."
    else:
        level, summary = "info", "Le bilan OLS est incomplet ou indisponible."
    if pending:
        summary += " Contrôles en attente de revue ou non évalués — " + ", ".join(pending) + "."
    return level, summary + " La validité complète selon Hydro-Québec reste à confirmer."


def _reference_tables(
    candidate: SavedCandidate,
    filter_recipe: dict[str, Any],
    model_recipe: dict[str, Any],
    feature_recipe: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, tuple[WorkbenchWarning, ...]]:
    """Show frozen limits and recover their UTC identifiers from candidate-local inputs."""
    if not filter_recipe.get("flags"):
        return pd.DataFrame(), pd.DataFrame(), ()
    filters = FilterSetRecipe.model_validate(filter_recipe)
    split = ChronologicalSplit.model_validate(model_recipe["split"])
    issues = split_reference_issues(filters, split)
    warnings: tuple[WorkbenchWarning, ...] = ()
    if issues:
        warnings = (
            WorkbenchWarning(
                code="unprotected_exclusion",
                level="warning",
                title_fr="Référence d’exclusion hors entraînement",
                message_fr=" ".join(issues)
                + " Le candidat historique est affiché sans réajustement.",
                provenance="Référence enregistrée et séparation chronologique",
            ),
        )
    used = {
        f.flag_name
        for f in filters.filters
        if f.active and f.operation == FilterOperation.EXCLUDE_FLAGGED
    }
    inputs = candidate.report_inputs
    aggregation = inputs.project.get("aggregation", {})
    units = {
        row["column"]: row.get("unit_label")
        for row in aggregation.get("process_aggregations", aggregation.get("process_columns", []))
        if isinstance(row, dict) and "column" in row
    }
    units.update(
        {item["name"]: item.get("unit_label") for item in feature_recipe.get("features", [])}
    )
    units["target_energy_mwh"] = "MWh"
    audits = {
        item["name"]: item
        for item in inputs.filter_manifest.get("result", {}).get("outlier_flag_audits", [])
    }
    membership = inputs.prepared_features[["period_start_utc"]].copy()
    rows = []
    for flag in filters.ordered_flags():
        if not flag.active:
            continue
        audit = audits.get(flag.name, {})
        ref = flag_reference_rows(inputs.prepared_features, flag)
        if int(ref.sum()) != audit.get("reference_nonmissing_count"):
            raise PersistenceError(f"Référence incohérente pour le drapeau {flag.name}.")
        membership[f"ref · {flag.name}"] = ref
        rows.append(
            {
                "Drapeau": flag.name,
                "Rôle": "Exclusion" if flag.name in used else "Aperçu",
                "Variable": flag.column,
                "Unité": units.get(flag.column) or "Non précisée",
                "Méthode": flag.method.value,
                "Côté": flag.tail.value,
                "Début inclus UTC": flag.reference.start_utc.astimezone(UTC).isoformat()
                if flag.reference.start_utc
                else "Sans borne",
                "Fin exclue UTC": flag.reference.end_utc.astimezone(UTC).isoformat()
                if flag.reference.end_utc
                else "Sans borne",
                "N": int(ref.sum()),
                "Borne basse": audit["thresholds"]["lower"],
                "Borne haute": audit["thresholds"]["upper"],
            }
        )
    return pd.DataFrame(rows), membership if rows else pd.DataFrame(), warnings


def _flatten(prefix: str, value: object, rows: list[dict[str, str]]) -> None:
    if isinstance(value, dict):
        for key in sorted(value):
            child = f"{prefix}.{key}" if prefix else str(key)
            _flatten(child, value[key], rows)
        return
    if isinstance(value, list):
        rows.append(
            {
                "setting": prefix,
                "value": json.dumps(value, ensure_ascii=False, sort_keys=True, default=str),
            }
        )
        return
    rows.append({"setting": prefix, "value": "" if value is None else str(value)})


def _flatten_frame(sections: dict[str, object]) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for section, value in sections.items():
        _flatten(section, value, rows)
    return pd.DataFrame(rows, columns=["setting", "value"])


def _record_frame(records: object) -> pd.DataFrame:
    if not isinstance(records, list) or not records:
        return pd.DataFrame()
    normalized: list[dict[str, object]] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        normalized.append(
            {
                key: (
                    json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
                    if isinstance(value, dict | list)
                    else value
                )
                for key, value in record.items()
            }
        )
    return pd.DataFrame(normalized)


def collect_workbench_warnings(
    quality: dict[str, Any], manifest: dict[str, Any]
) -> tuple[WorkbenchWarning, ...]:
    """Centralize visible warnings without recreating statistical tests in the UI."""

    warnings: list[WorkbenchWarning] = []
    incomplete = int(quality.get("incomplete_periods_before_drop", 0) or 0)
    if incomplete:
        warnings.append(
            WorkbenchWarning(
                code="incomplete_coverage",
                level="warning",
                title_fr="Couverture incomplète",
                message_fr=(
                    f"{incomplete} période(s) sont sous le seuil de couverture configuré; "
                    "vérifiez-les avant d'interpréter le modèle."
                ),
                provenance="Feature 001 quality summary",
            )
        )
    recipe = manifest.get("recipe", {})
    model_terms = recipe.get("model_terms", []) if isinstance(recipe, dict) else []
    if isinstance(model_terms, list) and len(model_terms) > 5:
        warnings.append(
            WorkbenchWarning(
                code="nonstandard_term_count",
                level="warning",
                title_fr="Candidat non standard (>5 termes)",
                message_fr=(
                    f"Le candidat contient {len(model_terms)} termes. La limite standard du guide "
                    "est de cinq variables pertinentes."
                ),
                provenance="Hydro-Québec guide requirement",
            )
        )
    validation = manifest.get("validation_context", {})
    if isinstance(validation, dict) and validation.get("used_iteratively_for_selection") is True:
        warnings.append(
            WorkbenchWarning(
                code="validation_reuse",
                level="warning",
                title_fr="Validation de développement réutilisée",
                message_fr="Development validation used for tuning",
                provenance="Prototype statistical contract",
            )
        )
    results = manifest.get("results", {})
    ols = results.get("ols", {}) if isinstance(results, dict) else {}
    if isinstance(ols, dict):
        infinite = bool(ols.get("maximum_vif_is_infinite", False))
        maximum = ols.get("maximum_vif")
        high = infinite or (isinstance(maximum, int | float) and float(maximum) >= 5.0)
        if high:
            if infinite:
                rendered = "infini"
            elif isinstance(maximum, int | float):
                rendered = f"{float(maximum):.2f}"
            else:  # defensive: high can only be true through the two branches above
                rendered = "indisponible"
            warnings.append(
                WorkbenchWarning(
                    code="high_vif",
                    level="warning",
                    title_fr="Multicolinéarité OLS à revoir",
                    message_fr=(
                        f"Le VIF maximal est {rendered}. Les bandes <5, 5–10 et >10 sont des "
                        "heuristiques de l'application. Comparez avec PLS sans présumer que PLS "
                        "est automatiquement supérieure."
                    ),
                    provenance="Application heuristic; the guide sets no universal VIF threshold",
                )
            )
        statistics = ols.get("fit_statistics", {})
        if isinstance(statistics, dict) and int(statistics.get("training_gap_count", 0) or 0):
            warnings.append(
                WorkbenchWarning(
                    code="training_gaps",
                    level="warning",
                    title_fr="Chronologie d'entraînement avec lacunes",
                    message_fr=str(statistics.get("residual_chronology_note", "")),
                    provenance="Feature 003 OLS chronology audit",
                )
            )
    warnings.append(
        WorkbenchWarning(
            code="pls_method_review",
            level="warning",
            title_fr="Méthode PLS à confirmer",
            message_fr=PLS_HQ_STATUS,
            provenance="Open decisions OD-001 and OD-002",
        )
    )
    return tuple(warnings)


def _correlations(
    candidate: SavedCandidate, model_recipe: dict[str, Any]
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    target = model_recipe.get("target_column")
    terms = model_recipe.get("model_terms")
    if not isinstance(target, str) or not isinstance(terms, list):
        raise PersistenceError("Saved candidate recipe lacks correlation inputs")
    columns = [target, *[str(item) for item in terms]]
    features = candidate.report_inputs.prepared_features.set_index("period_start_utc")
    mask = candidate.model_rows.loc[
        candidate.model_rows["selected_for_model"].astype(bool),
        ["period_start_utc", "split"],
    ]
    if not mask["split"].isin(("train", "validation")).all():
        raise PersistenceError("Une ligne sélectionnée n’a pas de période de modèle.")
    if not features.index.is_unique or not mask["period_start_utc"].is_unique:
        raise PersistenceError("Des identifiants de période dupliqués empêchent le calcul.")
    selected = features.reindex(index=mask["period_start_utc"], columns=columns)
    if not np.isfinite(selected.to_numpy(dtype=float, na_value=np.nan)).all():
        raise PersistenceError("Les valeurs du modèle sauvegardé sont manquantes ou non finies.")
    matrices, labels = {}, {}
    for key, name in CORRELATION_SCOPES.items():
        rows = selected if key == "pooled" else selected.loc[mask["split"].eq(key).to_numpy()]
        matrices[key] = rows.corr(method="pearson")
        labels[key] = f"{name} · n = {len(rows)}"
    return matrices, labels


def _correlation(
    candidate: SavedCandidate, model_recipe: dict[str, Any], scope: str = "train"
) -> pd.DataFrame:
    """Return the training matrix by default. Pooling must be requested explicitly."""
    return _correlations(candidate, model_recipe)[0][scope]


def correlation_long_frame(correlation: pd.DataFrame) -> pd.DataFrame:
    return (
        correlation.rename_axis(index="variable_y", columns="variable_x")
        .stack(future_stack=True)
        .rename("correlation")
        .reset_index()
    )


def _chart_frames(candidate: SavedCandidate, correlation: pd.DataFrame) -> ChartFrames:
    predictions = candidate.predictions.copy(deep=True)
    prediction_time = predictions.melt(
        id_vars=["period_start_utc", "split", "actual"],
        value_vars=["ols_predicted", "pls_predicted"],
        var_name="method",
        value_name="predicted",
    )
    residual_time = candidate.residuals.melt(
        id_vars=["period_start_utc", "split"],
        value_vars=[
            "ols_residual_actual_minus_predicted",
            "pls_residual_actual_minus_predicted",
        ],
        var_name="method",
        value_name="residual_actual_minus_predicted",
    )
    correlation_long = correlation_long_frame(correlation)
    vip = candidate.pls_terms.loc[:, ["term", "vip"]].sort_values(
        "vip", ascending=False, kind="stable"
    )
    loadings = candidate.pls_components.loc[
        :, ["component", "term", "x_loading", "x_weight", "x_rotation", "y_loading"]
    ].copy()
    score_columns = [column for column in candidate.pls_scores if column.startswith("component_")]
    scores = candidate.pls_scores.loc[:, ["period_start_utc", "split", *score_columns]].copy()
    return ChartFrames(
        prediction_time=prediction_time,
        prediction_scatter=predictions.loc[
            :, ["split", "actual", "ols_predicted", "pls_predicted"]
        ].copy(),
        residual_time=residual_time,
        correlation_long=correlation_long,
        vip=vip,
        loadings=loadings,
        scores=scores,
    )


def build_report_tables(candidate: SavedCandidate) -> ReportTables:
    """Build the one saved-artifact view shared by Streamlit, HTML, and XLSX."""

    project = candidate.report_inputs.project
    quality = candidate.report_inputs.quality
    feature_wrapper = candidate.report_inputs.feature_manifest
    filter_wrapper = candidate.report_inputs.filter_manifest
    feature_recipe = feature_wrapper.get("recipe", {})
    filter_recipe = filter_wrapper.get("recipe", {})
    model_recipe = candidate.manifest.get("recipe", {})
    if not isinstance(feature_recipe, dict):
        raise PersistenceError("Feature report input lacks an embedded recipe")
    if not isinstance(filter_recipe, dict):
        raise PersistenceError("Filter report input lacks an embedded recipe")
    if not isinstance(model_recipe, dict):
        raise PersistenceError("Model report input lacks an embedded recipe")
    configuration = _flatten_frame(
        {
            "project": project,
            "features": feature_recipe,
            "filters": filter_recipe,
            "model": model_recipe,
        }
    )
    dataset = candidate.manifest.get("dataset", {})
    validation_context_payload = candidate.manifest.get("validation_context", {})
    if not isinstance(dataset, dict) or not isinstance(validation_context_payload, dict):
        raise PersistenceError("Model report input lacks dataset or validation context")
    dataset_context = _flatten_frame({"dataset": dataset})
    validation_context = _flatten_frame({"validation_context": validation_context_payload})
    quality_frame = _flatten_frame({"quality": quality})
    features = _record_frame(feature_recipe.get("features", []))
    flag_records = filter_recipe.get("flags", [])
    filter_records = filter_recipe.get("filters", [])
    filters = pd.concat(
        [
            _record_frame(flag_records).assign(record_type="outlier_flag"),
            _record_frame(filter_records).assign(record_type="filter"),
        ],
        ignore_index=True,
        sort=False,
    )
    filter_result = filter_wrapper.get("result", {})
    exclusions = _record_frame(
        filter_result.get("filter_audits", []) if isinstance(filter_result, dict) else []
    )
    results = candidate.manifest.get("results", {})
    if not isinstance(results, dict):
        raise PersistenceError("Model report input lacks results")
    ols = results.get("ols", {})
    pls = results.get("pls", {})
    if not isinstance(ols, dict) or not isinstance(pls, dict):
        raise PersistenceError("Model report results must contain OLS and PLS objects")
    comparison = _record_frame(results.get("comparison", []))
    ols_coefficients = _record_frame(ols.get("coefficients", []))
    ols_statistics = _flatten_frame(
        {
            "ols.fit_statistics": ols.get("fit_statistics", {}),
            "ols.train_prediction_metrics": ols.get("train_prediction_metrics", {}),
            "ols.validation_prediction_metrics": ols.get("validation_prediction_metrics", {}),
        }
    )
    ols_vif = _record_frame(ols.get("vif", []))
    assessment = ols.get("hq_assessment", {})
    ols_checks = _record_frame(assessment.get("checks", []) if isinstance(assessment, dict) else [])
    pls_scaling = _flatten_frame(
        {
            "pls.algorithm": pls.get("algorithm", {}),
            "pls.intercept_original_space": pls.get("conventional_intercept_original_space"),
            "pls.scaling": pls.get("scaling", {}),
            "pls.train_prediction_metrics": pls.get("train_prediction_metrics", {}),
            "pls.validation_prediction_metrics": pls.get("validation_prediction_metrics", {}),
            "pls.inference_limitation": pls.get("inference_limitation"),
        }
    )
    correlations, labels = _correlations(candidate, model_recipe)
    correlation = correlations["train"]
    limits, membership, reference_warnings = _reference_tables(
        candidate, filter_recipe, model_recipe, feature_recipe
    )
    warnings = collect_workbench_warnings(quality, candidate.manifest) + reference_warnings
    ols_level, ols_label = screening_status(assessment)
    charts = _chart_frames(candidate, correlation)
    return ReportTables(
        configuration=configuration,
        dataset_context=dataset_context,
        validation_context=validation_context,
        quality=quality_frame,
        features=features,
        filters=filters,
        exclusions=exclusions,
        comparison=comparison,
        ols_coefficients=ols_coefficients,
        ols_statistics=ols_statistics,
        ols_vif=ols_vif,
        ols_checks=ols_checks,
        pls_terms=candidate.pls_terms.copy(deep=True),
        pls_scaling=pls_scaling,
        predictions=candidate.predictions.copy(deep=True),
        residuals=candidate.residuals.copy(deep=True),
        model_rows=candidate.model_rows.copy(deep=True),
        pls_scores=candidate.pls_scores.copy(deep=True),
        pls_components=candidate.pls_components.copy(deep=True),
        correlation=correlation,
        correlations=correlations,
        correlation_labels=labels,
        reference_limits=limits,
        reference_membership=membership,
        warnings=warnings,
        limitations=KNOWN_LIMITATIONS_FR,
        charts=charts,
        ols_level=ols_level,
        ols_status_label=ols_label,
        pls_status_label=str(pls.get("method_acceptance_status", PLS_HQ_STATUS)),
    )


def _html_safe_scalar(value: object) -> object:
    if value is None:
        return "—"
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        missing = False
    if isinstance(missing, bool | np.bool_) and bool(missing):
        return "—"
    return value


def _table_html(frame: pd.DataFrame) -> str:
    visible = frame.astype(object).map(_html_safe_scalar)
    return str(
        visible.to_html(index=False, border=0, escape=True, na_rep="—", classes="data-table")
    )


def _export_view(view: ReportTables, translate: Callable[[str], str] | None) -> ReportTables:
    """Translate only presentation fields. Do not translate identifiers, units or source values."""
    if translate is None:
        return view

    def warning_text(item: WorkbenchWarning) -> str:
        if item.code != "unprotected_exclusion":
            return translate(item.message_fr)
        # A historical candidate may have several flags outside training. Translate
        # each saved sentence separately without recomputing the screening decision.
        sentences = re.split(r"(?<=l'entraînement\)\.) ", item.message_fr)
        translated = []
        for sentence in sentences:
            # A user-supplied flag name can itself be a label in the dictionary.
            prefix, separator, condition = sentence.rpartition(" » doit ")
            if separator and prefix.startswith("« "):
                template = translate("« {flag} » doit " + condition)
                translated.append(template.replace("{flag}", prefix[2:], 1))
            else:
                translated.append(translate(sentence))
        return " ".join(translated)

    limits = view.reference_limits.copy()
    for column, labels in {
        "Rôle": ["Aperçu", "Exclusion"],
        "Unité": ["Non précisée"],
        "Début inclus UTC": ["Sans borne"],
        "Fin exclue UTC": ["Sans borne"],
    }.items():
        if column in limits:
            limits[column] = limits[column].replace({key: translate(key) for key in labels})
    return replace(
        view,
        reference_limits=limits.rename(columns=translate),
        ols_status_label=translate(view.ols_status_label),
        pls_status_label=translate(view.pls_status_label),
        limitations=tuple(translate(text) for text in view.limitations),
        correlation_labels={k: translate(v) for k, v in view.correlation_labels.items()},
        warnings=tuple(
            item.model_copy(
                update={
                    "title_fr": translate(item.title_fr),
                    "message_fr": warning_text(item),
                    "provenance": translate(item.provenance),
                }
            )
            for item in view.warnings
        ),
    )


def _svg_chart(
    frame: pd.DataFrame,
    columns: list[str],
    *,
    title: str,
    width: int = 900,
    height: int = 260,
    translate: Callable[[str], str] | None = None,
) -> str:
    """Render compact dependency-free inline SVG polylines for the HTML handoff."""

    if translate is not None:
        title = translate(title)
    numeric = frame.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    finite_values = numeric.to_numpy(dtype=float)
    finite = finite_values[np.isfinite(finite_values)]
    if finite.size == 0 or len(frame) < 2:
        message = f"Aucune donnée traçable pour {title}."
        if translate is not None:
            message = translate(message)
        return f"<p>{html.escape(message)}</p>"
    lower = float(np.min(finite))
    upper = float(np.max(finite))
    span = upper - lower if upper > lower else 1.0
    left, top, right, bottom = 48.0, 24.0, float(width - 16), float(height - 34)
    plot_width = right - left
    plot_height = bottom - top
    colors = ["#0b6e75", "#e07a5f", "#3d5a80", "#8e6c88"]
    paths: list[str] = []
    legend: list[str] = []
    for index, column in enumerate(columns):
        points: list[str] = []
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        for position, value in enumerate(values):
            if not math.isfinite(value):
                continue
            x = left + plot_width * position / max(1, len(values) - 1)
            y = bottom - plot_height * (value - lower) / span
            points.append(f"{x:.2f},{y:.2f}")
        color = colors[index % len(colors)]
        if points:
            paths.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="1.7" '
                f'points="{" ".join(points)}" />'
            )
        legend.append(f'<span><i style="background:{color}"></i>{html.escape(column)}</span>')
    return (
        f"<figure><figcaption>{html.escape(title)}</figcaption>"
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">'
        f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#789" />'
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#789" />'
        + "".join(paths)
        + "</svg><div class="
        + '"legend">'
        + "".join(legend)
        + "</div></figure>"
    )


def render_html_report(
    candidate: SavedCandidate,
    tables: ReportTables | None = None,
    *,
    translate: Callable[[str], str] | None = None,
) -> bytes:
    """Return one UTF-8 HTML file with inline CSS/SVG and no external dependencies."""

    view = _export_view(tables or build_report_tables(candidate), translate)

    def label(source: str) -> str:
        return html.escape(translate(source), quote=False) if translate is not None else source

    warnings_html = "".join(
        f'<li class="{item.level}"><strong>{html.escape(item.title_fr)}</strong> — '
        f"{html.escape(item.message_fr)} <small>{html.escape(item.provenance)}</small></li>"
        for item in view.warnings
    )
    limitations_html = "".join(f"<li>{html.escape(item)}</li>" for item in view.limitations)
    correlation_html = "".join(
        f"<h3>{html.escape(view.correlation_labels[key])}</h3>"
        f'<div class="table-wrap">{_table_html(matrix.reset_index())}</div>'
        for key, matrix in view.correlations.items()
    )
    references_html = ""
    if not view.reference_limits.empty:
        references_html = (
            f"<h3>{label('Références des drapeaux avant filtrage')}</h3>"
            f'<div class="table-wrap">{_table_html(view.reference_limits)}</div>'
            f"<details><summary>{label('Périodes utilisées pour calculer chaque seuil')}</summary>"
            f'<div class="table-wrap">{_table_html(view.reference_membership)}</div></details>'
        )
    prediction_chart = _svg_chart(
        view.predictions,
        ["actual", "ols_predicted", "pls_predicted"],
        title="Réel et prédit — ordre chronologique partagé",
        translate=translate,
    )
    residual_chart = _svg_chart(
        view.residuals,
        ["ols_residual_actual_minus_predicted", "pls_residual_actual_minus_predicted"],
        title="Résidus (réel − prédit) — ordre chronologique partagé",
        translate=translate,
    )
    configured_project_name = str(
        candidate.report_inputs.project.get("project_name", candidate.project_root.name)
    )
    language = "en" if translate is not None else "fr"
    document = f"""<!doctype html>
<html lang="{language}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PlantMV — {html.escape(candidate.run_name)}</title>
<style>
:root {{ --ink:#16313a; --muted:#5f747c; --teal:#0b6e75; --paper:#f7faf9; --line:#d6e2df; }}
* {{ box-sizing:border-box; }} body {{ margin:0; background:var(--paper); color:var(--ink);
font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; }} main {{ max-width:1180px;
margin:0 auto; padding:28px; }} header {{ background:linear-gradient(135deg,#0b525b,#143642);
color:white; padding:28px; border-radius:16px; }} h1 {{ margin:0 0 6px; }} h2 {{ margin-top:32px;
border-bottom:2px solid var(--teal); padding-bottom:6px; }} h3 {{ margin-top:24px; }}
.status {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; margin:18px 0; }}
.card {{ background:white; border:1px solid var(--line); border-radius:10px; padding:14px; }}
.card.error {{ border-left:5px solid #9b2226; }} .card.warning {{ border-left:5px solid #b47400; }}
.card.success {{ border-left:5px solid #0b6e75; }} .card.info {{ border-left:5px solid #23669a; }}
.data-table {{ width:100%; border-collapse:collapse; background:white; font-size:12px; }}
.data-table th,.data-table td {{ border:1px solid var(--line); padding:6px; text-align:left;
vertical-align:top; }} .data-table th {{ background:#dcefed; position:sticky; top:0; }}
.table-wrap {{ overflow:auto; max-height:520px; border-radius:8px; }} li.warning {{ color:#7a4b00; }}
li.error {{ color:#9b2226; }} small {{ color:var(--muted); display:block; }} figure {{ background:white;
border:1px solid var(--line); border-radius:10px; padding:10px; overflow:auto; }} svg {{ width:100%; }}
figcaption {{ font-weight:700; }} .legend span {{ margin-right:18px; }} .legend i {{ display:inline-block;
width:12px; height:3px; margin-right:5px; vertical-align:middle; }} footer {{ color:var(--muted);
margin-top:36px; }}
</style>
</head>
<body><main>
<header><h1>{label("PlantMV — rapport de candidat")}</h1><p>{label("Projet :")} {html.escape(configured_project_name)} ·
{label("Dossier :")} {html.escape(candidate.project_root.name)} · {label("Candidat :")} {html.escape(candidate.run_name)} ·
{label("ID :")} {html.escape(candidate.candidate_id)}</p></header>
<section class="status"><div class="card {view.ols_level}"><strong>OLS</strong><br>{html.escape(view.ols_status_label)}</div>
<div class="card warning"><strong>PLS</strong><br>{html.escape(view.pls_status_label)}</div></section>
<h2>{label("Avertissements et limites")}</h2><ul>{warnings_html}</ul><h3>{label("Limites connues")}</h3><ul>{limitations_html}</ul>
<h2>{label("Comparaison partagée OLS / PLS")}</h2><div class="table-wrap">{_table_html(view.comparison)}</div>
{prediction_chart}{residual_chart}
<h2>{label("Configuration effective")}</h2><div class="table-wrap">{_table_html(view.configuration)}</div>
<h2>{label("Jeu de données partagé et complexité du candidat")}</h2>
<div class="table-wrap">{_table_html(view.dataset_context)}</div>
<h2>{label("Contexte de validation")}</h2><div class="table-wrap">{_table_html(view.validation_context)}</div>
<h2>{label("Qualité des données")}</h2><div class="table-wrap">{_table_html(view.quality)}</div>
<h2>{label("Variables structurées")}</h2><div class="table-wrap">{_table_html(view.features)}</div>
<h2>{label("Drapeaux et filtres")}</h2><div class="table-wrap">{_table_html(view.filters)}</div>
{references_html}
<h3>{label("Audit des exclusions")}</h3><div class="table-wrap">{_table_html(view.exclusions)}</div>
<h2>{label("OLS — inférence conventionnelle Student-t")}</h2><div class="table-wrap">{_table_html(view.ols_coefficients)}</div>
<h3>{label("Statistiques OLS")}</h3><div class="table-wrap">{_table_html(view.ols_statistics)}</div>
<h3>VIF</h3><div class="table-wrap">{_table_html(view.ols_vif)}</div>
<h3>{label("Vérifications orientées guide")}</h3><div class="table-wrap">{_table_html(view.ols_checks)}</div>
<h2>{label("PLS — coefficients et VIP")}</h2><p>{html.escape(view.pls_status_label)}</p>
<div class="table-wrap">{_table_html(view.pls_terms)}</div>
<h3>{label("Mise à l'échelle, constante et métriques PLS")}</h3>
<div class="table-wrap">{_table_html(view.pls_scaling)}</div>
<h3>{label("Composantes, poids et chargements")}</h3><div class="table-wrap">{_table_html(view.pls_components)}</div>
<h3>{label("Scores PLS")}</h3><div class="table-wrap">{_table_html(view.pls_scores)}</div>
<h2>{label(f"Prédictions — {len(view.predictions)} lignes")}</h2><div class="table-wrap">{_table_html(view.predictions)}</div>
<h2>{label(f"Résidus — {len(view.residuals)} lignes")}</h2><div class="table-wrap">{_table_html(view.residuals)}</div>
<h2>{label(f"Lignes du modèle — {len(view.model_rows)} lignes")}</h2><div class="table-wrap">{_table_html(view.model_rows)}</div>
<h2>{label("Corrélations de Pearson par période")}</h2>
<p>{label("Une case vide indique une corrélation indéfinie. La matrice d’ensemble peut masquer un changement de régime.")}</p>
{correlation_html}
<footer>{label("Rapport autonome généré par PlantMV 0.1.0. Ce rapport décrit un candidat de modèle; il ne constitue ni une base officielle ni une déclaration d'économies vérifiées.")}</footer>
</main></body></html>"""
    return document.encode("utf-8")


def _excel_safe_scalar(value: object) -> object:
    if value is None:
        return None
    if isinstance(value, dict | list | tuple):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@")):
        return "'" + value
    if isinstance(value, float | np.floating) and not math.isfinite(float(value)):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _excel_safe_frame(frame: pd.DataFrame) -> pd.DataFrame:
    safe = frame.copy(deep=True)
    safe.columns = [str(_excel_safe_scalar(column)) for column in safe.columns]
    for column in safe.columns:
        if isinstance(safe[column].dtype, pd.DatetimeTZDtype):
            safe[column] = safe[column].map(
                lambda value: None if pd.isna(value) else pd.Timestamp(value).isoformat()
            )
        elif safe[column].dtype == "object" or pd.api.types.is_string_dtype(safe[column].dtype):
            safe[column] = safe[column].map(_excel_safe_scalar)
        elif pd.api.types.is_float_dtype(safe[column].dtype):
            safe[column] = safe[column].map(_excel_safe_scalar)
    return safe


def render_xlsx_report(
    candidate: SavedCandidate,
    tables: ReportTables | None = None,
    *,
    translate: Callable[[str], str] | None = None,
) -> bytes:
    """Return a discussion-ready workbook without formulas or external links."""

    view = _export_view(tables or build_report_tables(candidate), translate)
    configured_project_name = str(
        candidate.report_inputs.project.get("project_name", candidate.project_root.name)
    )
    dataset_payload = candidate.manifest.get("dataset", {})
    lineage_payload = (
        dataset_payload.get("lineage", {}) if isinstance(dataset_payload, dict) else {}
    )
    validation_payload = candidate.manifest.get("validation_context", {})
    complexity_label = (
        lineage_payload.get("candidate_complexity_label", "indisponible")
        if isinstance(lineage_payload, dict)
        else "indisponible"
    )
    validation_label = (
        validation_payload.get("label", "indisponible")
        if isinstance(validation_payload, dict)
        else "indisponible"
    )
    if translate is not None:
        if isinstance(complexity_label, str):
            complexity_label = translate(complexity_label)
        if isinstance(validation_label, str):
            validation_label = translate(validation_label)
    summary = pd.DataFrame(
        [
            {"field": "project_name", "value": configured_project_name},
            {"field": "project_folder", "value": candidate.project_root.name},
            {"field": "project_path", "value": str(candidate.project_root)},
            {"field": "candidate", "value": candidate.run_name},
            {"field": "candidate_id", "value": candidate.candidate_id},
            {"field": "ols_status", "value": view.ols_status_label},
            {"field": "pls_status", "value": view.pls_status_label},
            {"field": "candidate_complexity_label", "value": complexity_label},
            {"field": "validation_context_label", "value": validation_label},
            *[
                {"field": sheet, "value": view.correlation_labels[key]}
                for key, sheet in CORRELATION_SHEETS.items()
            ],
        ]
    )
    warnings = pd.DataFrame([item.model_dump(mode="json") for item in view.warnings])
    limitations = pd.DataFrame({"known_limitation_fr": list(view.limitations)})
    if translate is not None:
        warnings = warnings.rename(columns={"title_fr": "title_en", "message_fr": "message_en"})
        limitations = limitations.rename(columns={"known_limitation_fr": "known_limitation_en"})
    sheets = {
        "Summary": summary,
        "Configuration": view.configuration,
        "Dataset_Context": view.dataset_context,
        "Validation_Context": view.validation_context,
        "Quality": view.quality,
        "Features": view.features,
        "Filters": view.filters,
        "Exclusions": view.exclusions,
        "Comparison": view.comparison,
        "OLS_Coefficients": view.ols_coefficients,
        "OLS_Statistics": view.ols_statistics,
        "OLS_VIF": view.ols_vif,
        "OLS_Checks": view.ols_checks,
        "PLS_Terms": view.pls_terms,
        "PLS_Scaling": view.pls_scaling,
        "Predictions": view.predictions,
        "Residuals": view.residuals,
        "Model_Rows": view.model_rows,
        "PLS_Scores": view.pls_scores,
        "PLS_Components": view.pls_components,
        **{
            sheet: view.correlations[key].reset_index() for key, sheet in CORRELATION_SHEETS.items()
        },
        "Warnings": warnings,
        "Limitations": limitations,
    }
    if not view.reference_limits.empty:
        sheets["Flag_References"] = view.reference_limits
        sheets["Flag_Reference_Rows"] = view.reference_membership
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for sheet_name, frame in sheets.items():
            _excel_safe_frame(frame).to_excel(writer, sheet_name=sheet_name, index=False)
        workbook = writer.book
        header_fill = PatternFill("solid", fgColor="0B6E75")
        wrapped_sheets = {
            "Summary",
            "Configuration",
            "Dataset_Context",
            "Validation_Context",
            "Quality",
            "Features",
            "Filters",
            "Exclusions",
            "OLS_Statistics",
            "PLS_Scaling",
            "Warnings",
            "Limitations",
        }
        for worksheet in workbook.worksheets:
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions
            worksheet.page_setup.orientation = "landscape"
            worksheet.page_setup.fitToWidth = 1
            worksheet.sheet_properties.pageSetUpPr.fitToPage = True
            for cell in worksheet[1]:
                cell.fill = header_fill
                cell.font = Font(color="FFFFFF", bold=True)
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            wrap_body = worksheet.title in wrapped_sheets
            for row in worksheet.iter_rows(min_row=2):
                for cell in row:
                    cell.alignment = Alignment(wrap_text=wrap_body, vertical="top")
                if wrap_body:
                    worksheet.row_dimensions[row[0].row].height = 32
            for column_cells in worksheet.columns:
                width = min(
                    60,
                    max(12, max(len(str(cell.value or "")) for cell in column_cells[:100]) + 2),
                )
                worksheet.column_dimensions[column_cells[0].column_letter].width = width
        summary_sheet = workbook["Summary"]
        fills = {"error": "FCE0E0", "warning": "FFF2CC", "info": "D9EAF7", "success": "D9F2E4"}
        for key_cell, value_cell in summary_sheet.iter_rows(min_row=2, max_col=2):
            if key_cell.value in ("ols_status", "pls_status"):
                level = view.ols_level if key_cell.value == "ols_status" else "warning"
                value_cell.fill = PatternFill("solid", fgColor=fills[level])
                summary_sheet.row_dimensions[value_cell.row].height = 78
        summary_sheet.column_dimensions["A"].width = 24
        summary_sheet.column_dimensions["B"].width = 72
    return output.getvalue()
