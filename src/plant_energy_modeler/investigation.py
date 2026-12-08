# ruff: noqa: RUF001
"""Immutable, self-contained records of observations examined with a fixed PCA model."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from html import escape
from io import BytesIO
from pathlib import Path
from typing import Literal
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from pydantic import AwareDatetime, Field

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.exercise_pca import DiagnosticProjection, ExploratoryPCA
from plant_energy_modeler.pca_thresholds import PcaProtocol
from plant_energy_modeler.workbench import _atomic_write


class Investigation(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    title: str = Field(min_length=1, max_length=150)
    saved_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    source: str
    source_key: str = Field(pattern=r"^[a-f0-9]{64}$")
    preparation_steps: tuple[str, ...]
    model: ExploratoryPCA
    training_scope: str
    training_rows: list[int]
    protocol: PcaProtocol
    examined_rows: list[int] = Field(min_length=1)
    observation_axis: str = "Observation"
    units: dict[str, str] = Field(default_factory=dict)
    descriptions: dict[str, str] = Field(default_factory=dict)
    chart_page: str | None = None
    episode: dict[str, str] = Field(default_factory=dict)
    notes: str = ""
    conclusion: str = ""


def _report(
    record: Investigation, observations: pd.DataFrame, profile: pd.DataFrame, charts: str
) -> str:
    episode_html = (
        "<h2>Épisode examiné</h2>"
        + pd.Series(record.episode, name="Valeur").to_frame().to_html(border=0)
        if record.episode
        else ""
    )
    title = escape(record.title)
    notes = escape(record.notes or "Aucun commentaire.")
    conclusion = escape(record.conclusion or "Aucune conclusion consignée.")
    protocol = record.protocol
    method = (
        f"Percentile empirique {protocol.percentile:g} %"
        if protocol.method == "quantile"
        else "Limites numériques manuelles"
    )
    return f"""<!doctype html>
<html lang="fr"><meta charset="utf-8"><title>{title}</title>
<style>body{{font:16px system-ui;color:#183047;margin:2rem auto;padding:0 1rem;max-width:75rem}}
table{{border-collapse:collapse}}td,th{{border:1px solid #b9c6cf;padding:.35rem}}
section{{overflow-x:auto}}p{{white-space:pre-wrap}}</style>
<h1>{title}</h1><p>{escape(record.saved_at.isoformat())}</p>
<h2>Modèle et observations</h2><p>Source · {escape(record.source)}
Transformations actives · {len(record.preparation_steps)}
Apprentissage · {escape(record.training_scope)} ({record.model.training_rows} lignes complètes)
Composantes retenues · {len(record.model.loadings[0])}
Calibration · {escape(protocol.calibration_scope)} ({len(protocol.calibration_rows)} observations)
Validation · {escape(protocol.validation_scope)} ({len(protocol.validation_rows)} observations)
Méthode de seuil · {method}. T² = {protocol.t2_limit:.8g}, SPE = {protocol.spe_limit:.8g}.
Observations examinées · {len(observations)}. Évaluables · {observations["Évaluable"].sum()}.</p>
<h2>Commentaires et hypothèses</h2><p>{notes}</p>
<h2>Conclusion consignée par l’utilisateur</h2><p>{conclusion}</p>
{episode_html}{charts}<h2>Contributions quadratiques moyennes</h2><section>
{profile.to_html(index=False, na_rep="—", border=0)}</section>
<h2>Observations examinées</h2><p>Le tableau présente les 100 premières lignes.
Le fichier observations.csv contient tous les résultats.</p><section>
{observations.head(100).to_html(index=False, na_rep="—", border=0)}</section></html>"""


def save_investigation(
    root: Path,
    record: Investigation,
    projection: DiagnosticProjection,
    frame: pd.DataFrame,
    axis: pd.Series,
    memberships: dict[int, list[str]],
    charts_html: str,
    *,
    tables: list[str] | None = None,
) -> Path:
    """Write one archive atomically. All tabular results use the displayed (one-based) IDs."""
    rows = pd.Index(record.examined_rows)
    if not rows.is_unique or not rows.isin(frame.index).all():
        raise ConfigurationError("Les observations examinées doivent appartenir à la source.")
    indicators = projection.indicators.reindex(rows)
    scores = projection.scores.reindex(rows)
    valid = indicators.notna().all(axis=1)
    observations = pd.DataFrame(
        {
            "Observation": rows + 1,
            "Repère": axis.reindex(rows),
            "Groupes": [json.dumps(memberships.get(i, []), ensure_ascii=False) for i in rows],
            "Évaluable": valid,
        },
        index=rows,
    ).join([indicators, scores])
    calibration = projection.indicators.reindex(record.protocol.calibration_rows)
    validation = projection.indicators.reindex(record.protocol.validation_rows)
    for name, limit in record.protocol.limits.items():
        reference = calibration[name].dropna().sort_values().to_numpy()
        if len(reference):
            counts = np.searchsorted(reference, indicators[name], side="right")
            observations[f"Rang de calibration {name} (%)"] = pd.Series(
                100 * counts / len(reference), index=rows
            ).where(valid)
        observations[f"{name} / limite"] = indicators[name] / limit if limit > 0 else np.nan
    means = pd.DataFrame(
        {
            "T² moyen attribué": projection.t2_contributions.reindex(rows).mean(),
            "SPE moyen attribué": projection.spe_contributions.reindex(rows).mean(),
        }
    )
    profile = means.rename_axis("Variable").reset_index()
    variables = record.model.variables
    measured = frame.loc[rows, variables].apply(pd.to_numeric, errors="coerce")
    reconstructed = measured - projection.standardized_residuals.reindex(rows) * record.model.scale
    datasets = {
        "mesures": frame.loc[rows, variables],
        "reconstructions": pd.DataFrame(reconstructed, index=rows, columns=variables),
        "ecarts-centres-reduits": projection.standardized.reindex(rows),
        "contributions-spe": projection.spe_contributions.reindex(rows),
        "contributions-t2": projection.t2_contributions.reindex(rows),
    }
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        archive.writestr("investigation.json", record.model_dump_json(indent=2))
        if tables:
            charts_html += (
                f"<p>Les {len(tables)} tableaux de la vue sont disponibles en CSV "
                "dans le dossier tableaux de l’archive.</p>"
            )
            for number, csv in enumerate(tables, 1):
                archive.writestr(f"tableaux/vue-{number:02d}.csv", csv.encode("utf-8-sig"))
        archive.writestr("rapport.html", _report(record, observations, profile, charts_html))
        for name, table in [("observations", observations), ("profil", profile)]:
            archive.writestr(f"{name}.csv", table.to_csv(index=False).encode("utf-8-sig"))
        for name, sample in [("calibration", calibration), ("validation", validation)]:
            cohort = sample.copy()
            cohort["Évaluable"] = cohort.notna().all(axis=1)
            cohort.index = cohort.index + 1
            archive.writestr(
                f"{name}.csv", cohort.to_csv(index_label="Observation").encode("utf-8-sig")
            )
        for name, table in datasets.items():
            content = table.set_axis(rows + 1).to_csv(index_label="Observation")
            archive.writestr(f"{name}.csv", content.encode("utf-8-sig"))
    directory = root / "exploration" / "investigations"
    path = directory / f"{uuid4().hex}.zip"
    _atomic_write(path, output.getvalue())
    return path
