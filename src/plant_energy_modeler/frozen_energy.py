"""Evaluate frozen mean-power equations on complete local days without fitting coefficients."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, FiniteFloat, model_validator
from scipy.stats import t as student_t  # type: ignore[import-untyped]

from plant_energy_modeler.errors import ConfigurationError


class _Statistics(BaseModel):
    CV_pct: FiniteFloat = Field(ge=0)
    n_effectif: FiniteFloat = Field(gt=0)


class _Equation(BaseModel):
    terms: list[str]
    coefficients: dict[str, FiniteFloat]
    fit_target: Literal["Y MWh"]
    design: Literal["H * [1, terms]"]
    prediction_unit: Literal["MW mean x H -> MWh"]
    additional_intercept: Literal[False]
    reference_mask: str = Field(min_length=1)
    n: int
    n_terms: int
    reference_stats: _Statistics

    @model_validator(mode="after")
    def check_dimensions(self) -> _Equation:
        terms = set(self.terms)
        if (
            len(terms) != len(self.terms)
            or self.n_terms != len(terms)
            or {"Constante", "Y", "H", "E_observee_MWh"}.intersection(terms)
            or set(self.coefficients) != {"Constante", *terms}
        ):
            raise ValueError("Les termes et les coefficients du modèle sont incohérents.")
        if self.n <= len(terms) + 1 or self.reference_stats.n_effectif > self.n:
            raise ValueError("Les degrés de liberté ou l'effectif de référence sont invalides.")
        return self


class _Models(BaseModel):
    primary_model: str
    timezone: str
    models: dict[str, _Equation]


class _Rule(BaseModel):
    Q_daily_min_t_j_inclusive: FiniteFloat
    Q_hourly_min_t_j_inclusive: FiniteFloat
    V_MP5_hourly_min_m_min_exclusive: FiniteFloat
    D_MP5_hourly_min_t_j_exclusive: FiniteFloat
    minimum_qualifying_hours_each: Literal[1]
    PTM_and_MP5_need_not_be_simultaneous: Literal[True]
    MP5_speed_and_feed_must_be_simultaneous: Literal[True]
    no_imputation: Literal[True]


class _ArchivePeriod(BaseModel):
    start_local_inclusive: str
    end_local_exclusive: str


class _Reference(_ArchivePeriod):
    timezone: str
    fit_mask_column: str


class _Followup(_ArchivePeriod):
    tariff_CAD_per_kWh: FiniteFloat = Field(ge=0)
    closed_days_only: Literal[True]
    keep_negative_savings: Literal[True]
    coefficients_frozen: Literal[True]


class _FilterSettings(BaseModel):
    reference: _Reference
    R4: _Rule
    followup_archive: _Followup


def _declarations(spec: object, filters: object) -> tuple[_Models, _FilterSettings]:
    try:
        catalog = _Models.model_validate(spec)
        settings = _FilterSettings.model_validate(filters)
        ZoneInfo(catalog.timezone)
        if settings.reference.timezone != catalog.timezone:
            raise ValueError("Les deux fichiers déclarent des fuseaux horaires différents.")
        if catalog.primary_model not in catalog.models:
            raise ValueError("Le modèle principal manque au catalogue.")
        for model in catalog.models.values():
            if model.reference_mask != settings.reference.fit_mask_column:
                raise ValueError("Le masque de référence du modèle diffère du filtre déclaré.")
        for period in (settings.reference, settings.followup_archive):
            start, end = (
                pd.Timestamp(period.start_local_inclusive),
                pd.Timestamp(period.end_local_exclusive),
            )
            if not start < end or any(d.tz is not None or d != d.normalize() for d in (start, end)):
                raise ValueError(
                    "Les dates déclarées doivent encadrer des journées locales entières."
                )
    except (ValueError, ZoneInfoNotFoundError) as exc:
        raise ConfigurationError(f"Déclaration de modèle ou de filtres invalide ({exc}).") from exc
    return catalog, settings


def validate_frozen_definition(spec: object, filters: object) -> None:
    """Validate data-only model/filter declarations, including the supported units and design."""
    _declarations(spec, filters)


@dataclass(frozen=True)
class FrozenEnergyResult:
    model_name: str
    daily: pd.DataFrame
    monthly: pd.DataFrame
    summary: dict[str, int | float]


def _required(frame: pd.DataFrame, names: list[str]) -> None:
    if not frame.columns.is_unique:
        raise ConfigurationError("Les noms de colonnes du tableau quotidien doivent être uniques.")
    missing = [name for name in dict.fromkeys(names) if name not in frame]
    if missing:
        raise ConfigurationError("Colonnes quotidiennes manquantes : " + ", ".join(missing))


def _number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)


def _flag(series: pd.Series) -> pd.Series:
    flags = series.astype("string").str.strip().str.lower()
    if not flags.dropna().isin(["true", "false", "1", "0"]).all():
        raise ConfigurationError(f"Indicateur booléen invalide dans la colonne {series.name}.")
    return flags.isin(["true", "1"])


def _summarize(
    table: pd.DataFrame, model: _Equation, tariff: float, *, followup: bool
) -> dict[str, int | float]:
    kept = table.loc[table["retenu"]]
    count = len(kept)
    measured = float(kept["mesure_MWh"].sum(min_count=1))
    predicted = float(kept["reference_MWh"].sum(min_count=1))
    gain = float(kept["economie_MWh"].sum(min_count=1))
    observed = float(table["observee_MWh"].sum(min_count=1))
    uncertainty = np.nan
    if followup and count:
        n, ne = model.n, model.reference_stats.n_effectif
        critical = student_t.ppf(0.95, n - len(model.coefficients))
        factor = critical * 1.26 * model.reference_stats.CV_pct / 100
        uncertainty = float(predicted * factor * np.sqrt((n / ne) * (1 + 2 / ne) / count))
    return {
        "jours": len(table),
        "jours_retenus": count,
        "mesure_MWh": measured,
        "reference_MWh": predicted,
        "economie_MWh": gain,
        "subvention_CAD": gain * 1000 * tariff if followup else np.nan,
        "couverture_pct": 100 * measured / observed if observed > 0 else np.nan,
        "incertitude_MWh": uncertainty,
        "FSU_pct": 100 * uncertainty / gain if gain > 0 else np.nan,
    }


def evaluate_frozen_energy(
    frame: pd.DataFrame,
    spec: object,
    filters: object,
    model_name: str | None = None,
    *,
    period: Literal["reference", "followup"] = "followup",
) -> FrozenEnergyResult:
    """Apply an archived model to daily inputs, including the already-aggregated category terms.

    Source prediction, savings, eligibility and cumulative-result columns are never used.
    H refers to the actual local day. Each interaction, hinge and category term must already
    have been computed before aggregation. The supplied operating hours count uses the archive's
    simultaneous speed and feed thresholds; changing those requires the original hourly inputs.
    Partial observed energy is for coverage only. FSU is nominal under the archive convention.
    """
    catalog, rules = _declarations(spec, filters)
    name = model_name if model_name is not None else catalog.primary_model
    if name not in catalog.models or period not in ("reference", "followup"):
        raise ConfigurationError("Le modèle ou la période demandée est inconnu.")
    model = catalog.models[name]
    followup = period == "followup"
    extras = (
        ["E_observee_MWh", "Q", "Q_max", "heures_MP5_alimentee", "Q_complet", "MP5_determinee"]
        if followup
        else [model.reference_mask]
    )
    _required(frame, ["date_locale", "H", "Y", *model.terms, *extras])
    data = frame.reset_index(drop=True)
    try:
        dates = pd.to_datetime(data["date_locale"], format="ISO8601", errors="raise")
        if (
            dates.dt.tz is not None
            or not dates.eq(dates.dt.normalize()).all()
            or dates.duplicated().any()
        ):
            raise ValueError("Une seule ligne par date locale à minuit est nécessaire.")
        bounds = rules.followup_archive if followup else rules.reference
        if not (
            dates.ge(pd.Timestamp(bounds.start_local_inclusive))
            & dates.lt(pd.Timestamp(bounds.end_local_exclusive))
        ).all():
            raise ValueError("Des dates se trouvent hors de la période déclarée.")
        daylight = (dates + pd.Timedelta(1, unit="d")).dt.tz_localize(
            catalog.timezone
        ) - dates.dt.tz_localize(catalog.timezone)
    except (AttributeError, ValueError, TypeError) as exc:
        raise ConfigurationError(f"Dates quotidiennes invalides ({exc}).") from exc
    hours = _number(data["H"])
    if not hours.eq(daylight.dt.total_seconds() / 3600).all():
        raise ConfigurationError("H doit correspondre à la durée réelle de chaque journée locale.")
    inputs = data[model.terms].apply(_number)
    weights = np.array([model.coefficients[t] for t in model.terms])
    predicted = hours * (model.coefficients["Constante"] + inputs.to_numpy(dtype=float) @ weights)
    measured = _number(data["Y"])
    complete = measured.notna() & np.isfinite(predicted)
    if followup:
        q = _number(data["Q"])
        peak = _number(data["Q_max"])
        fed_hours = _number(data["heures_MP5_alimentee"])
        known_hours = fed_hours.notna()
        if not (
            fed_hours[known_hours].between(0, hours[known_hours])
            & fed_hours[known_hours].mod(1).eq(0)
        ).all():
            raise ConfigurationError(
                "Le nombre d'heures de fonctionnement doit être entier et compris entre 0 et H."
            )
        q_ok = _flag(data["Q_complet"]) & q.notna()
        reached = peak.ge(rules.R4.Q_hourly_min_t_j_inclusive)
        admissible = q.ge(rules.R4.Q_daily_min_t_j_inclusive) | (reached & fed_hours.ge(1))
        off = peak.lt(rules.R4.Q_hourly_min_t_j_inclusive) | (
            _flag(data["MP5_determinee"]) & fed_hours.eq(0)
        )
        status = np.select([~q_ok, admissible & complete, admissible, off], [3, 1, 4, 2], 5)
        observed = _number(data["E_observee_MWh"])
        both = observed.notna() & measured.notna()
        if not np.isclose(observed[both], measured[both], rtol=1e-9, atol=1e-8).all():
            raise ConfigurationError(
                "Les énergies observée et mesurée diffèrent sur une journée complète."
            )
        observed = observed.fillna(measured)
    else:
        eligible = _flag(data[model.reference_mask])
        status = np.select([eligible & complete, eligible], [1, 4], 0)
        observed = measured
    keep = status == 1
    daily = pd.DataFrame(
        {
            "date_locale": dates,
            "H": hours,
            "statut": status,
            "retenu": keep,
            "mesure_MWh": measured,
            "observee_MWh": observed,
            "reference_MWh": predicted.where(keep),
        }
    ).sort_values("date_locale", ignore_index=True)
    daily["economie_MWh"] = daily["reference_MWh"] - daily["mesure_MWh"]
    daily["cumul_GWh"] = daily["economie_MWh"].fillna(0).cumsum() / 1000
    tariff = rules.followup_archive.tariff_CAD_per_kWh
    daily["subvention_CAD"] = daily["economie_MWh"] * 1000 * tariff if followup else np.nan
    summary = _summarize(daily, model, tariff, followup=followup)
    monthly = pd.DataFrame.from_records(
        [
            {"mois": month, **_summarize(rows, model, tariff, followup=followup)}
            for month, rows in daily.groupby(daily["date_locale"].dt.strftime("%Y-%m"), sort=True)
        ],
        columns=["mois", *summary],
    )
    return FrozenEnergyResult(name, daily, monthly, summary)
