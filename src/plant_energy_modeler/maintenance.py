# ruff: noqa: RUF001
"""Healthy operating reference and fixed-lead persistence innovations on measured conditions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Self
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from pydantic import Field, model_validator
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.timebase import display_timestamps


class GraniteInnovationSettings(StrictModel):
    method: Literal["original", "tuned", "both"]
    horizon: int = Field(ge=1, le=96)
    epochs: int = Field(default=2, ge=1, le=10)
    max_windows: int = Field(default=32, ge=1, le=512)
    learning_rate: float = Field(default=1e-4, ge=1e-6, le=1e-3)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    cache_dir: str | None = None


class MaintenanceSettings(StrictModel):
    time_column: str
    targets: list[str] = Field(min_length=1)
    predictors: list[str] = Field(min_length=1)
    phase_column: str
    healthy_column: str
    quality_column: str
    steady_column: str
    asset_column: str | None = None
    asset_value: str | None = None
    run_column: str | None = None
    train_value: str = "train"
    calibration_value: str = "calibration"
    test_value: str = "test"
    healthy_value: str = "1"
    quality_value: str = "1"
    steady_value: str = "1"
    naive_timezone: str | None = None
    cadence_minutes: float = Field(default=5, gt=0, allow_inf_nan=False)
    ridge_alpha: float = Field(default=10, gt=0, allow_inf_nan=False)
    quantile: float = Field(default=0.995, gt=0, lt=1)
    threshold: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    consecutive: int = Field(default=3, ge=1)
    direction: Literal["upper", "lower", "both"] = "upper"
    innovation_steps: int | None = Field(default=6, ge=1)
    granite: GraniteInnovationSettings | None = None

    @model_validator(mode="after")
    def distinct_roles(self) -> Self:
        cols = [
            self.time_column,
            *self.targets,
            *self.predictors,
            self.phase_column,
            self.healthy_column,
            self.quality_column,
            self.steady_column,
        ]
        cols.extend(c for c in [self.asset_column, self.run_column] if c is not None)
        if len(set(cols)) != len(cols) or any(not c for c in cols):
            raise ValueError("Choisissez des colonnes distinctes pour les mesures et leurs rôles.")
        if len({self.train_value, self.calibration_value, self.test_value}) != 3:
            raise ValueError("Les trois périodes doivent avoir des valeurs distinctes.")
        if (self.asset_column is None) != (self.asset_value is None):
            raise ValueError("Associez la colonne de l’actif à la valeur de l’actif choisi.")
        if self.granite and self.innovation_steps not in (None, self.granite.horizon):
            raise ValueError("Choisissez le même horizon pour les innovations comparées.")
        return self


@dataclass(frozen=True)
class ConditionScores:
    readings: pd.DataFrame
    calibration: pd.DataFrame
    threshold: float
    calibration_count: int


@dataclass(frozen=True)
class MaintenanceResult:
    reference: ConditionScores
    innovation: ConditionScores | None
    innovation_issue: str | None
    training_count: int
    coefficients: pd.DataFrame
    granite_scores: dict[str, ConditionScores] = field(default_factory=dict)
    granite_issues: dict[str, str] = field(default_factory=dict)
    granite_training_windows: int = 0


def _matches(values: pd.Series, label: str) -> pd.Series:
    return values.astype("string").eq(label).fillna(False).astype(bool)


def _timeline(
    frame: pd.DataFrame, settings: MaintenanceSettings, source_rows: Sequence[int] | pd.Index | None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = settings
    chosen = pd.Index(source_rows) if source_rows is not None else pd.RangeIndex(len(frame))
    if chosen.empty or not chosen.isin(pd.RangeIndex(len(frame))).all() or not chosen.is_unique:
        raise ConfigurationError(
            "La sélection doit contenir des identifiants de lignes source valides."
        )
    needed = [
        s.time_column,
        *s.targets,
        *s.predictors,
        s.healthy_column,
        s.phase_column,
        s.quality_column,
        s.steady_column,
        *(c for c in (s.asset_column, s.run_column) if c),
    ]
    if set(needed).difference(frame.columns) or not frame.columns.is_unique:
        raise ConfigurationError(
            "Vérifiez les colonnes associées aux mesures et aux états du procédé."
        )
    raw = frame[needed].reset_index(drop=True)
    if s.asset_column is not None and s.asset_value is not None:
        raw = raw.loc[_matches(raw[s.asset_column], s.asset_value)]
    visible = raw.index.isin(chosen)
    if not visible.any():
        raise ConfigurationError("Aucune observation visible pour cet actif.")
    # An omitted source row still interrupts a window, even when it carries a bad quality flag.
    dates, aware = display_timestamps(raw[s.time_column])
    if dates[visible].hasnans:
        raise ConfigurationError("Une observation sélectionnée possède un horodatage invalide.")
    if not aware:
        if not s.naive_timezone:
            raise ConfigurationError("Indiquez le fuseau des horodatages sans décalage UTC.")
        try:
            localized = dates.tz_localize(
                ZoneInfo(s.naive_timezone), ambiguous="NaT", nonexistent="NaT"
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise ConfigurationError(
                f"Fuseau ou heure locale ambiguë ou inexistante ({exc})."
            ) from exc
        if (dates.notna() & localized.isna() & visible).any():
            raise ConfigurationError(
                "Précisez un décalage UTC pour les heures ambiguës ou inexistantes."
            )
        dates = localized.tz_convert("UTC")
    else:
        dates = dates.tz_localize("UTC")
    timeline = pd.DataFrame(index=raw.index)
    timeline["Horodatage UTC"] = dates
    timeline["Visible"] = visible
    timeline["Actif"] = raw[s.asset_column].astype("string") if s.asset_column else "Actif unique"
    timeline["Marche"] = raw[s.run_column].astype("string") if s.run_column else "Campagne unique"
    timeline["Phase"] = raw[s.phase_column].astype("string")
    timeline["Sain"] = _matches(raw[s.healthy_column], s.healthy_value)
    numeric = raw[[*s.predictors, *s.targets]].apply(pd.to_numeric, errors="coerce").astype(float)
    timeline["Mesures complètes"] = np.isfinite(numeric).all(axis=1)
    timeline["Bonne qualité"] = _matches(raw[s.quality_column], s.quality_value)
    timeline["Marche stable"] = _matches(raw[s.steady_column], s.steady_value)
    timeline["Éligible"] = (
        visible
        & timeline["Mesures complètes"]
        & timeline["Marche"].notna()
        & timeline["Marche"].str.strip().ne("").fillna(False)
        & timeline["Bonne qualité"]
        & timeline["Marche stable"]
    ).astype(bool)
    timeline = timeline.dropna(subset=["Horodatage UTC"]).sort_values(
        "Horodatage UTC", kind="stable"
    )
    if timeline["Horodatage UTC"].duplicated().any():
        raise ConfigurationError("Chaque horodatage doit être unique pour l’actif choisi.")
    order = (
        timeline.loc[timeline.Visible, "Phase"]
        .map({s.train_value: 0, s.calibration_value: 1, s.test_value: 2})
        .dropna()
    )
    if set(order) != {0, 1, 2} or not order.is_monotonic_increasing:
        raise ConfigurationError(
            "Les périodes doivent se succéder dans l’ordre apprentissage, calibration puis test."
        )
    eligible = timeline["Éligible"] & (timeline["Sain"] | _matches(timeline.Phase, s.test_value))
    cadence = pd.Timedelta(s.cadence_minutes, unit="min")
    boundary = (
        timeline["Horodatage UTC"].diff().ne(cadence)
        | timeline["Marche"].ne(timeline.Marche.shift()).fillna(True)
        | timeline.Phase.ne(timeline.Phase.shift()).fillna(True)
        | ~eligible
        | ~eligible.shift(fill_value=False)
    )
    timeline["Segment"] = boundary.cumsum().astype(int)
    return timeline, numeric.loc[timeline.index]


def _scores(
    timeline: pd.DataFrame,
    y: pd.DataFrame,
    predicted: pd.DataFrame,
    issue_time: pd.Series,
    settings: MaintenanceSettings,
    outside: pd.Series | None = None,
) -> ConditionScores:
    s = settings
    residual = y - predicted
    cal = timeline["Éligible"] & timeline.Sain & _matches(timeline.Phase, s.calibration_value)
    errors = residual.loc[cal].dropna()
    if len(errors) < 30:
        raise ConfigurationError(
            f"La calibration saine exige 30 résidus. Elle en contient {len(errors)}."
        )
    center = errors.median()
    scale = 1.4826 * (errors - center).abs().median()
    if (scale <= 1e-8).any():
        raise ConfigurationError(
            "Dispersion de calibration trop faible pour "
            + ", ".join(scale.index[scale <= 1e-8])
            + "."
        )
    z = (residual - center) / scale
    oriented = z.abs() if s.direction == "both" else z if s.direction == "upper" else -z
    score = oriented.clip(lower=0).max(axis=1, skipna=False)
    quantile_score = float(score.loc[errors.index].quantile(s.quantile))
    threshold = s.threshold if s.threshold is not None else quantile_score
    test = timeline.Visible & _matches(timeline.Phase, s.test_value)
    result = timeline.loc[
        test,
        [
            "Horodatage UTC",
            "Actif",
            "Marche",
            "Phase",
            "Mesures complètes",
            "Bonne qualité",
            "Marche stable",
            "Éligible",
            "Segment",
        ],
    ].copy()
    result.index.name = "Ligne source (base 0)"
    result["Émission UTC"] = issue_time
    result["Score"] = score
    result["Seuil"] = threshold
    over = result.Score.gt(threshold)
    resets = (result.Segment.ne(result.Segment.shift()) | ~over).cumsum()
    result["Dépassements consécutifs"] = over.astype(int).groupby(resets).cumsum()
    result["À examiner"] = (
        result["Dépassements consécutifs"]
        .ge(s.consecutive)
        .astype("boolean")
        .where(result.Score.notna())
    )
    if outside is not None:
        result["Hors plage d’apprentissage"] = outside.where(result.Score.notna())
    for v in s.targets:
        result[f"Mesure · {v}"] = y[v]
        result[f"Estimation · {v}"] = predicted[v]
        result[f"Résidu · {v}"] = residual[v]
        result[f"Écart standardisé signé · {v}"] = z[v]
    calibration = pd.DataFrame(
        {
            "Médiane du résidu": center,
            "Dispersion (1,4826 × MAD)": scale,
            "Quantile du score": quantile_score,
            "Seuil appliqué": threshold,
        }
    ).rename_axis("Indicateur")
    return ConditionScores(result, calibration, threshold, len(errors))


def evaluate_maintenance(
    frame: pd.DataFrame,
    settings: MaintenanceSettings,
    *,
    source_rows: Sequence[int] | pd.Index | None = None,
) -> MaintenanceResult:
    """Fit on reviewed healthy observations, calibrate later and score the untouched test period."""
    s = settings
    timeline, numbers = _timeline(frame, s, source_rows)
    usable = timeline["Éligible"]
    train = usable & timeline.Sain & _matches(timeline.Phase, s.train_value)
    if train.sum() < 2:
        raise ConfigurationError(
            "Il faut au moins deux observations saines pour ajuster la référence."
        )
    test = usable & _matches(timeline.Phase, s.test_value)
    if not test.any():
        raise ConfigurationError("Aucune observation éligible dans la période de test.")
    x, y = numbers[s.predictors], numbers[s.targets]
    scale = StandardScaler().fit(x.loc[train])
    ridge = Ridge(alpha=s.ridge_alpha, solver="svd").fit(
        scale.transform(x.loc[train]), y.loc[train]
    )
    predicted = pd.DataFrame(np.nan, index=x.index, columns=s.targets)
    predicted.loc[usable] = ridge.predict(scale.transform(x.loc[usable])).reshape(
        -1, len(s.targets)
    )
    outside = (x.lt(x.loc[train].min()) | x.gt(x.loc[train].max())).any(axis=1)
    reference = _scores(
        timeline, y, predicted, timeline["Horodatage UTC"].where(usable), s, outside
    )
    coefs = np.atleast_2d(ridge.coef_) / scale.scale_
    intercept = np.atleast_1d(ridge.intercept_) - coefs @ scale.mean_
    coefficients = pd.DataFrame(
        [
            {
                "Indicateur": target,
                "Covariable": predictor,
                "Coefficient physique": coefs[i, j],
                "Constante du modèle": intercept[i],
            }
            for i, target in enumerate(s.targets)
            for j, predictor in enumerate(s.predictors)
        ]
    )
    innovation, issue = None, None
    if s.innovation_steps is not None:
        lead = s.innovation_steps
        same_segment = usable & timeline.Segment.eq(timeline.Segment.shift(lead))
        past = y.shift(lead).where(same_segment, np.nan)
        issued = timeline["Horodatage UTC"].shift(lead).where(same_segment)
        try:
            innovation = _scores(timeline, y, past, issued, s)
        except ConfigurationError as exc:
            issue = str(exc)
    extra: dict[str, ConditionScores] = {}
    messages: dict[str, str] = {}
    training_windows = 0
    if s.granite:
        from plant_energy_modeler.maintenance_granite import evaluate_granite_innovations

        extra, messages, training_windows = evaluate_granite_innovations(
            timeline, numbers, train, s
        )
    return MaintenanceResult(
        reference,
        innovation,
        issue,
        int(train.sum()),
        coefficients,
        extra,
        messages,
        training_windows,
    )
