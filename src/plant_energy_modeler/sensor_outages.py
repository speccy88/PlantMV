# ruff: noqa: RUF001
"""Evaluate a virtual sensor on repeatable, contiguous outages after its training period."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import Field, model_validator

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ModelingError
from plant_energy_modeler.exercise_predictive import PredictiveSettings, fit_sensor_on_training_rows
from plant_energy_modeler.exploration_transforms import (
    CalculatedMeasurement,
    FillMissing,
    TimeShift,
)
from plant_energy_modeler.forecasting import nominal_time_step, ordered_target_series
from plant_energy_modeler.preprocessing import PreprocessingStep

type OutageMethod = Literal["ridge", "ols", "pls", "xgboost"]

METHOD_NAMES: dict[OutageMethod | Literal["hold"], str] = {
    "hold": "Dernière mesure avant la panne",
    "ridge": "Ridge",
    "ols": "OLS",
    "pls": "PLS",
    "xgboost": "XGBoost",
}


def unavailable_outage_inputs(
    steps: Sequence[PreprocessingStep], masked: Sequence[str]
) -> set[str]:
    """Trace unavailable target aliases and future-derived inputs through a preparation branch."""
    unavailable = set(masked)
    for step in steps:
        if isinstance(step, CalculatedMeasurement):
            if unavailable.intersection([step.reference, *step.operands]):
                unavailable.add(step.name)
        elif isinstance(step, TimeShift):
            if step.variable in unavailable or step.minutes < 0:
                unavailable.add(step.name)
        elif isinstance(step, FillMissing) and step.method == "linear":
            unavailable.add(step.variable)
    return unavailable


class OutageSettings(StrictModel):
    time_column: str
    target: str
    predictors: list[str] = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    methods: list[OutageMethod] = Field(default=["ridge"], min_length=1)
    durations: list[int] = Field(default_factory=lambda: [1, 6, 24], min_length=1)
    episodes: int = Field(default=8, ge=1, le=100)
    train_fraction: float = Field(default=0.7, gt=0, lt=1)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    components: int = Field(default=1, ge=1)
    ridge_alpha: float = Field(default=1.0, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_inputs(self) -> OutageSettings:
        names = [self.time_column, self.target, *self.aliases, *self.predictors]
        if len(names) != len(set(names)):
            raise ValueError("Les entrées doivent exclure la cible, ses copies et la date.")
        if min(self.durations) < 1 or max(self.durations) > 4096:
            raise ValueError("Chaque durée doit être comprise entre 1 et 4 096 pas.")
        if len(set(self.durations)) != len(self.durations) or len(set(self.methods)) != len(
            self.methods
        ):
            raise ValueError("Choisissez des durées et des méthodes distinctes.")
        return self


@dataclass(frozen=True)
class OutageResult:
    observations: pd.DataFrame
    metrics: pd.DataFrame
    by_step: pd.DataFrame
    coverage: pd.DataFrame
    cutoff: pd.Timestamp
    cadence: pd.Timedelta
    training_rows: int


def _sample_starts(
    candidates: NDArray[np.intp], duration: int, count: int, seed: int
) -> NDArray[np.intp]:
    # The stride leaves an observed row between distinct outages of the same scenario.
    if not candidates.size:
        return candidates
    rng = np.random.default_rng(np.random.SeedSequence([seed, duration]))
    runs = np.split(candidates, np.flatnonzero(np.diff(candidates) > 1) + 1)
    pool: list[int] = []
    last = -duration - 1
    for run in runs:
        run = run[run > last + duration]
        if run.size:
            slack = (len(run) - 1) % (duration + 1)
            spaced = run[int(rng.integers(slack + 1)) :: duration + 1]
            pool.extend(spaced.tolist())
            last = spaced[-1]
    return np.sort(rng.choice(pool, size=min(count, len(pool)), replace=False))


def _scores(frame: pd.DataFrame, fields: list[str]) -> pd.DataFrame:
    grouped = frame.groupby(["Méthode", *fields], sort=False)
    return grouped.agg(
        Observations=("Écart", "size"),
        MAE=("Écart", lambda s: s.abs().mean()),
        RMSE=("Écart", lambda s: np.sqrt(np.square(s).mean())),
        **{"Biais (estimation − mesure)": ("Écart", "mean")},
    ).reset_index()


def evaluate_outages(
    frame: pd.DataFrame,
    settings: OutageSettings,
    *,
    source_rows: Sequence[int] | pd.Index | None = None,
) -> OutageResult:
    series = ordered_target_series(frame, settings.target, settings.time_column, source_rows)
    split = int(len(series.dates) * settings.train_fraction)
    if split < 3 or split >= len(series.dates):
        raise ModelingError(
            "La simulation exige des périodes distinctes d’apprentissage et de test."
        )
    if set([*settings.predictors, *settings.aliases]).difference(frame.columns):
        raise ModelingError("Une colonne choisie est absente de la feuille.")
    cutoff = series.dates[split]
    cadence = nominal_time_step(series.all_dates[series.all_dates < cutoff].unique().sort_values())
    # Keep the original timestamps even when an input is missing or an observation is hidden.
    x = frame.iloc[series.rows][settings.predictors].apply(pd.to_numeric, errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    y = series.values
    finite_y = np.isfinite(y)
    complete = x.notna().all(axis=1).to_numpy() & finite_y
    training = x.iloc[:split].copy()
    training[settings.target] = y[:split]
    training = training.loc[complete[:split]]
    if len(training) < 3:
        raise ModelingError("Moins de trois observations complètes avant le test.")
    copies = [
        c for c in settings.predictors if np.array_equal(training[c], training[settings.target])
    ]
    if copies:
        raise ModelingError(
            "Retirez les copies de la cible parmi les entrées : " + ", ".join(copies)
        )

    holes = np.r_[0, ~complete].cumsum()
    breaks = np.r_[0, series.dates[1:] - series.dates[:-1] != cadence].cumsum()
    coverage = []
    blocks = []
    for duration in settings.durations:
        starts = np.arange(split, len(y) - duration + 1, dtype=np.intp)
        ends = starts + duration - 1
        eligible = (
            finite_y[starts - 1]
            & (holes[ends + 1] == holes[starts])
            & (breaks[ends] == breaks[starts - 1])
        )
        sampled = _sample_starts(starts[eligible], duration, settings.episodes, settings.seed)
        coverage.append(
            {
                "Durée (pas)": duration,
                "Départs possibles": len(starts),
                "Départs admissibles": int(eligible.sum()),
                "Coupures demandées": settings.episodes,
                "Coupures simulées": len(sampled),
            }
        )
        if not len(sampled):
            continue
        first = np.repeat(sampled, duration)
        step = np.tile(np.arange(duration), len(sampled))
        loc = first + step
        blocks.append(
            pd.DataFrame(
                {
                    "Durée (pas)": duration,
                    "Début de panne": series.dates[first],
                    "Pas depuis la panne": step + 1,
                    "Horodatage": series.dates[loc],
                    "Ligne source": series.rows[loc],
                    "Mesure": y[loc],
                    "_position": loc,
                    "_maintien": y[first - 1],
                }
            )
        )
    if not blocks:
        raise ModelingError(
            "Aucune coupure continue avec une mesure avant la panne et des entrées et cibles "
            "observées durant la panne. Réduisez la durée ou élargissez la période de test."
        )
    truth = pd.concat(blocks, ignore_index=True)
    # The model receives only the independent sensors. The hidden truth and the first
    # post-outage measurement are never passed into its preprocessing or inference.
    inputs = x.iloc[truth.pop("_position").to_numpy()]
    hold = truth.pop("_maintien")
    estimates = [truth.assign(Méthode=METHOD_NAMES["hold"], Estimation=hold)]
    for method in settings.methods:
        model = fit_sensor_on_training_rows(
            training,
            PredictiveSettings(
                time_column=settings.time_column,
                targets=[settings.target],
                predictors=settings.predictors,
                method=method,
                components=settings.components,
                ridge_alpha=settings.ridge_alpha,
            ),
        )
        estimates.append(
            truth.assign(Méthode=METHOD_NAMES[method], Estimation=model.predict(inputs).to_numpy())
        )
    obs = pd.concat(estimates, ignore_index=True)
    obs["Écart"] = obs["Estimation"] - obs["Mesure"]
    return OutageResult(
        obs,
        _scores(obs, ["Durée (pas)"]),
        _scores(obs, ["Durée (pas)", "Pas depuis la panne"]),
        pd.DataFrame(coverage),
        cutoff,
        cadence,
        len(training),
    )
