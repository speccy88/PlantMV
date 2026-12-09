"""Reproducible preprocessing of observed rows without altering the source."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Literal
from uuid import uuid4

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import Field, model_validator

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.exploration_transforms import (
    CalculatedMeasurement,
    FillMissing,
    TimeShift,
    add_calculation,
    add_time_shift,
    fill_missing,
)
from plant_energy_modeler.timebase import display_timestamps


class TrimRule(StrictModel):
    trim_id: str = Field(default_factory=lambda: uuid4().hex, pattern=r"^[0-9a-f]{32}$")
    active: bool = True


class SelectionTrim(TrimRule):
    kind: Literal["selection"] = "selection"
    rows: list[Annotated[int, Field(ge=0)]] = Field(min_length=1)
    variable: str | None = None
    reason: str = Field(min_length=1)
    source_group: str | None = Field(default=None, min_length=1, max_length=80)


class FixedLimits(TrimRule):
    kind: Literal["limits"] = "limits"
    variable: str
    values_only: bool = False
    lower: float | None = Field(default=None, allow_inf_nan=False)
    upper: float | None = Field(default=None, allow_inf_nan=False)
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def valid_bounds(self) -> FixedLimits:
        if self.lower is None and self.upper is None:
            raise ValueError("Saisissez une borne inférieure ou supérieure.")
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError("La borne inférieure dépasse la borne supérieure.")
        return self


class ExponentialSmooth(StrictModel):
    kind: Literal["ewma"] = "ewma"
    variable: str
    time_column: str
    window: int = Field(default=120, ge=1)
    alpha: float = Field(default=0.01, gt=0, le=1)


class RollingSmooth(StrictModel):
    kind: Literal["rolling"] = "rolling"
    variable: str
    time_column: str
    method: Literal["mean", "median"]
    window: int = Field(default=5, ge=1)

    @property
    def label(self) -> str:
        return "Moyenne mobile" if self.method == "mean" else "Médiane mobile"


type PreprocessingStep = Annotated[
    SelectionTrim
    | FixedLimits
    | ExponentialSmooth
    | RollingSmooth
    | CalculatedMeasurement
    | FillMissing
    | TimeShift,
    Field(discriminator="kind"),
]


def preparation_signature(steps: Sequence[PreprocessingStep]) -> tuple[str, ...]:
    """Identify the applied recipe using the original representation stored by model snapshots."""

    return tuple(
        step.model_dump_json(exclude={"trim_id", "active", "source_group"})
        for step in steps
        if not isinstance(step, TrimRule) or step.active
    )


@dataclass(frozen=True)
class PreparedObservations:
    frame: pd.DataFrame
    rows: pd.Index
    audit: pd.DataFrame


def _smooth_window(values: pd.Series, window: int, alpha: float) -> pd.Series:
    """Evaluate the EWMA recurrence within each trailing window, restarting after missing data."""

    if values.empty:
        return values
    values = values.where(np.isfinite(values))
    decay = (1 - alpha) ** np.arange(min(window, len(values)))

    def weighted(samples: np.ndarray) -> float:
        valid = samples[np.isfinite(samples)]
        history = valid[1:][::-1]
        return float(
            valid[0] * decay[len(history)] + alpha * np.dot(history, decay[: len(history)])
        )

    segments = values.isna().cumsum()
    smoothed = values.groupby(segments, sort=False).transform(
        lambda segment: segment.rolling(window, min_periods=1).apply(weighted, raw=True)
    )
    return smoothed.where(values.notna())


def _rolling_window(values: pd.Series, step: RollingSmooth) -> NDArray[np.float64]:
    """Use a trailing window within each uninterrupted run of finite, time-ordered measures."""

    finite = values.where(np.isfinite(values)).reset_index(drop=True)
    # Each missing measure starts a new group. As group IDs increase chronologically,
    # the grouped rolling result is already in the same order as the input.
    windows = finite.groupby(finite.isna().cumsum(), sort=False).rolling(
        window=step.window, min_periods=1
    )
    result = windows.mean() if step.method == "mean" else windows.median()
    return np.asarray(result, dtype=np.float64)


def outside_limits(
    values: pd.Series, lower: float | None, upper: float | None
) -> NDArray[np.bool_]:
    outside = np.zeros(len(values), dtype=bool)
    if lower is not None:
        outside |= values.lt(lower).fillna(False).to_numpy(dtype=bool)
    if upper is not None:
        outside |= values.gt(upper).fillna(False).to_numpy(dtype=bool)
    return outside


def _apply_trim(
    data: pd.DataFrame,
    rows: NDArray[np.intp],
    keep: NDArray[np.bool_],
    step: SelectionTrim | FixedLimits,
) -> tuple[str, str, int]:
    """Apply a rule to retained observations. Mask counts exclude already missing cells."""

    if isinstance(step, SelectionTrim):
        variable = step.variable
        operation = "Rognage par groupe" if step.source_group else "Rognage par sélection"
        if variable is not None:
            operation += f" · valeurs de {variable}"
        detail = step.reason
        cells = variable is not None
    else:
        variable = step.variable
        limits = []
        if step.lower is not None:
            limits.append(f"≥ {step.lower:g}")
        if step.upper is not None:
            limits.append(f"≤ {step.upper:g}")
        operation = f"Bornes fixes · {variable}"
        detail = f"{', '.join(limits)} · {step.reason}"
        cells = step.values_only

    if not step.active:
        return operation, detail, 0
    if isinstance(step, SelectionTrim):
        affected = keep & np.isin(rows, step.rows)
    else:
        affected = keep & outside_limits(data[step.variable], step.lower, step.upper)

    if cells and variable is not None:
        column = data[variable]
        count = int(column.iloc[affected].count())
        data[variable] = column.astype(float).mask(affected)
        return operation, f"{detail} · {count} valeurs masquées", count
    keep &= ~affected
    return operation, detail, 0


def prepare_exploration(
    frame: pd.DataFrame, steps: Sequence[PreprocessingStep]
) -> PreparedObservations:
    """Apply saved steps in order. Row numbers always refer to the original source."""

    data = frame.copy()
    rows = np.arange(len(data))
    keep = np.ones(len(data), dtype=bool)
    audit = []
    for number, step in enumerate(steps, start=1):
        before = int(keep.sum())
        masked = 0
        if isinstance(step, SelectionTrim | FixedLimits):
            operation, detail, masked = _apply_trim(data, rows, keep, step)
        elif isinstance(step, CalculatedMeasurement):
            add_calculation(data, step)
            operation, detail = f"Variable calculée · {step.name}", step.formula
        elif isinstance(step, FillMissing):
            count = fill_missing(data, pd.Index(rows[keep]), step)
            method = "Interpolation linéaire" if step.method == "linear" else "Dernière valeur"
            operation = f"Valeurs manquantes · {step.variable}"
            detail = f"{method}, maximum {step.max_gap_minutes:g} min, {count} valeurs remplacées"
        elif isinstance(step, TimeShift):
            add_time_shift(data, pd.Index(rows[keep]), step)
            operation = f"Décalage · {step.name}"
            detail = f"{step.variable}, {step.minutes:+d} min sur {step.time_column}"
        else:
            times, _ = display_timestamps(data[step.time_column])
            dated = keep & ~times.isna()
            if not dated.any():
                raise ConfigurationError(f"Aucune observation datée pour lisser {step.variable}.")
            ordered = rows[dated][times[dated].argsort(kind="stable")]
            values = data[step.variable].astype(float)
            values.iloc[keep & times.isna()] = np.nan
            if isinstance(step, ExponentialSmooth):
                values.iloc[ordered] = _smooth_window(
                    values.iloc[ordered], step.window, step.alpha
                ).to_numpy()
                operation = f"Lissage EWMA · {step.variable}"
                detail = f"Fenêtre de {step.window} observations, poids {step.alpha:g}"
            else:
                values.iloc[ordered] = _rolling_window(values.iloc[ordered], step)
                operation = f"{step.label} · {step.variable}"
                detail = f"Fenêtre de {step.window} observations sur {step.time_column}"
            data[step.variable] = values
        after = int(keep.sum())
        audit.append(
            {
                "Étape": number,
                "Opération": operation,
                "Actif": step.active if isinstance(step, TrimRule) else True,
                "Paramètres et motif": detail,
                "Groupe source": step.source_group if isinstance(step, SelectionTrim) else None,
                "Lignes avant": before,
                "Lignes après": after,
                "Observations retirées": before - after,
                "Valeurs masquées": masked,
                "Identifiant du rognage": step.trim_id if isinstance(step, TrimRule) else None,
            }
        )
    return PreparedObservations(data, pd.Index(rows[keep]), pd.DataFrame(audit))
