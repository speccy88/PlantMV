"""Reproducible preprocessing of observed rows without altering the source."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Literal

import numpy as np
import pandas as pd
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


class SelectionTrim(StrictModel):
    kind: Literal["selection"] = "selection"
    rows: list[Annotated[int, Field(ge=0)]] = Field(min_length=1)
    variable: str | None = None
    reason: str = Field(min_length=1)


class FixedLimits(StrictModel):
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


type PreprocessingStep = Annotated[
    SelectionTrim
    | FixedLimits
    | ExponentialSmooth
    | CalculatedMeasurement
    | FillMissing
    | TimeShift,
    Field(discriminator="kind"),
]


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
        if isinstance(step, SelectionTrim):
            selected = keep & np.isin(rows, step.rows)
            if step.variable is None:
                keep &= ~selected
                operation, detail = "Rognage par sélection", step.reason
            else:
                column = data[step.variable].astype(float)
                count = int(column.iloc[selected].notna().sum())
                data[step.variable] = column.mask(selected)
                operation = f"Rognage de valeurs · {step.variable}"
                detail = f"{step.reason} · {count} valeurs masquées"
        elif isinstance(step, FixedLimits):
            values = data[step.variable]
            limits = []
            outside = np.zeros(len(data), dtype=bool)
            if step.lower is not None:
                outside |= values.lt(step.lower).fillna(False).to_numpy(dtype=bool)
                limits.append(f"≥ {step.lower:g}")
            if step.upper is not None:
                outside |= values.gt(step.upper).fillna(False).to_numpy(dtype=bool)
                limits.append(f"≤ {step.upper:g}")
            operation = f"Bornes fixes · {step.variable}"
            detail = f"{', '.join(limits)} · {step.reason}"
            if step.values_only:
                mask = outside & keep
                data[step.variable] = values.astype(float).mask(mask)
                detail += f" · {int(mask.sum())} valeurs masquées"
            else:
                keep &= ~outside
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
            values.iloc[ordered] = _smooth_window(
                values.iloc[ordered], step.window, step.alpha
            ).to_numpy()
            data[step.variable] = values
            operation = f"Lissage EWMA · {step.variable}"
            detail = f"Fenêtre de {step.window} observations, poids {step.alpha:g}"
        audit.append(
            {
                "Étape": number,
                "Opération": operation,
                "Paramètres et motif": detail,
                "Lignes avant": before,
                "Lignes après": int(keep.sum()),
            }
        )
    return PreparedObservations(data, pd.Index(rows[keep]), pd.DataFrame(audit))
