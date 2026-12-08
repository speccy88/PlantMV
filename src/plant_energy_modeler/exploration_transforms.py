# ruff: noqa: RUF001
"""Calculated measurements and explicit time-based transformations of exploration data."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import Field, model_validator

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.timebase import display_timestamps


class CalculatedMeasurement(StrictModel):
    kind: Literal["calculated"] = "calculated"
    name: str = Field(min_length=1)
    operation: Literal["ratio", "difference"]
    reference: str
    operands: list[str] = Field(min_length=1)
    factor: float = Field(default=1.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def valid_formula(self) -> CalculatedMeasurement:
        if self.operation == "ratio" and len(self.operands) != 1:
            raise ValueError("Un ratio nécessite un numérateur et un dénominateur.")
        return self

    @property
    def formula(self) -> str:
        symbol = " ÷ " if self.operation == "ratio" else " − "
        base = symbol.join([self.reference, *self.operands])
        return base if self.factor == 1 else f"({base}) × {self.factor:g}"


class FillMissing(StrictModel):
    kind: Literal["fill_missing"] = "fill_missing"
    variable: str
    time_column: str
    method: Literal["linear", "previous"]
    max_gap_minutes: float = Field(gt=0, allow_inf_nan=False)


class TimeShift(StrictModel):
    kind: Literal["time_shift"] = "time_shift"
    variable: str
    time_column: str
    name: str = Field(min_length=1)
    minutes: int


def course_calculations(columns: Iterable[str]) -> list[CalculatedMeasurement]:
    """Offer only formulas whose exact training-workbook tags exist in the source."""
    available = set(columns)
    candidates = [
        CalculatedMeasurement(
            name=name,
            operation="ratio",
            reference=numerator,
            operands=["FIC_LiqueurNoire"],
            factor=60,
        )
        for name, numerator in [
            ("Efficacité", "FIC_vapeur"),
            *((f"Ratio air {i}", f"FIC_air{i}") for i in range(1, 4)),
        ]
    ]
    candidates.append(
        CalculatedMeasurement(
            name="Écart",
            operation="difference",
            reference="Débit HP",
            operands=["Débit MP", "Débit BP"],
        )
    )
    return [c for c in candidates if {c.reference, *c.operands}.issubset(available)]


def _require_new_column(frame: pd.DataFrame, name: str) -> None:
    if not name.strip() or name.casefold() in {str(column).casefold() for column in frame}:
        raise ConfigurationError(f"Choisissez un nouveau nom de variable. Nom saisi : {name!r}.")


def _values(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame or not pd.api.types.is_numeric_dtype(frame[column]):
        raise ConfigurationError(f"Variable numérique introuvable : {column!r}.")
    values = frame[column].astype(float)
    return values.where(np.isfinite(values))


def add_calculation(frame: pd.DataFrame, step: CalculatedMeasurement) -> None:
    _require_new_column(frame, step.name)
    values = _values(frame, step.reference)
    if step.operation == "ratio":
        denominator = _values(frame, step.operands[0])
        values = values / denominator.where(denominator.ne(0))
    else:
        for operand in step.operands:
            values = values - _values(frame, operand)
    values = values * step.factor
    frame[step.name] = values.where(np.isfinite(values))


def _ordered_rows(
    frame: pd.DataFrame, rows: pd.Index, time_column: str
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    times, _ = display_timestamps(frame.iloc[rows][time_column])
    dated = rows.to_numpy()[~times.isna()]
    valid_times = times.dropna()
    if valid_times.empty:
        raise ConfigurationError("Aucun horodatage valide pour cette opération.")
    if valid_times.has_duplicates:
        raise ConfigurationError(
            "Plusieurs observations ont le même horodatage. "
            "Sélectionnez une série avec une observation par instant."
        )
    order = valid_times.argsort(kind="stable")
    return dated[order], valid_times[order]


def fill_missing(frame: pd.DataFrame, rows: pd.Index, step: FillMissing) -> int:
    order, times = _ordered_rows(frame, rows, step.time_column)
    original = _values(frame, step.variable)
    series = pd.Series(original.iloc[order].to_numpy(), index=times)
    known_times = times.to_series().where(series.notna())
    max_gap = pd.Timedelta(step.max_gap_minutes, unit="min")
    previous = known_times.ffill()
    if step.method == "linear":
        valid = (known_times.bfill() - previous).le(max_gap)
        estimates = series.interpolate(method="time", limit_area="inside")
    else:
        valid = (times.to_series() - previous).le(max_gap)
        estimates = series.ffill()
    filled = series.isna() & valid & estimates.notna()
    original.iloc[order[filled]] = estimates[filled].to_numpy()
    frame[step.variable] = original
    return int(filled.sum())


def add_time_shift(frame: pd.DataFrame, rows: pd.Index, step: TimeShift) -> None:
    _require_new_column(frame, step.name)
    order, times = _ordered_rows(frame, rows, step.time_column)
    series = pd.Series(_values(frame, step.variable).iloc[order].to_numpy(), index=times)
    result = np.full(len(frame), np.nan)
    result[order] = series.reindex(times - pd.Timedelta(step.minutes, unit="min")).to_numpy()
    frame[step.name] = result


def lag_correlations(
    frame: pd.DataFrame,
    rows: pd.Index,
    time_column: str,
    reference: str,
    variable: str,
    offsets_minutes: Iterable[float],
) -> pd.DataFrame:
    """Correlate the reference at t and the predictor at exactly t minus each lag."""
    order, times = _ordered_rows(frame, rows, time_column)
    target = _values(frame, reference).iloc[order].to_numpy()
    predictor = pd.Series(_values(frame, variable).iloc[order].to_numpy(), index=times)
    result = []
    for offset in offsets_minutes:
        shifted = predictor.reindex(times - pd.Timedelta(offset, unit="min")).to_numpy()
        valid = np.isfinite(target) & np.isfinite(shifted)
        y, x = target[valid], shifted[valid]
        correlation = (
            float(np.corrcoef(x, y)[0, 1])
            if len(x) >= 2 and np.ptp(x) > 0 and np.ptp(y) > 0
            else np.nan
        )
        result.append({"Décalage (min)": offset, "r de Pearson": correlation, "Paires": len(y)})
    return pd.DataFrame(result)
