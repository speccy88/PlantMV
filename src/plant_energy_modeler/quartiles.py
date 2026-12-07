"""Linear sample quartiles, Tukey bounds and observed whiskers for one sample."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BoxStatistics:
    q1: float
    median: float
    q3: float
    lower_bound: float
    upper_bound: float
    lower_whisker: float
    upper_whisker: float


@dataclass(frozen=True)
class QuartileSample:
    finite: pd.Series
    outside: pd.Series
    missing: int
    box: BoxStatistics | None


def summarize_quartiles(values: pd.Series) -> QuartileSample:
    """Retain finite values and their source IDs. Whiskers are observed in-bound values."""
    numeric = values.to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(numeric)
    finite = pd.Series(numeric[valid], index=values.index[valid])
    missing = len(values) - len(finite)
    if finite.empty:
        return QuartileSample(finite, pd.Series(False, index=finite.index), missing, None)
    ordered = np.sort(finite.to_numpy())

    def quantile(fraction: float) -> float:
        rank = fraction * (len(ordered) - 1)
        lo, hi = math.floor(rank), math.ceil(rank)
        weight = rank - lo
        # A convex combination also works when the difference of the extreme values overflows.
        return float(ordered[lo]) * (1.0 - weight) + float(ordered[hi]) * weight

    q1, median, q3 = quantile(0.25), quantile(0.50), quantile(0.75)
    extent = 1.5 * (q3 - q1)
    if math.isfinite(extent):
        lower, upper = q1 - extent, q3 + extent
    else:
        scale = max(abs(q1), abs(q3))
        span = 1.5 * (q3 / scale - q1 / scale)
        lower, upper = (q1 / scale - span) * scale, (q3 / scale + span) * scale
    outside = (finite < lower) | (finite > upper)
    within = finite.loc[~outside]
    return QuartileSample(
        finite,
        outside,
        missing,
        BoxStatistics(q1, median, q3, lower, upper, float(within.min()), float(within.max())),
    )
