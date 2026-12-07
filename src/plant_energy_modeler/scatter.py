"""Finite pairs of source measurements and their descriptive least-squares line."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm


def visible_pairs(frame: pd.DataFrame, rows: pd.Index, x: str, y: str) -> pd.DataFrame:
    values = frame.loc[:, [x, y]].iloc[rows].to_numpy(dtype=float, na_value=np.nan)
    keep = np.isfinite(values).all(axis=1)
    return pd.DataFrame(values[keep], index=rows[keep], columns=["x", "y"])


@dataclass(frozen=True)
class ScatterRegression:
    slope: float
    intercept: float
    r_squared: float | None
    endpoints_x: tuple[float, float]
    endpoints_y: tuple[float, float]


def fit_scatter_regression(points: pd.DataFrame) -> ScatterRegression | None:
    """Fit Y on X with an intercept using the exact pairs displayed in the scatter plot."""
    if len(points) < 2:
        return None
    x = points["x"].to_numpy(dtype=float)
    y = points["y"].to_numpy(dtype=float)
    low, high = float(x.min()), float(x.max())
    if low == high:
        return None
    if np.all(y == y[0]):
        value = float(y[0])
        return ScatterRegression(0.0, value, None, (low, high), (value, value))
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            # Fit around the sample mean to retain precision when X has a large offset.
            x_mean, y_mean = x.mean(), y.mean()
            centered = x - x_mean
            scale = np.max(np.abs(centered))
            fit = sm.OLS(y - y_mean, sm.add_constant(centered / scale), hasconst=True).fit()
            slope = float(fit.params[1] / scale)
            fitted_mean = float(y_mean + fit.params[0])
            intercept = float(fitted_mean - slope * x_mean)
            bounds = fitted_mean + slope * (np.array([low, high]) - x_mean)
            score = float(fit.rsquared)
    except (FloatingPointError, ValueError, np.linalg.LinAlgError):
        return None
    if not np.isfinite([slope, intercept, score, *bounds]).all():
        return None
    return ScatterRegression(
        slope, intercept, score, (low, high), (float(bounds[0]), float(bounds[1]))
    )
