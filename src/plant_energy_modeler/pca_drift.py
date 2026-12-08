# ruff: noqa: RUF001
"""Sequential descriptive statistics within uninterrupted observation segments."""

from __future__ import annotations

import numpy as np
import pandas as pd

from plant_energy_modeler.errors import ConfigurationError


def drift_statistics(
    signal: pd.Series,
    reference: pd.Series,
    segments: pd.Series,
    *,
    window: int,
    alpha: float,
    allowance: float = 0.5,
    threshold: float = 5.0,
) -> pd.DataFrame:
    """EWMA starts at the reference mean. Two one-sided Page sums use reference SD units."""
    if window < 2 or not 0 < alpha <= 1 or allowance < 0 or threshold <= 0:
        raise ConfigurationError("Les paramètres de surveillance de la dérive sont invalides.")
    finite = reference[np.isfinite(reference)]
    if len(finite) < 2:
        raise ConfigurationError("Deux valeurs finies de référence sont nécessaires.")
    center, scale = float(finite.mean()), float(finite.std(ddof=1))
    result = pd.DataFrame(
        np.nan,
        index=signal.index,
        columns=[
            "Signal",
            "EWMA",
            "Moyenne mobile",
            "Écart-type mobile",
            "CUSUM +",
            "CUSUM −",
            "Distance de distribution",
        ],
    )
    clean = signal.replace([np.inf, -np.inf], np.nan)
    # Missing signals restart the recursions, including when the caller's segments are coarser.
    valid = clean.notna() & segments.reindex(clean.index).ge(0)
    blocks = (segments.ne(segments.shift()) | ~valid).cumsum()
    for _, series in clean[valid].groupby(blocks[valid], sort=False):
        rows = series.index
        result.loc[rows, "Signal"] = series
        seeded = pd.Series(np.r_[center, series.to_numpy()])
        result.loc[rows, "EWMA"] = seeded.ewm(alpha=alpha, adjust=False).mean().to_numpy()[1:]
        roll = series.rolling(window)
        result.loc[rows, "Moyenne mobile"] = roll.mean()
        result.loc[rows, "Écart-type mobile"] = roll.std(ddof=1)
        if scale > 0:
            up = down = 0.0
            sums = np.empty((len(series), 2))
            for i, z in enumerate((series - center) / scale):
                up, down = max(0.0, up + z - allowance), min(0.0, down + z + allowance)
                sums[i] = up, down
            result.loc[rows, ["CUSUM +", "CUSUM −"]] = sums
        # At the end of each full block, compare its ECDF with that of the preceding block.
        samples = series.to_numpy()
        for end in range(2 * window, len(series) + 1, window):
            first = np.sort(samples[end - 2 * window : end - window])
            second = np.sort(samples[end - window : end])
            grid = np.concatenate((first, second))
            gap = np.searchsorted(first, grid, "right") - np.searchsorted(second, grid, "right")
            result.at[rows[end - 1], "Distance de distribution"] = np.max(np.abs(gap)) / window
    defined = result["CUSUM +"].notna()
    result["Dépassement CUSUM"] = (
        (result["CUSUM +"].gt(threshold) | result["CUSUM −"].lt(-threshold))
        .astype("boolean")
        .where(defined)
    )
    return result


def rolling_correlation(
    first: pd.Series, second: pd.Series, segments: pd.Series, window: int
) -> pd.Series:
    if window < 2:
        raise ConfigurationError("Une fenêtre doit contenir au moins deux observations.")
    frame = pd.concat([first, second], axis=1).replace([np.inf, -np.inf], np.nan)
    valid = frame.notna().all(axis=1) & segments.reindex(frame.index).ge(0)
    blocks = (segments.ne(segments.shift()) | ~valid).cumsum()
    result = pd.Series(np.nan, index=frame.index, name="Corrélation mobile")
    for _, block in frame[valid].groupby(blocks[valid], sort=False):
        x, y = block.iloc[:, 0], block.iloc[:, 1]
        r = x.rolling(window).corr(y)
        varied = x.rolling(window).max().gt(x.rolling(window).min()) & y.rolling(window).max().gt(
            y.rolling(window).min()
        )
        result.loc[block.index] = r.where(varied).clip(-1, 1)
    return result
