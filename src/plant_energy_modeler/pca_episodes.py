# ruff: noqa: RUF001
"""Episode boundaries and contributions for a frozen PCA and a supplied observation axis."""

from __future__ import annotations

from collections.abc import Iterator, Mapping

import numpy as np
import pandas as pd
from pydantic import Field

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ConfigurationError


class EpisodeOptions(StrictModel):
    min_consecutive: int = Field(default=1, ge=1)
    tolerated_points: int = Field(default=0, ge=0)
    min_minutes: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    max_gap_minutes: float | None = Field(default=None, gt=0, allow_inf_nan=False)


def sampling_minutes(axis: pd.Series) -> float | None:
    """Median positive interval in acquisition order. Repeated instants carry no duration."""
    if not pd.api.types.is_datetime64_any_dtype(axis):
        return None
    delta = axis.diff().dt.total_seconds().div(60)
    positive = delta[delta.gt(0)]
    return float(positive.median()) if len(positive) else None


def observation_segments(
    axis: pd.Series,
    valid: pd.Series,
    campaign: pd.Series | None = None,
    max_gap_minutes: float | None = None,
) -> pd.Series:
    """Segment in acquisition order. Unknown times, campaigns and excluded rows are barriers."""
    if not axis.index.is_unique:
        raise ConfigurationError("Les identifiants d’observation doivent être uniques.")
    ok = valid.reindex(axis.index, fill_value=False).fillna(False).astype(bool) & axis.notna()
    boundary = pd.Series(False, index=axis.index)
    if pd.api.types.is_integer_dtype(axis.index):
        boundary |= axis.index.to_series().diff().ne(1)
    if campaign is not None:
        batches = campaign.reindex(axis.index)
        ok &= batches.notna()
        boundary |= batches.ne(batches.shift()).fillna(True)
    if pd.api.types.is_datetime64_any_dtype(axis):
        delta = axis.diff().dt.total_seconds().div(60)
        limit = max_gap_minutes
        if limit is None and (cadence := sampling_minutes(axis)) is not None:
            limit = 3 * cadence
        boundary |= delta.lt(0)
        if limit is not None:
            boundary |= delta.gt(limit)
    return (boundary | ~ok.shift(fill_value=False)).cumsum().where(ok, -1)


def breach_runs(
    outside: np.ndarray, segments: np.ndarray, *, tolerance: int = 0, consecutive: int = 1
) -> Iterator[np.ndarray]:
    """Yield positions of actual breaches. Only short, valid nonbreaches may connect runs."""
    positions = np.flatnonzero(outside & (segments >= 0))
    if not len(positions):
        return
    # Qualify a merged episode by its longest uninterrupted streak of breaches.
    splits = (np.diff(positions) > tolerance + 1) | (np.diff(segments[positions]) != 0)
    for group in np.split(positions, np.flatnonzero(splits) + 1):
        if len(group) < consecutive:
            continue
        if consecutive > 1:
            edges = np.r_[0, np.flatnonzero(np.diff(group) != 1) + 1, len(group)]
            if np.diff(edges).max() < consecutive:
                continue
        yield group


_EPISODE_COLUMNS = [
    "Début",
    "Fin",
    "Durée",
    "Dépassements",
    "Observations",
    "Indicateur",
    "Ligne initiale",
    "Ligne finale",
    "Maximum T²",
    "Maximum SPE",
    "Lignes",
]


def episode_table(
    indicators: pd.DataFrame,
    axis: pd.Series,
    limits: Mapping[str, float] | pd.Series,
    *,
    campaign: pd.Series | None = None,
    options: EpisodeOptions | None = None,
) -> pd.DataFrame:
    """Combine T² OR SPE breaches. Equality is inside the limit. Missing rows split episodes."""
    options = options or EpisodeOptions()
    names = ["T²", "SPE"]
    levels = np.array([limits[n] for n in names], dtype=float)
    if not np.isfinite(levels).all() or (levels < 0).any():
        raise ConfigurationError("Les deux limites doivent être finies et positives ou nulles.")
    values = indicators.reindex(index=axis.index, columns=names)
    measurements = values.to_numpy(dtype=float)
    valid = pd.Series(np.isfinite(measurements).all(axis=1), index=values.index)
    segments = observation_segments(axis, valid, campaign, options.max_gap_minutes)
    outside = measurements > levels
    labels = np.asarray(names)
    ids = axis.index.to_numpy()
    order = axis.array
    timed = pd.api.types.is_datetime64_any_dtype(axis)
    records: list[tuple[object, ...]] = []
    for positions in breach_runs(
        outside.any(axis=1),
        segments.to_numpy(),
        tolerance=options.tolerated_points,
        consecutive=options.min_consecutive,
    ):
        first, last = positions[0], positions[-1]
        start, end = order[first], order[last]
        duration = end - start if timed else pd.NaT
        if timed and duration.total_seconds() < options.min_minutes * 60:
            continue
        crossed = outside[positions].any(axis=0)
        peak = measurements[first : last + 1].max(axis=0)
        rows = tuple(map(int, ids[positions]))
        records.append(
            (
                start,
                end,
                duration,
                len(rows),
                int(last - first + 1),
                " + ".join(labels[crossed]),
                rows[0],
                rows[-1],
                peak[0],
                peak[1],
                rows,
            )
        )
    return pd.DataFrame.from_records(records, columns=_EPISODE_COLUMNS)
