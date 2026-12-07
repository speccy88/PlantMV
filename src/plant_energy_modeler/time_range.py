"""Time buckets for the overview and bounds from a horizontal period selection."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd


def overview_bins(
    data: pd.Series, first: datetime, last: datetime, *, limit: int = 480
) -> list[list[float | None]]:
    """Keep extremes and averages per time bucket; empty buckets break the overview line."""
    if limit < 1:
        raise ValueError("Le nombre d'intervalles doit être positif.")
    if data.empty:
        return []
    values = data.to_numpy(dtype=float, na_value=np.nan)
    fraction = (
        np.zeros(len(data))
        if first == last
        else np.asarray((data.index - first) / (last - first), dtype=float).clip(0, 1)
    )
    finite = np.isfinite(values)
    if len(data) <= limit:
        return [
            [float(x), float(v), float(v), float(v)] if valid else [float(x), None, None, None]
            for x, v, valid in zip(fraction, values, finite, strict=True)
        ]

    bins = (fraction[finite] * limit).astype(int).clip(0, limit - 1)
    observations = values[finite]
    count = np.bincount(bins, minlength=limit)
    total = np.bincount(bins, weights=observations, minlength=limit)
    positions = np.bincount(bins, weights=fraction[finite], minlength=limit)
    low, high = np.full(limit, np.inf), np.full(limit, -np.inf)
    np.minimum.at(low, bins, observations)
    np.maximum.at(high, bins, observations)
    return [
        [
            float(positions[i] / count[i]),
            float(low[i]),
            float(high[i]),
            float(total[i] / count[i]),
        ]
        if count[i]
        else [(i + 0.5) / limit, None, None, None]
        for i in range(limit)
    ]


def brush_window(
    event: object, scope: str, first: datetime, last: datetime
) -> tuple[datetime, datetime] | None:
    if not isinstance(event, dict) or event.get("scope") != scope:
        return None
    lo, hi = event.get("start"), event.get("end")
    if not isinstance(lo, (int, float)) or not isinstance(hi, (int, float)):
        return None
    if isinstance(lo, bool) or isinstance(hi, bool) or not 0 <= lo <= hi <= 1:
        return None
    duration = last - first
    return first + duration * lo, first + duration * hi
