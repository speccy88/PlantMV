"""Equal-width measurement histograms and descriptive statistics for the same observations."""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MeasurementDistribution:
    histogram: pd.DataFrame
    statistics: pd.DataFrame
    shared_observations: bool = False


def _edges(values: np.ndarray, bins: int) -> np.ndarray:
    lo, hi = float(np.min(values)), float(np.max(values))
    # A constant series still has a readable axis. At floating-point precision,
    # widen a near-constant range enough to keep every pair of boundaries distinct.
    min_span = math.ulp(max(abs(lo), abs(hi))) * bins * 4
    if hi - lo < min_span or lo == hi:
        padding = max(0.5, abs(lo) * 0.01) if lo == hi else min_span
        largest = float(np.finfo(float).max)
        lo = max(-largest, lo - padding)
        hi = min(largest, hi + padding)
    fractions = np.linspace(0, 1, bins + 1)
    return lo * (1 - fractions) + hi * fractions


def descriptive_statistics(values: pd.Series) -> dict[str, float]:
    """Summarize an already filtered, non-empty series of finite measurements."""
    median = float(values.median())
    return {
        "Minimum": float(values.min()),
        "Maximum": float(values.max()),
        "Moyenne": float(values.mean()),
        "Écart-type": float(values.std(ddof=1)),
        "Médiane": median,
        "Écart médian absolu": float((values - median).abs().median()),
        "Variance": float(values.var(ddof=1)),
    }


def _distinct_label(label: str, used: set[str]) -> str:
    name = label
    suffix = 1
    while name in used:
        suffix += 1
        name = f"{label} ({suffix})"
    return name


def measurement_distribution(
    values: pd.Series, labels: pd.Series | None, bins: int, *, group_names: Collection[str] = ()
) -> MeasurementDistribution:
    """Pair values with one name or a collection of names per observation, positionally."""
    if not 1 <= bins <= 250:
        raise ValueError("Le nombre de classes doit être compris entre 1 et 250.")
    if labels is not None and len(labels) != len(values):
        raise ValueError("Le nombre de groupes et de mesures doit correspondre.")
    numeric = values.to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(numeric)
    if not valid.any():
        return MeasurementDistribution(pd.DataFrame(), pd.DataFrame())
    finite = pd.Series(numeric[valid], name="valeur")
    shared = False
    if labels is not None:
        names = labels.iloc[valid].reset_index(drop=True).explode().astype("string")
        shared = names.index.has_duplicates
        ungrouped = _distinct_label("Sans groupe", set(group_names).union(names.dropna().tolist()))
        data = finite.to_frame().join(names.fillna(ungrouped).rename("groupe"))
    else:
        data = finite.to_frame().assign(groupe="Période affichée")

    edges = _edges(finite.to_numpy(), bins)
    histograms = []
    summary = []
    if labels is not None:
        total = _distinct_label("Ensemble des observations", set(data["groupe"]))
        summary.append({"Groupe": total, "Effectif": len(finite), **descriptive_statistics(finite)})
    for group, measurements in data.groupby("groupe", sort=False)["valeur"]:
        counts, _ = np.histogram(measurements.to_numpy(), bins=edges)
        histograms.append(
            pd.DataFrame(
                {
                    "Groupe": group,
                    "Borne inférieure": edges[:-1],
                    "Borne supérieure": edges[1:],
                    "Effectif": counts,
                }
            )
        )
        summary.append(
            {
                "Groupe": str(group),
                "Effectif": len(measurements),
                **descriptive_statistics(measurements),
            }
        )
    return MeasurementDistribution(
        pd.concat(histograms, ignore_index=True), pd.DataFrame(summary), shared_observations=shared
    )
