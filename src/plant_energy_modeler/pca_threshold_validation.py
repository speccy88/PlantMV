"""Out-of-sample evaluation of frozen limits using observed events when available."""

from __future__ import annotations

import numpy as np
import pandas as pd

from plant_energy_modeler.pca_episodes import episode_table
from plant_energy_modeler.pca_thresholds import PERCENTILES, PcaProtocol, empirical_limits


def threshold_sensitivity(
    protocol: PcaProtocol,
    calibration: pd.DataFrame,
    validation: pd.DataFrame,
    axis: pd.Series,
    campaign: pd.Series | None = None,
) -> pd.DataFrame:
    dates = pd.api.types.is_datetime64_any_dtype(axis)
    valid_axis = axis.reindex(validation.index).dropna()
    span = valid_axis.max() - valid_axis.min() if dates and len(valid_axis) else pd.NaT
    validation = validation.dropna()
    settings = [("Seuil actif", protocol.limits)]
    settings.extend((f"{p:g} %", empirical_limits(calibration, p)) for p in PERCENTILES)
    records = []
    for label, limits in settings:
        outside = validation.gt(limits)
        episodes = episode_table(validation, axis, limits, campaign=campaign)
        row = {
            "Réglage": label,
            "Seuil T²": limits["T²"],
            "Seuil SPE": limits["SPE"],
            "T² (%)": 100 * outside["T²"].mean(),
            "SPE (%)": 100 * outside["SPE"].mean(),
            "Au moins un (%)": 100 * outside.any(axis=1).mean(),
            "Épisodes": len(episodes),
        }
        if dates:
            row["Durée cumulée (h)"] = (
                episodes["Durée"].sum().total_seconds() / 3600 if len(episodes) else 0.0
            )
            row["Épisodes/jour de période"] = (
                len(episodes) / (span.total_seconds() / 86400)
                if pd.notna(span) and span.total_seconds() > 0
                else np.nan
            )
        records.append(row)
    return pd.DataFrame(records)


def event_detection_summary(
    validation: pd.DataFrame,
    labels: pd.Series,
    limits: pd.Series,
    axis: pd.Series,
    campaign: pd.Series | None = None,
) -> pd.DataFrame:
    """Pointwise false-positive rate and eventwise detection. Missing labels are ignored."""
    complete = validation.dropna()
    truth = labels.reindex(validation.index).dropna().astype(bool)
    scored_truth = truth.loc[truth.index.intersection(complete.index)]
    alarm = complete.loc[scored_truth.index].gt(limits).any(axis=1)
    real = pd.DataFrame({"T²": truth.astype(float), "SPE": 0.0}, index=truth.index)
    events = episode_table(real, axis, {"T²": 0.5, "SPE": 0.5}, campaign=campaign)
    dates = pd.api.types.is_datetime64_any_dtype(axis)
    delays = []
    assessed_events = 0
    for members in events["Lignes"]:
        if any(rowid in alarm.index for rowid in members):
            assessed_events += 1
        hits = [i for i, rowid in enumerate(members) if alarm.get(rowid, False)]
        if hits:
            delays.append(
                (axis.loc[members[hits[0]]] - axis.loc[members[0]]).total_seconds()
                if dates
                else hits[0]
            )
    fp = int((alarm & ~scored_truth).sum())
    negatives = int((~scored_truth).sum())
    return pd.DataFrame(
        [
            {
                "Épisodes réels": len(events),
                "Épisodes sans indicateur évaluable": len(events) - assessed_events,
                "Épisodes détectés": len(delays),
                "Détection des épisodes évaluables (%)": 100 * len(delays) / assessed_events
                if assessed_events
                else np.nan,
                "Détection des épisodes (%)": 100 * len(delays) / len(events)
                if len(events)
                else np.nan,
                "Observations négatives évaluées": negatives,
                "Négatifs sans indicateur évaluable": int((~truth).sum()) - negatives,
                "Faux positifs (observations)": fp,
                "Taux de faux positifs (%)": 100 * fp / negatives if negatives else np.nan,
                ("Délai médian (s)" if dates else "Délai médian (observations)"): float(
                    np.median(delays)
                )
                if delays
                else np.nan,
            }
        ]
    )
