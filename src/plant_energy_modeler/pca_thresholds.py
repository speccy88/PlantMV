# ruff: noqa: RUF001
"""Frozen assessment populations and empirical comparison limits for a fitted PCA."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import Field, FiniteFloat, model_validator

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.exercise_monitoring import calibrated_limit

INDICATORS = ("T²", "SPE")
PERCENTILES = (90.0, 95.0, 97.5, 99.0, 99.5, 99.9)
REGIONS = (
    "Aucun dépassement",
    "Déplacement dans le modèle",
    "Erreur de reconstruction élevée",
    "Déplacement et erreur de reconstruction",
)


class PcaProtocol(StrictModel):
    """Source row IDs remain fixed when a view, selection or group's membership changes."""

    calibration_scope: str
    validation_scope: str
    analysis_scope: str
    calibration_rows: list[int] = Field(min_length=2)
    validation_rows: list[int]
    analysis_rows: list[int] = Field(min_length=1)
    method: Literal["quantile", "manual"] = "quantile"
    percentile: FiniteFloat = Field(default=95.0, gt=0, lt=100)
    t2_limit: FiniteFloat = Field(ge=0)
    spe_limit: FiniteFloat = Field(ge=0)

    @property
    def limits(self) -> pd.Series:
        return pd.Series([self.t2_limit, self.spe_limit], index=INDICATORS, dtype=float)

    @model_validator(mode="after")
    def check_scopes(self) -> PcaProtocol:
        for rows in (self.calibration_rows, self.validation_rows, self.analysis_rows):
            if len(set(rows)) != len(rows) or any(row < 0 for row in rows):
                raise ValueError("Les identifiants d’observation doivent être uniques et positifs.")
        if set(self.calibration_rows).intersection(self.validation_rows):
            raise ValueError("La validation doit être indépendante de la calibration.")
        return self


def empirical_limits(calibration: pd.DataFrame, percentile: float) -> pd.Series:
    """Use the same linear empirical quantile as the monitoring workbench."""
    return pd.Series(
        {
            name: calibrated_limit(name, calibration[name], "quantile", percentile / 100).upper
            for name in INDICATORS
        },
        dtype=float,
    )


def assessment_protocol(
    indicators: pd.DataFrame,
    training: pd.Index,
    calibration: pd.Index,
    validation: pd.Index,
    analysis: pd.Index,
    *,
    calibration_scope: str,
    validation_scope: str,
    analysis_scope: str,
    same_calibration: bool = False,
    percentile: float = 95.0,
) -> PcaProtocol:
    if not same_calibration and len(training.intersection(calibration)):
        raise ConfigurationError(
            "La calibration indépendante contient des observations d’apprentissage. "
            "Choisissez des ensembles disjoints ou calibrez explicitement sur l’apprentissage."
        )
    if len(validation.intersection(training.union(calibration))):
        raise ConfigurationError(
            "La validation contient des observations d’apprentissage ou de calibration."
        )
    if not len(analysis):
        raise ConfigurationError("L’ensemble à analyser est vide.")
    limits = empirical_limits(indicators.reindex(calibration), percentile)
    return PcaProtocol(
        calibration_scope=calibration_scope,
        validation_scope=validation_scope,
        analysis_scope=analysis_scope,
        calibration_rows=calibration.tolist(),
        validation_rows=validation.tolist(),
        analysis_rows=analysis.tolist(),
        percentile=percentile,
        t2_limit=limits["T²"],
        spe_limit=limits["SPE"],
    )


def indicator_regions(indicators: pd.DataFrame, limits: pd.Series) -> pd.Series:
    """Two strict upper limits; equality is inside and unavailable rows are unclassified."""
    values = indicators.loc[:, list(INDICATORS)].replace([np.inf, -np.inf], np.nan).dropna()
    codes = values["T²"].gt(limits["T²"]).astype(int) + 2 * values["SPE"].gt(limits["SPE"])
    return codes.map(dict(enumerate(REGIONS))).reindex(indicators.index)


def percentile_at(reference: pd.Series, measurement: float) -> float:
    """Empirical CDF in percent, counting ties among observations at or below the value."""
    finite = reference[np.isfinite(reference)]
    return float(finite.le(measurement).mean() * 100) if np.isfinite(measurement) else np.nan


def indicator_summary(
    data: pd.DataFrame, reference: pd.DataFrame, limits: pd.Series
) -> pd.DataFrame:
    records = []
    for name in INDICATORS:
        calibration = reference[name].dropna()
        evaluated = data[name].dropna()
        above = evaluated.gt(limits[name])
        records.append(
            {
                "Indicateur": name,
                "Seuil": limits[name],
                "Calibration évaluée": len(calibration),
                "Calibration au-dessus": int(calibration.gt(limits[name]).sum()),
                "Analyse évaluée": len(evaluated),
                "Analyse au-dessus": int(above.sum()),
                "Analyse au-dessus (%)": 100 * above.mean(),
                "Analyse non évaluable": len(data) - len(evaluated),
            }
        )
    return pd.DataFrame(records)
