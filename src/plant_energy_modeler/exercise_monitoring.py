"""Frozen multivariate monitoring views, control limits and alarm episodes."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import Base64Bytes, Field, FiniteFloat, field_validator, model_validator

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ConfigurationError, PersistenceError
from plant_energy_modeler.exercise_pca import DiagnosticProjection, ExploratoryPCA
from plant_energy_modeler.exercise_predictive import PredictiveArtifact
from plant_energy_modeler.timebase import display_timestamps
from plant_energy_modeler.workbench import _atomic_write

LimitMethod = Literal["quantile", "sigma", "manual"]


def predicted_signal(model: PredictiveArtifact) -> str:
    method = {"pls": "PLS", "mlp": "RN", "ols": "OLS", "ridge": "Ridge", "xgboost": "XGBoost"}[
        model.kind
    ]
    return f"Prédit · {model.target} ({method})"


def measured_signal(name: str) -> str:
    return f"Mesuré · {name}"


class ControlLimit(StrictModel):
    name: str = Field(min_length=1, max_length=100)
    signal: str = Field(min_length=1)
    lower: FiniteFloat | None = None
    upper: FiniteFloat | None = None
    severity: Literal["Avertissement", "Alarme"] = "Alarme"
    method: LimitMethod = "manual"
    parameter: FiniteFloat | None = None

    @model_validator(mode="after")
    def check_interval(self) -> ControlLimit:
        if self.lower is None and self.upper is None:
            raise ValueError("Renseignez au moins une limite.")
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError("La limite basse dépasse la limite haute.")
        return self


class MonitoringView(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    name: str = Field(min_length=1, max_length=100)
    clock: str | None = None
    pca: ExploratoryPCA | None = None
    predictions: list[PredictiveArtifact] = Field(default_factory=list)
    measurements: list[str] = Field(default_factory=list)
    panels: list[str] = Field(default_factory=list)
    diagram: Base64Bytes | None = None
    limits: list[ControlLimit] = Field(default_factory=list)
    reference_rows: int = Field(ge=1)
    reference_range: str = Field(min_length=1)
    reference_source: str = Field(min_length=1)

    @field_validator("diagram")
    @classmethod
    def check_diagram(cls, value: bytes | None) -> bytes | None:
        if value is not None and (
            len(value) > 5_000_000 or not value.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff"))
        ):
            raise ValueError("Le schéma doit être un PNG ou un JPEG de moins de 5 Mo.")
        return value

    @model_validator(mode="after")
    def check_channels(self) -> MonitoringView:
        if self.pca is None and not self.predictions:
            raise ValueError("Ajoutez un modèle ACP ou un modèle prédictif.")
        names = [predicted_signal(model) for model in self.predictions]
        if len(names) != len(set(names)):
            raise ValueError("Le même type de modèle et la même cible figurent deux fois.")
        available = self.channels()
        if any(channel not in available for channel in self.panels):
            raise ValueError("Un graphique utilise un signal absent des modèles de cette vue.")
        if any(rule.signal not in available for rule in self.limits):
            raise ValueError("Une limite utilise un signal absent des modèles de cette vue.")
        if len({rule.name for rule in self.limits}) != len(self.limits):
            raise ValueError("Donnez un nom unique à chaque avertissement ou alarme.")
        return self

    def channels(self) -> list[str]:
        indicator_names = ["T²", "SPE"] if self.pca is not None else []
        measures = dict.fromkeys([*self.measurements, *(m.target for m in self.predictions)])
        return [
            *indicator_names,
            *map(measured_signal, measures),
            *map(predicted_signal, self.predictions),
        ]


@dataclass(frozen=True)
class MonitoringReadings:
    values: pd.DataFrame
    order: pd.Series
    pca: DiagnosticProjection | None
    invalid_times: int
    utc: bool


def ordered_readings(
    frame: pd.DataFrame, clock: str | None
) -> tuple[pd.DataFrame, pd.Series, bool]:
    """Preserve row identities, handle duplicate instants and sort only by the selected clock."""
    if not frame.index.is_unique:
        raise ConfigurationError(
            "Les identifiants des observations de surveillance doivent être uniques."
        )
    if clock is None:
        return frame, pd.Series(frame.index.to_numpy() + 1, index=frame.index), False
    if clock not in frame:
        raise ConfigurationError(f"Horodatage absent de la source ({clock}).")
    dates, utc = display_timestamps(frame[clock])
    ordered = pd.Series(dates, index=frame.index).dropna().sort_values(kind="stable")
    return frame.loc[ordered.index], ordered, utc


def evaluate_monitoring(view: MonitoringView, source: pd.DataFrame) -> MonitoringReadings:
    """Apply the saved models to fresh measurements, without recalibrating or imputing."""
    frame, order, utc = ordered_readings(source, view.clock)
    values = pd.DataFrame(index=frame.index)
    projection = None
    if view.pca is not None:
        missing = set(view.pca.variables).difference(frame)
        if missing:
            raise ConfigurationError(f"Variables ACP absentes ({', '.join(sorted(missing))}).")
        projection = view.pca.project(frame)
        values = values.join(projection.indicators[["T²", "SPE"]], how="left")
    for name in view.measurements:
        if name not in frame:
            raise ConfigurationError(f"Variable mesurée absente ({name}).")
        values[measured_signal(name)] = pd.to_numeric(frame[name], errors="coerce")
    for model in view.predictions:
        missing = set(model.predictors).difference(frame)
        if missing:
            raise ConfigurationError(f"Prédicteurs absents ({', '.join(sorted(missing))}).")
        if model.target in frame:
            values[measured_signal(model.target)] = pd.to_numeric(
                frame[model.target], errors="coerce"
            )
        else:
            values[measured_signal(model.target)] = np.nan
        values[predicted_signal(model)] = model.predict(frame)
    return MonitoringReadings(
        values.replace([np.inf, -np.inf], np.nan), order, projection, len(source) - len(frame), utc
    )


def calibrated_limit(
    signal: str,
    reference: pd.Series,
    method: Literal["quantile", "sigma"],
    parameter: float,
    *,
    sides: Literal["upper", "lower", "both"] = "upper",
) -> ControlLimit:
    values = reference.replace([np.inf, -np.inf], np.nan).dropna()
    if len(values) < 2:
        raise ConfigurationError(
            f"Au moins deux valeurs de référence sont nécessaires pour {signal}."
        )
    low: float
    high: float
    if method == "quantile":
        if not 0 < parameter < 1:
            raise ConfigurationError("Le quantile doit être compris entre zéro et un.")
        tail = (1 - parameter) / (2 if sides == "both" else 1)
        low, high = map(float, values.quantile([tail, 1 - tail]))
    else:
        if not np.isfinite(parameter) or parameter <= 0:
            raise ConfigurationError("Le multiplicateur des écarts-types doit être positif.")
        center, deviation = float(values.mean()), float(values.std(ddof=1))
        low, high = center - parameter * deviation, center + parameter * deviation
    return ControlLimit(
        name=f"Limite de {signal}",
        signal=signal,
        method=method,
        parameter=parameter,
        lower=None if sides == "upper" else low,
        upper=None if sides == "lower" else high,
    )


def alarm_episodes(readings: MonitoringReadings, rules: Sequence[ControlLimit]) -> pd.DataFrame:
    """Merge adjacent breaches per rule and direction, splitting on missing measurements."""
    records: list[dict[str, object]] = []
    for rule in rules:
        series = readings.values[rule.signal]
        for direction, threshold in (("Haute", rule.upper), ("Basse", rule.lower)):
            if threshold is None:
                continue
            outside = series.gt(threshold) if direction == "Haute" else series.lt(threshold)
            positions = np.flatnonzero(outside.to_numpy(dtype=bool))
            if not len(positions):
                continue
            for group in np.split(positions, np.flatnonzero(np.diff(positions) != 1) + 1):
                segment = series.iloc[group]
                extreme = segment.idxmax() if direction == "Haute" else segment.idxmin()
                records.append(
                    {
                        "Niveau": rule.severity,
                        "Règle": rule.name,
                        "Signal": rule.signal,
                        "Limite": threshold,
                        "Sens": direction,
                        "Début": readings.order.iloc[group[0]],
                        "Fin": readings.order.iloc[group[-1]],
                        "Points": len(group),
                        "Extrême": float(segment.loc[extreme]),
                        "Instant extrême": readings.order.loc[extreme],
                        "Ligne": int(extreme),
                    }
                )
    table = pd.DataFrame(records)
    return table.sort_values("Début", kind="stable").reset_index(drop=True) if len(table) else table


def save_monitoring(root: Path, view: MonitoringView) -> Path:
    name = hashlib.sha256(view.name.encode()).hexdigest()
    path = root / "monitoring" / f"{name}.json"
    _atomic_write(path, view.model_dump_json(indent=2).encode())
    return path


def saved_monitoring(root: Path) -> list[MonitoringView]:
    views: list[MonitoringView] = []
    for path in sorted((root / "monitoring").glob("*.json")):
        try:
            views.append(MonitoringView.model_validate_json(path.read_bytes()))
        except (OSError, ValueError) as exc:
            raise PersistenceError(f"Vue de surveillance illisible ({path.name}) : {exc}") from exc
    return sorted(views, key=lambda view: view.name.casefold())
