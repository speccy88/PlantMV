# ruff: noqa: RUF001
"""Evaluate or issue Granite TTM forecasts using aligned historical sensor channels."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import Field, model_validator

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.forecasting import nominal_time_step, ordered_target_series
from plant_energy_modeler.granite_forecast import GRANITE_CONTEXT_LENGTH, GRANITE_HORIZON_LIMIT

type Tensor = NDArray[np.float64]
type ChannelForecast = Callable[[Tensor, int], Tensor]
type ChannelTrainer = Callable[[Tensor, Tensor], ChannelForecast]
CONTEXT = GRANITE_CONTEXT_LENGTH
BASE = "Granite TTM R2"
TUNED = "Granite TTM R2 ajusté"


class MultichannelSettings(StrictModel):
    time_column: str
    targets: list[str] = Field(min_length=1)
    inputs: list[str] = Field(default_factory=list)
    run_column: str | None = None
    horizons: list[int] = Field(default_factory=lambda: [1, 6, 24], min_length=1)
    train_fraction: float = Field(default=0.75, gt=0, lt=1)
    max_training_windows: int = Field(default=32, ge=1, le=512)

    @model_validator(mode="after")
    def validate_columns(self) -> MultichannelSettings:
        roles = [self.time_column, *self.targets, *self.inputs]
        if self.run_column is not None:
            roles.append(self.run_column)
        if len(set(roles)) != len(roles) or len(self.targets) + len(self.inputs) < 2:
            raise ValueError("Choisissez au moins deux canaux distincts et un rôle par colonne.")
        if (
            min(self.horizons) < 1
            or max(self.horizons) > GRANITE_HORIZON_LIMIT
            or len(set(self.horizons)) != len(self.horizons)
        ):
            raise ValueError("Choisissez des horizons distincts compris entre 1 et 96 pas.")
        return self


@dataclass(frozen=True)
class MultichannelResult:
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    cadence: pd.Timedelta
    cutoff: pd.Timestamp | None
    candidate_origins: int
    used_origins: int
    available_training_windows: int
    used_training_windows: int
    last_training_target: pd.Timestamp | None


def run_multichannel(
    frame: pd.DataFrame,
    settings: MultichannelSettings,
    *,
    source_rows: Sequence[int] | pd.Index | None = None,
    predictor: ChannelForecast | None = None,
    trainer: ChannelTrainer | None = None,
    future: bool = False,
) -> MultichannelResult:
    """Both evaluation and future inference receive only the 512 observations through issuance."""
    if trainer is not None and predictor is None:
        raise ConfigurationError(
            "Chargez aussi Granite d’origine pour comparer le décodeur ajusté."
        )
    channels = [*settings.targets, *settings.inputs]
    if set(channels).difference(frame) or (
        settings.run_column and settings.run_column not in frame
    ):
        raise ConfigurationError("Une colonne sélectionnée est absente de la source.")
    series = ordered_target_series(frame, settings.targets[0], settings.time_column, source_rows)
    dates = series.dates
    split = len(dates) if future else int(len(dates) * settings.train_fraction)
    if split < 2:
        raise ConfigurationError("La période d’apprentissage contient trop peu de dates.")
    history_dates = series.all_dates[series.all_dates <= dates[split - 1]]
    cadence = nominal_time_step(history_dates.unique().sort_values())
    lengths = np.array(sorted(settings.horizons), dtype=np.intp)
    h = int(lengths[-1])
    if len(dates) < CONTEXT + (0 if future else h):
        raise ConfigurationError("Il faut 512 pas de contexte suivis des horizons à évaluer.")
    valid = frame.iloc[series.rows]
    x = valid[channels].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    n_targets = len(settings.targets)
    y = x[:, :n_targets]
    bad_input = ~np.isfinite(x).all(axis=1)
    breaks = np.r_[False, (dates[1:] - dates[:-1]) != cadence]
    if settings.run_column:
        runs = valid[settings.run_column].reset_index(drop=True)
        bad_input |= runs.isna().to_numpy()
        breaks |= runs.ne(runs.shift()).fillna(True).to_numpy(dtype=bool)
    discontinuities = breaks.cumsum()
    missing = np.r_[0, bad_input].cumsum()
    origins = np.arange(CONTEXT - 1, len(dates), dtype=np.intp)
    begin = origins - CONTEXT + 1
    good_history = (discontinuities[origins] == discontinuities[begin]) & (
        missing[origins + 1] == missing[begin]
    )
    complete_context = origins[good_history]
    available = complete_context[complete_context + h < len(dates)]
    available = available[discontinuities[available + h] == discontinuities[available]]

    missing_target = np.r_[0, ~np.isfinite(y).all(axis=1)].cumsum()
    train = available[
        (available + h < split)
        & (missing_target[available + h + 1] == missing_target[available + 1])
    ]
    if future:
        test = complete_context[complete_context == len(dates) - 1]
        candidates = 1
    else:
        test = available[available >= split - 1]
        for horizon in lengths:
            test = test[np.isfinite(y[test + horizon]).all(axis=1)]
        candidates = max(0, len(dates) - h - max(split - 1, CONTEXT - 1))
    if not len(test):
        raise ConfigurationError(
            "Aucune origine admissible. Vérifiez les 512 pas consécutifs, les canaux, "
            "la campagne et la disponibilité des cibles aux horizons choisis."
        )
    # Strided views share storage. Only the selected training windows or inference minibatch copy.
    windows = np.moveaxis(np.lib.stride_tricks.sliding_window_view(x, CONTEXT, axis=0), -1, 1)
    models = {BASE: predictor} if predictor is not None else {}
    selected = np.empty(0, dtype=np.intp)
    if trainer is not None:
        if not len(train):
            raise ConfigurationError(
                "Aucune fenêtre complète pour ajuster le décodeur avant la coupure."
            )
        count = min(settings.max_training_windows, len(train))
        positions = (
            np.linspace(0, len(train) - 1, count, dtype=np.intp) if count > 1 else np.array([-1])
        )
        selected = train[positions]
        label_windows = np.moveaxis(np.lib.stride_tricks.sliding_window_view(y, h, axis=0), -1, 1)
        models[TUNED] = trainer(windows[selected - CONTEXT + 1], label_windows[selected + 1])

    rows = np.repeat(test, len(lengths) * n_targets)
    lead = np.tile(np.repeat(lengths, n_targets), len(test))
    target_idx = np.tile(np.arange(n_targets), len(test) * len(lengths))
    table = pd.DataFrame(
        {
            "Date origine": dates[rows],
            "Ligne origine": series.rows[rows],
            "Horizon": lead,
            "Date cible": dates[rows] + lead * cadence,
            "Cible": np.array(settings.targets)[target_idx],
        }
    )
    if not future:
        table["Mesure"] = y[rows + lead, target_idx]
        table["Ligne cible"] = series.rows[rows + lead]
    forecasts = [table.assign(Méthode="Persistance", Prévision=y[rows, target_idx])]
    for name, model in models.items():
        blocks = []
        for start in range(0, len(test), 16):
            block = test[start : start + 16]
            values = np.asarray(model(windows[block - CONTEXT + 1], h), dtype=float)
            if values.shape != (len(block), h, n_targets) or not np.isfinite(values).all():
                raise ConfigurationError(
                    "La sortie multicanale contient des dimensions ou valeurs invalides."
                )
            blocks.append(values[:, lengths - 1, :].ravel())
        forecasts.append(table.assign(Méthode=name, Prévision=np.concatenate(blocks)))
    predictions = pd.concat(forecasts, ignore_index=True)
    metrics = pd.DataFrame()
    if not future:
        predictions["Erreur"] = predictions["Prévision"] - predictions["Mesure"]
        metrics = (
            predictions.groupby(["Cible", "Horizon", "Méthode"], sort=False)
            .agg(
                Origines=("Erreur", "size"),
                MAE=("Erreur", lambda v: v.abs().mean()),
                RMSE=("Erreur", lambda v: np.sqrt(np.mean(v**2))),
                **{"Biais (prévision − mesure)": ("Erreur", "mean")},
            )
            .reset_index()
        )
    return MultichannelResult(
        predictions,
        metrics,
        cadence,
        None if future else dates[split],
        candidates,
        len(test),
        len(train),
        len(selected),
        dates[selected[-1] + h] if len(selected) else None,
    )
