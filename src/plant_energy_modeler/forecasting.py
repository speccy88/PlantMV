# ruff: noqa: RUF001
"""Evaluate a rolling-origin forecast on regular, complete windows of real observations."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import import_module
from threading import Lock
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import Field, field_validator

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.timebase import display_timestamps

type Matrix = NDArray[np.float64]
type Predictor = Callable[[Matrix, int], Matrix]
type Trainer = Callable[[Matrix, Matrix], Predictor]

# Torch's default CPU generator is process-wide. GRU and Chronos isolate their seeds together.
TORCH_RNG_LOCK = Lock()


class ForecastSettings(StrictModel):
    target: str = Field(min_length=1)
    time_column: str = Field(min_length=1)
    context_length: int = Field(default=48, ge=1)
    horizons: list[int] = Field(default_factory=lambda: [1, 6, 24], min_length=1)
    train_fraction: float = Field(default=0.75, gt=0, lt=1, allow_inf_nan=False)
    method: Literal["persistence", "gru", "foundation", "foundation_tuned"] = "persistence"
    tuning_max_windows: int = Field(default=64, ge=1, le=512)
    epochs: int = Field(default=12, ge=1)
    hidden_size: int = Field(default=16, ge=1)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)

    @field_validator("horizons")
    @classmethod
    def positive_unique_horizons(cls, values: list[int]) -> list[int]:
        if min(values) < 1 or len(values) != len(set(values)):
            raise ValueError("Les horizons doivent être des nombres de pas positifs et distincts.")
        return sorted(values)


@dataclass(frozen=True)
class ForecastTrainingAudit:
    """Selected source row positions stay in chronological training order."""

    candidate_windows: int
    eligible_windows: int
    used_windows: int
    context_length: int
    max_horizon: int
    first_context_time: pd.Timestamp
    last_label_time: pd.Timestamp
    origin_rows: tuple[int, ...]
    context_start_rows: tuple[int, ...]
    label_end_rows: tuple[int, ...]


@dataclass(frozen=True)
class ForecastResult:
    settings: ForecastSettings
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    cutoff: pd.Timestamp
    cadence: pd.Timedelta
    train_origins: int
    test_origins: int
    utc: bool
    training_audit: ForecastTrainingAudit | None = None


def _nominal_step(dates: pd.DatetimeIndex) -> pd.Timedelta:
    gaps = pd.Series(dates[1:] - dates[:-1]).value_counts()
    if gaps.empty or (len(gaps) > 1 and gaps.iloc[0] == gaps.iloc[1]):
        raise ConfigurationError(
            "La cadence ne peut pas être déterminée sur l’apprentissage. "
            "Utilisez une série échantillonnée à une fréquence régulière."
        )
    return pd.Timedelta(gaps.index[0])


def _eligible_origins(
    dates: pd.DatetimeIndex,
    values: Matrix,
    cadence: pd.Timedelta,
    context: int,
    horizons: NDArray[np.intp],
) -> NDArray[np.intp]:
    longest = int(horizons.max())
    origins = np.arange(context - 1, len(dates) - longest, dtype=np.intp)
    # Every timestamp from the first context value to the last requested target must
    # be on the original grid. Removing a row must never shorten a forecast horizon.
    irregular = np.r_[0, (dates[1:] - dates[:-1]) != cadence].cumsum()
    missing = np.r_[0, ~np.isfinite(values)].cumsum()
    first = origins - context + 1
    eligible = (irregular[origins + longest] == irregular[first]) & (
        missing[origins + 1] == missing[first]
    )
    for horizon in horizons:
        eligible &= np.isfinite(values[origins + horizon])
    return np.asarray(origins[eligible], dtype=np.intp)


def _gru_forecast(
    values: Matrix,
    split: int,
    train: NDArray[np.intp],
    test: NDArray[np.intp],
    horizons: NDArray[np.intp],
    settings: ForecastSettings,
) -> Matrix:
    try:
        torch = import_module("torch")
    except (ImportError, OSError) as exc:
        raise ConfigurationError(
            "Pour utiliser le GRU sur CPU, installez PyTorch avec "
            "« uv sync --extra ui --extra torch »."
        ) from exc
    calibration = values[:split]
    calibration = calibration[np.isfinite(calibration)]
    center = float(calibration.mean())
    scale = float(calibration.std()) or 1.0
    normalized = (values - center) / scale
    # A strided view shares the one-dimensional series and only the active batch is materialized.
    series = torch.as_tensor(normalized, dtype=torch.float32, device="cpu")
    contexts = series.unfold(0, settings.context_length, 1)
    offsets = torch.as_tensor(horizons, dtype=torch.long, device="cpu")

    def input_batch(indices: NDArray[np.intp]) -> object:
        batch = contexts[indices - settings.context_length + 1].unsqueeze(-1)
        if not torch.isfinite(batch).all():
            raise ConfigurationError("Les mesures dépassent la plage numérique du GRU.")
        return batch

    with TORCH_RNG_LOCK, torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(settings.seed)
        recurrent = torch.nn.GRU(1, settings.hidden_size, batch_first=True, device="cpu")
        head = torch.nn.Linear(settings.hidden_size, len(horizons), device="cpu")
        optimizer = torch.optim.Adam([*recurrent.parameters(), *head.parameters()], lr=0.003)
        for _ in range(settings.epochs):
            for block in range(0, len(train), 64):
                optimizer.zero_grad()
                origins = train[block : block + 64]
                _, hidden = recurrent(input_batch(origins))
                targets = series[torch.as_tensor(origins)[:, None] + offsets]
                loss = torch.nn.functional.mse_loss(head(hidden[-1]), targets)
                if not torch.isfinite(loss):
                    raise ConfigurationError(
                        "L’entraînement du GRU a produit une erreur non finie."
                    )
                loss.backward()
                optimizer.step()
        recurrent.eval()
        head.eval()
        predictions = []
        with torch.inference_mode():
            for block in range(0, len(test), 128):
                _, hidden = recurrent(input_batch(test[block : block + 128]))
                predictions.append(head(hidden[-1]).numpy().astype(np.float64))
    return np.concatenate(predictions) * scale + center


@dataclass(frozen=True)
class _Series:
    all_dates: pd.DatetimeIndex
    dates: pd.DatetimeIndex
    rows: NDArray[np.intp]
    values: Matrix
    utc: bool


def _ordered_series(
    frame: pd.DataFrame, settings: ForecastSettings, source_rows: Sequence[int] | pd.Index | None
) -> _Series:
    if settings.time_column == settings.target or not {
        settings.time_column,
        settings.target,
    } <= set(frame):
        raise ConfigurationError(
            "Choisissez une colonne de dates et une cible numérique distinctes."
        )
    dtype = frame[settings.target].dtype
    if (
        not pd.api.types.is_numeric_dtype(dtype)
        or pd.api.types.is_bool_dtype(dtype)
        or pd.api.types.is_complex_dtype(dtype)
    ):
        raise ConfigurationError("La cible de prévision doit être une mesure numérique.")
    if source_rows is None:
        rows = np.arange(len(frame), dtype=np.intp)
    else:
        source = pd.Index(source_rows)
        if (
            not pd.api.types.is_integer_dtype(source.dtype)
            or source.has_duplicates
            or source.hasnans
            or (len(source) and (source.min() < 0 or source.max() >= len(frame)))
        ):
            raise ConfigurationError("Les identifiants des lignes source sont invalides.")
        rows = source.to_numpy(dtype=np.intp)
    all_dates, utc = display_timestamps(frame[settings.time_column])
    if utc:
        # Keep the UTC offset in exported origin and target timestamps, including across DST.
        all_dates = all_dates.tz_localize("UTC")
    rows = rows[all_dates[rows].notna()]
    rows = rows[np.argsort(all_dates[rows], kind="stable")]
    dates = all_dates[rows]
    if dates.has_duplicates:
        raise ConfigurationError(
            "La prévision exige une seule observation par horodatage. Agrégez les dates en double."
        )
    values = frame[settings.target].iloc[rows].to_numpy(dtype=np.float64, na_value=np.nan)
    if not len(dates):
        raise ConfigurationError("Aucune observation datée ne reste dans le périmètre choisi.")
    return _Series(all_dates, dates, rows, values, utc)


def _fit_foundation(
    series: _Series,
    historical_count: int,
    origins: NDArray[np.intp],
    settings: ForecastSettings,
    trainer: Trainer | None,
) -> tuple[Predictor, ForecastTrainingAudit]:
    """Build consecutive-label training windows only from the allowed history prefix."""
    if trainer is None:
        raise ConfigurationError("Chargez le modèle de fondation à ajuster avant l’apprentissage.")
    history = series.values[:historical_count]
    horizon = max(settings.horizons)
    context = settings.context_length
    # The evaluation cohort only requires the requested output steps. Fine-tuning also
    # supervises each intervening step, which must be finite even when it is not scored.
    missing = np.r_[0, ~np.isfinite(history)].cumsum()
    eligible = origins[missing[origins + horizon + 1] == missing[origins + 1]]
    if not len(eligible):
        raise ConfigurationError(
            "Le réentraînement exige au moins une fenêtre historique complète, avec des mesures "
            "finies à tous les pas jusqu’au dernier horizon."
        )
    if len(eligible) <= settings.tuning_max_windows:
        selected = eligible
    elif settings.tuning_max_windows == 1:
        selected = eligible[-1:]
    else:
        positions = np.linspace(0, len(eligible) - 1, settings.tuning_max_windows, dtype=np.intp)
        selected = eligible[positions]
    starts = selected - context + 1
    ends = selected + horizon
    # Index the strided views after sampling. The trainer receives detached arrays of
    # at most tuning_max_windows real examples; the original series stays untouched.
    inputs = np.lib.stride_tricks.sliding_window_view(history, context)[starts]
    targets = np.lib.stride_tricks.sliding_window_view(history, horizon)[selected + 1]
    trained = trainer(inputs, targets)
    if not callable(trained):
        raise ConfigurationError("Le réentraînement n’a pas renvoyé de modèle de prévision.")
    audit = ForecastTrainingAudit(
        candidate_windows=len(origins),
        eligible_windows=len(eligible),
        used_windows=len(selected),
        context_length=context,
        max_horizon=horizon,
        first_context_time=series.dates[starts[0]],
        last_label_time=series.dates[ends[-1]],
        origin_rows=tuple(map(int, series.rows[selected])),
        context_start_rows=tuple(map(int, series.rows[starts])),
        label_end_rows=tuple(map(int, series.rows[ends])),
    )
    return trained, audit


def _model_predictions(
    settings: ForecastSettings,
    predictor: Predictor | None,
    values: Matrix,
    split: int,
    train: NDArray[np.intp],
    test: NDArray[np.intp],
    horizons: NDArray[np.intp],
) -> Matrix:
    if settings.method == "persistence":
        predicted = np.broadcast_to(values[test, None], (len(test), len(horizons)))
    elif settings.method == "gru":
        predicted = _gru_forecast(values, split, train, test, horizons, settings)
    else:
        if predictor is None:
            raise ConfigurationError("Chargez le modèle de fondation avant de lancer la prévision.")
        windows = np.lib.stride_tricks.sliding_window_view(values, settings.context_length)
        blocks = []
        for offset in range(0, len(test), 32):
            indices = test[offset : offset + 32] - settings.context_length + 1
            future = np.asarray(predictor(windows[indices], int(horizons[-1])), dtype=np.float64)
            if future.shape != (len(indices), horizons[-1]):
                raise ConfigurationError(
                    "Le modèle de fondation a renvoyé des dimensions de prévision inattendues."
                )
            blocks.append(future[:, horizons - 1])
        predicted = np.concatenate(blocks)
    if not np.isfinite(predicted).all():
        raise ConfigurationError("Le modèle a produit des prévisions manquantes ou non finies.")
    return predicted


def evaluate_forecast(
    frame: pd.DataFrame,
    settings: ForecastSettings,
    *,
    predictor: Predictor | None = None,
    trainer: Trainer | None = None,
    source_rows: Sequence[int] | pd.Index | None = None,
) -> ForecastResult:
    """Issue each forecast from its observed past and evaluate all horizons on shared origins.

    source_rows contains zero-based positions in the original frame. Gaps, omitted source rows
    and invalid observations are never interpolated. An external predictor must forecast each
    batch member independently, from that context alone, at steps 1 through max(horizons).
    """
    series = _ordered_series(frame, settings, source_rows)
    dates, rows, values = series.dates, series.rows, series.values
    split = int(len(dates) * settings.train_fraction)
    if split < 2 or split >= len(dates):
        raise ConfigurationError(
            "Les périodes d’apprentissage et d’évaluation manquent d’observations datées."
        )
    cutoff = dates[split]
    # Determine the source cadence before the test starts, including timestamps hidden by filters.
    cadence = _nominal_step(series.all_dates[series.all_dates < cutoff].unique().sort_values())
    if settings.context_length + max(settings.horizons) > len(dates):
        raise ConfigurationError("La série datée est trop courte pour ce contexte et ces horizons.")
    horizons = np.asarray(settings.horizons, dtype=np.intp)
    origins = _eligible_origins(dates, values, cadence, settings.context_length, horizons)
    train = origins[origins + horizons[-1] < split]
    # The final training timestamp may serve as first origin. Training labels stop before split.
    test = origins[origins >= split - 1]
    if not len(train) or not len(test):
        raise ConfigurationError(
            "Il faut au moins une origine complète en apprentissage et en évaluation. "
            "Vérifiez les dates, les mesures, la longueur du contexte et les horizons."
        )
    measured = values[test[:, None] + horizons]
    baseline = np.broadcast_to(values[test, None], measured.shape)
    training_audit = None
    if settings.method == "foundation_tuned":
        predictor, training_audit = _fit_foundation(series, split, train, settings, trainer)
    predicted = _model_predictions(settings, predictor, values, split, train, test, horizons)
    origin = np.repeat(test, len(horizons))
    horizon = np.tile(horizons, len(test))
    predictions = pd.DataFrame(
        {
            "Horizon": horizon,
            "Date origine": dates[origin],
            "Date cible": dates[origin + horizon],
            "Ligne origine": rows[origin],
            "Ligne cible": rows[origin + horizon],
            "Mesuré": measured.ravel(),
            "Prévu": predicted.ravel(),
            "Persistance": baseline.ravel(),
        }
    )
    error = predicted - measured
    reference_error = baseline - measured
    metrics = pd.DataFrame(
        {
            "Horizon": horizons,
            "Origines": len(test),
            "MAE": np.mean(abs(error), axis=0),
            "RMSE": np.sqrt(np.mean(np.square(error), axis=0)),
            "Biais": np.mean(-error, axis=0),
            "MAE persistance": np.mean(abs(reference_error), axis=0),
            "RMSE persistance": np.sqrt(np.mean(np.square(reference_error), axis=0)),
        }
    )
    return ForecastResult(
        settings,
        predictions,
        metrics,
        cutoff,
        cadence,
        len(train),
        len(test),
        series.utc,
        training_audit,
    )


def forecast_next(
    frame: pd.DataFrame,
    settings: ForecastSettings,
    *,
    predictor: Predictor | None = None,
    trainer: Trainer | None = None,
    source_rows: Sequence[int] | pd.Index | None = None,
) -> pd.DataFrame:
    """Forecast selected horizons beyond the final observed timestamp, without future targets."""
    series = _ordered_series(frame, settings, source_rows)
    dates, values = series.dates, series.values
    origin = dates[-1]
    cadence = _nominal_step(series.all_dates[series.all_dates <= origin].unique().sort_values())
    context = settings.context_length
    tail = dates[-context:]
    if (
        len(tail) != context
        or not np.isfinite(values[-context:]).all()
        or not ((tail[1:] - tail[:-1]) == cadence).all()
    ):
        raise ConfigurationError(
            "Le dernier contexte est incomplet : il faut des dates consécutives à la cadence "
            "historique et une mesure finie à chaque pas."
        )
    horizons = np.asarray(settings.horizons, dtype=np.intp)
    train = np.empty(0, dtype=np.intp)
    if settings.method in {"gru", "foundation_tuned"}:
        if context + int(horizons[-1]) <= len(dates):
            train = _eligible_origins(dates, values, cadence, context, horizons)
        if not len(train) and settings.method == "gru":
            raise ConfigurationError("Aucune fenêtre historique complète pour entraîner le GRU.")
    try:
        target_dates = [origin + cadence * int(h) for h in horizons]
    except (OverflowError, ValueError) as exc:
        raise ConfigurationError(
            "L’horizon dépasse les dates représentables à cette cadence."
        ) from exc
    training_audit = None
    if settings.method == "foundation_tuned":
        predictor, training_audit = _fit_foundation(series, len(dates), train, settings, trainer)
    predicted = _model_predictions(
        settings,
        predictor,
        values,
        len(dates),
        train,
        np.array([len(dates) - 1]),
        horizons,
    )[0]
    result = pd.DataFrame(
        {
            "Horizon": horizons,
            "Date origine": origin,
            "Date cible": target_dates,
            "Ligne origine": int(series.rows[-1]),
            "Prévu": predicted,
            "Persistance": values[-1],
        }
    )
    result.attrs["utc"] = series.utc
    result.attrs["cadence"] = cadence
    if training_audit is not None:
        result.attrs["training_audit"] = training_audit
    return result
