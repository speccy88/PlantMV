# ruff: noqa: RUF001
"""Direct multi-horizon regressions using only measurements published by the issue time."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal
from typing import Annotated, Literal, Self
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import Field, model_validator
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.forecast_baselines import seasonal_error_scale
from plant_energy_modeler.forecasting import nominal_time_step, ordered_target_series
from plant_energy_modeler.predictive_booster import make_booster

type TimestampConvention = Literal["instant", "start", "end"]
type FloatArray = NDArray[np.float64]
type DirectMethod = Literal["OLS", "PLS", "Ridge", "Elastic Net", "XGBoost"]
type Nonnegative = Annotated[int, Field(ge=0, strict=True)]
type Positive = Annotated[int, Field(ge=1, strict=True)]
TARGET_ONLY = "Historique de la cible"
WITH_PROCESS = "Historiques de la cible et du procédé"


class ProcessForecastSettings(StrictModel):
    target: str
    clock: str
    predictors: list[str] = Field(min_length=1)
    lags: list[Nonnegative] = Field(default_factory=lambda: [0, 1], min_length=1)
    horizons: list[Positive] = Field(default_factory=lambda: [1, 6, 24], min_length=1)
    delay_minutes: dict[str, Annotated[float, Field(ge=0, allow_inf_nan=False)]] = Field(
        default_factory=dict
    )
    stamp: TimestampConvention = "instant"
    calendar: bool = False
    calendar_timezone: str = "UTC"
    rolling_window: Positive = 1
    methods: list[DirectMethod] = Field(default=["OLS", "Ridge"], min_length=1)
    validation_fraction: float = Field(0.2, gt=0, lt=1, allow_inf_nan=False)
    test_fraction: float = Field(0.2, gt=0, lt=1, allow_inf_nan=False)
    validation_folds: int = Field(1, ge=1, le=12)
    validation_dates: list[str] = Field(default_factory=list)
    test_date: str | None = None
    test_end: str | None = None
    seasonal_period: Positive = 24
    pls_components: Positive = 2
    alpha: float = Field(0.1, gt=0, allow_inf_nan=False)
    l1_ratio: float = Field(0.5, gt=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_fields(self) -> Self:
        if self.calendar:
            try:
                ZoneInfo(self.calendar_timezone)
            except (ValueError, ZoneInfoNotFoundError) as exc:
                raise ValueError("Le fuseau du calendrier doit être une zone IANA valide.") from exc
        signals = [self.target, *self.predictors]
        if self.clock in signals or len(set(signals)) != len(signals):
            raise ValueError("Horodatage, cible et variables de procédé doivent être distincts.")
        if not set(self.delay_minutes).issubset(signals):
            raise ValueError("Un délai de publication concerne une variable absente.")
        if any(len(set(items)) != len(items) for items in (self.lags, self.horizons, self.methods)):
            raise ValueError("Les retards, horizons et méthodes doivent être sans doublon.")
        if bool(self.validation_dates) != bool(self.test_date):
            raise ValueError("Indiquez les débuts de validation et de test ensemble.")
        if self.test_end and not self.test_date:
            raise ValueError("Indiquez le début du test avec sa fin exclusive.")
        if not self.validation_dates and self.validation_fraction + self.test_fraction >= 1:
            raise ValueError("Réservez une période initiale pour l’apprentissage.")
        return self


@dataclass(frozen=True)
class ProcessForecastResult:
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    folds: pd.DataFrame
    features: pd.DataFrame
    cadence: pd.Timedelta


def _publication_delay(minutes: float) -> pd.Timedelta:
    # The clock resolves nanoseconds. A sub-nanosecond release must not become available early.
    ns = (Decimal(str(minutes)) * 60_000_000_000).to_integral_value(rounding=ROUND_CEILING)
    if ns > pd.Timedelta.max.value:
        raise ConfigurationError("Le délai de publication dépasse la durée représentable.")
    return pd.Timedelta(np.timedelta64(int(ns), "ns"))


def _cutoff(text: str, dates: pd.DatetimeIndex) -> pd.Timestamp:
    stamp = pd.Timestamp(text)
    if pd.isna(stamp):
        raise ConfigurationError("Une date de coupure est vide.")
    if dates.tz is not None:
        return stamp.tz_localize(dates.tz) if stamp.tzinfo is None else stamp.tz_convert(dates.tz)
    if stamp.tzinfo is not None:
        raise ConfigurationError("Utilisez des coupures sans fuseau pour ces dates source.")
    return stamp


def _boundaries(dates: pd.DatetimeIndex, cfg: ProcessForecastSettings) -> pd.DatetimeIndex:
    if cfg.test_date is not None:
        bounds = pd.DatetimeIndex(
            [_cutoff(text, dates) for text in [*cfg.validation_dates, cfg.test_date]]
        )
    else:
        n = len(dates)
        test = min(n - 1, int(round(n * (1 - cfg.test_fraction), 10)))
        start = int(round(n * (1 - cfg.test_fraction - cfg.validation_fraction), 10))
        indices = np.linspace(start, test, cfg.validation_folds + 1, dtype=int)
        bounds = dates[indices]
    if (
        dates[0] >= bounds[0]
        or bounds[-1] > dates[-1]
        or bounds.has_duplicates
        or not bounds.is_monotonic_increasing
    ):
        raise ConfigurationError(
            "Les coupures doivent être distinctes, chronologiques et internes à la série."
        )
    return bounds


def _matrix(
    frame: pd.DataFrame, cfg: ProcessForecastSettings, rows: NDArray[np.intp], cadence: pd.Timedelta
) -> tuple[pd.DataFrame, list[str], FloatArray, pd.DataFrame, int]:
    design: dict[str, pd.Series] = {}
    lineage = []
    target_columns = []
    lookback = 0
    baseline = np.empty(0)
    for signal in [cfg.target, *cfg.predictors]:
        if (
            signal not in frame
            or not pd.api.types.is_numeric_dtype(frame[signal])
            or (
                pd.api.types.is_bool_dtype(frame[signal])
                or pd.api.types.is_complex_dtype(frame[signal])
            )
        ):
            raise ConfigurationError(f"« {signal} » doit être une mesure numérique.")
        values = pd.Series(frame[signal].iloc[rows].to_numpy(dtype=float, na_value=np.nan))
        values = values.where(np.isfinite(values))
        minutes = cfg.delay_minutes.get(signal, 0.0)
        delay = -(-_publication_delay(minutes).value // cadence.value)
        if delay > len(values):
            raise ConfigurationError(f"Le délai de « {signal} » dépasse la longueur de la série.")
        if signal == cfg.target:
            baseline = values.shift(delay).to_numpy()
        windows = [(lag, 1) for lag in cfg.lags]
        if cfg.rolling_window > 1:
            windows.append((0, cfg.rolling_window))
        for lag, window in windows:
            age = delay + lag
            lookback = max(lookback, age + window - 1)
            if lookback >= len(values):
                raise ConfigurationError(
                    f"L’historique disponible est trop court pour « {signal} »."
                )
            feature = f"x{len(design)}"
            measured = values.rolling(window, min_periods=window).mean() if window > 1 else values
            design[feature] = measured.shift(age)
            lineage.append(
                {
                    "Variable": signal,
                    "Délai annoncé (min)": minutes,
                    "Retard supplémentaire (pas)": lag,
                    "Ancienneté effective (pas)": age,
                    "Fenêtre de moyenne (pas)": window,
                }
            )
            if signal == cfg.target:
                target_columns.append(feature)
    return pd.DataFrame(design), target_columns, baseline, pd.DataFrame(lineage), lookback


def _calendar(dates: pd.DatetimeIndex, timezone: str) -> FloatArray:
    if dates.tz is not None:
        dates = dates.tz_convert(timezone)
    hour = dates.hour.to_numpy() + dates.minute.to_numpy() / 60
    day = dates.dayofweek.to_numpy() + hour / 24
    return np.column_stack(
        (
            np.sin(hour * np.pi / 12),
            np.cos(hour * np.pi / 12),
            np.sin(day * 2 * np.pi / 7),
            np.cos(day * 2 * np.pi / 7),
        )
    )


def _fit_predict(
    method: DirectMethod,
    x: FloatArray,
    y: FloatArray,
    test: FloatArray,
    cfg: ProcessForecastSettings,
) -> FloatArray:
    if np.all(y == y[0]) or np.all(np.ptp(x, axis=0) == 0):
        return np.full(len(test), np.mean(y), dtype=float)
    if method == "XGBoost":
        booster = make_booster(trees=100, depth=3, learning_rate=0.05)
        return np.asarray(booster.fit(x, y).predict(test)).ravel()
    if method == "PLS":
        rank = np.linalg.matrix_rank(StandardScaler().fit_transform(x))
        model = PLSRegression(n_components=min(cfg.pls_components, rank), scale=False)
    elif method == "OLS":
        model = LinearRegression()
    elif method == "Ridge":
        model = Ridge(alpha=cfg.alpha)
    else:
        model = ElasticNet(alpha=cfg.alpha, l1_ratio=cfg.l1_ratio, max_iter=10000)
    standardized = TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), model), transformer=StandardScaler()
    )
    return np.asarray(standardized.fit(x, y).predict(test)).ravel()


def compare_process_forecasts(
    frame: pd.DataFrame,
    settings: ProcessForecastSettings,
    source_rows: Sequence[int] | pd.Index | None = None,
    *,
    future: bool = False,
) -> ProcessForecastResult:
    """Fit one model per horizon. Each assessment block uses strictly earlier published labels."""
    s = settings
    src = ordered_target_series(frame, s.target, s.clock, source_rows)
    # Partition the full source clock before applying inclusion masks or dropping incomplete rows.
    source_clock = src.all_dates.dropna().unique().sort_values()
    cadence_clock = (
        source_clock if future else source_clock[source_clock < _boundaries(source_clock, s)[0]]
    )
    cadence = nominal_time_step(cadence_clock)
    shift = cadence if s.stamp == "start" else pd.Timedelta(np.timedelta64(0, "ns"))
    dates = src.dates + shift
    time_grid = source_clock + shift
    bounds = None if future else _boundaries(time_grid, s)
    n = len(dates)
    horizons = sorted(s.horizons)
    hmax = max(horizons)
    if hmax >= n:
        raise ConfigurationError("La série est trop courte pour le plus grand horizon.")
    x, own, baseline, lineage, back = _matrix(frame, s, src.rows, cadence)
    complete = np.isfinite(x.to_numpy()).all(axis=1) & np.isfinite(baseline)
    segment = np.r_[0, (dates[1:] - dates[:-1]) != cadence].cumsum()
    ix = np.arange(n)
    history = complete & (ix >= back) & (segment == segment[np.maximum(ix - back, 0)])
    origin = ix[history & (ix + hmax < n) & (segment == segment[np.minimum(ix + hmax, n - 1)])]
    origin = origin[np.isfinite(src.values[origin[:, None] + horizons]).all(axis=1)]
    target_delay = _publication_delay(s.delay_minutes.get(s.target, 0))
    if bounds is None:
        if not history[-1]:
            raise ConfigurationError(
                "L’historique à la dernière origine est incomplet ou discontinu."
            )
        phases = [("Prévision future", dates[-1], None)]
    else:
        test_end = _cutoff(s.test_end, dates) if s.test_end else None
        if test_end is not None and test_end <= bounds[-1]:
            raise ConfigurationError("La fin exclusive du test doit suivre son début.")
        phases = [
            (
                f"Validation {i + 1}" if i < len(bounds) - 1 else "Test",
                cut,
                bounds[i + 1] if i + 1 < len(bounds) else test_end,
            )
            for i, cut in enumerate(bounds)
        ]
    tables = []
    folds = []
    scales: dict[str, float | None] = {}
    for phase, cut, end in phases:
        issue = cut if future else cut - cadence
        training = origin[dates[origin + hmax] + target_delay <= issue]
        if future:
            scoring = ix[-1:]
        else:
            scoring = origin[(dates[origin] >= issue) & (dates[origin + horizons[0]] >= cut)]
            if end is not None:
                scoring = scoring[dates[scoring + hmax] < end]
        if len(training) < 2 or len(scoring) == 0:
            raise ConfigurationError(
                f"{phase} : il faut au moins deux origines d’apprentissage "
                "et une origine à prévoir avec l’historique et les horizons choisis."
            )
        published = dates + target_delay <= issue
        scale, pairs = seasonal_error_scale(
            dates[published], src.values[published], cadence, s.seasonal_period
        )
        scales[phase] = scale
        folds.append(
            {
                "Période": phase,
                "Fin d’apprentissage disponible": dates[training[-1] + hmax] + target_delay,
                "Échelle du MASE": scale,
                "Paires saisonnières": pairs,
                "Première émission": dates[scoring[0]],
                "Dernière émission": dates[scoring[-1]],
                "Origines d’apprentissage": len(training),
                "Origines prévues": len(scoring),
            }
        )
        for h in horizons:
            expected_times = dates[scoring] + cadence * h
            truth = np.full(len(scoring), np.nan) if future else src.values[scoring + h]
            target_rows = [pd.NA] * len(scoring) if future else src.rows[scoring + h]
            base = pd.DataFrame(
                {
                    "Période": phase,
                    "Horizon": h,
                    "Date origine": dates[scoring],
                    "Date cible": expected_times,
                    "Ligne origine": src.rows[scoring],
                    "Ligne cible": target_rows,
                    "Mesuré": truth,
                }
            )
            if s.stamp != "instant":
                base["Début de l’intervalle cible"] = expected_times - cadence
            tables.append(
                base.assign(Information=TARGET_ONLY, Méthode="Persistance", Prévu=baseline[scoring])
            )
            for scope, columns in [(TARGET_ONLY, own), (WITH_PROCESS, x.columns)]:
                train_x = x[columns].to_numpy()[training]
                score_x = x[columns].to_numpy()[scoring]
                if s.calendar:
                    train_x = np.column_stack(
                        (train_x, _calendar(dates[training + h], s.calendar_timezone))
                    )
                    score_x = np.column_stack(
                        (score_x, _calendar(expected_times, s.calendar_timezone))
                    )
                for method in s.methods:
                    predicted = _fit_predict(method, train_x, src.values[training + h], score_x, s)
                    if not np.isfinite(predicted).all():
                        raise ConfigurationError(f"{method} a produit une prévision non finie.")
                    tables.append(base.assign(Information=scope, Méthode=method, Prévu=predicted))
    predictions = pd.concat(tables, ignore_index=True)
    predictions["Erreur (prévu − mesuré)"] = predictions["Prévu"] - predictions["Mesuré"]
    metrics = []
    if not future:
        for keys, group in predictions.groupby(
            ["Période", "Horizon", "Information", "Méthode"], sort=False
        ):
            errors = group["Erreur (prévu − mesuré)"].to_numpy()
            mae = float(np.abs(errors).mean())
            scale = scales[keys[0]]
            metrics.append(
                {
                    "Période": keys[0],
                    "Horizon": keys[1],
                    "Information": keys[2],
                    "Méthode": keys[3],
                    "Origines": len(errors),
                    "MAE": mae,
                    "MASE": mae / scale if scale is not None and scale > 0 else np.nan,
                    "RMSE": np.sqrt((errors**2).mean()),
                    "Biais (prévu − mesuré)": errors.mean(),
                    "P95 erreur absolue": np.quantile(abs(errors), 0.95),
                }
            )
    scores = pd.DataFrame(metrics)
    if len(scores):
        lookup = (
            scores.loc[scores.Information == TARGET_ONLY]
            .set_index(["Période", "Horizon", "Méthode"])
            .MAE
        )
        ref = lookup.reindex(
            pd.MultiIndex.from_frame(scores[["Période", "Horizon", "Méthode"]])
        ).to_numpy()
        scores["Gain de MAE avec procédé"] = np.where(
            scores.Information == WITH_PROCESS, ref - scores.MAE, np.nan
        )
    return ProcessForecastResult(predictions, scores, pd.DataFrame(folds), lineage, cadence)
