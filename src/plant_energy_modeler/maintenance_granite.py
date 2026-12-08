# ruff: noqa: RUF001
"""Fixed-lead condition innovations from a verified Granite model on continuous plant runs."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.preprocessing import StandardScaler

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.granite_forecast import (
    GRANITE_CONTEXT_LENGTH,
    load_granite_channels,
    tune_granite_channels,
)
from plant_energy_modeler.maintenance import ConditionScores, MaintenanceSettings, _matches, _scores

ORIGINAL = "Innovation Granite · poids d’origine"
TUNED = "Innovation Granite · décodeur ajusté"
PERSISTENCE = "Persistance sur les fenêtres Granite"
type Matrix = NDArray[np.float64]
type Positions = NDArray[np.intp]


def _predict_fixed_lead(
    contexts: Matrix,
    origins: Positions,
    horizon: int,
    target_count: int,
    predictor: Callable[[Matrix, int], Matrix],
) -> Matrix:
    estimates = np.empty((len(origins), target_count))
    for start in range(0, len(origins), 16):
        batch = origins[start : start + 16]
        paths = np.asarray(predictor(contexts[batch - GRANITE_CONTEXT_LENGTH + 1], horizon))
        if paths.shape != (len(batch), horizon, target_count) or not np.isfinite(paths).all():
            raise ConfigurationError(
                "La trajectoire Granite ne correspond pas aux cibles et à l’horizon."
            )
        estimates[start : start + len(batch)] = paths[:, -1, :]
    return estimates


def evaluate_granite_innovations(
    timeline: pd.DataFrame,
    numbers: pd.DataFrame,
    train_mask: pd.Series,
    settings: MaintenanceSettings,
) -> tuple[dict[str, ConditionScores], dict[str, str], int]:
    s = settings
    g = s.granite
    if g is None:
        return {}, {}, 0
    methods = (
        [ORIGINAL, TUNED] if g.method == "both" else [ORIGINAL if g.method == "original" else TUNED]
    )
    h, n = g.horizon, len(timeline)
    # An origin is the last observable instant. Each segment is continuous, and any
    # missing measure, excluded row, split, invalid state or non-healthy calibration
    # observation already starts a new segment in the shared maintenance timeline.
    positions = np.arange(GRANITE_CONTEXT_LENGTH - 1, n - h, dtype=np.intp)
    segment = timeline.Segment.to_numpy()
    valid = timeline["Éligible"].to_numpy()
    positions = positions[
        (segment[positions - GRANITE_CONTEXT_LENGTH + 1] == segment[positions + h])
        & valid[positions + h]
    ]
    train = positions[train_mask.to_numpy()[positions + h]]
    cal = positions[
        (_matches(timeline.Phase, s.calibration_value) & timeline.Sain).to_numpy()[positions + h]
    ]
    test = positions[_matches(timeline.Phase, s.test_value).to_numpy()[positions + h]]
    if len(cal) < 30 or len(test) == 0:
        problem = (
            f"Pour un contexte de 512 observations suivi de {h} pas, PlantMV compte "
            f"{len(cal)} fenêtres en calibration saine (minimum 30) "
            f"et {len(test)} en test (minimum 1)."
        )
        return {}, {method: problem for method in methods}, 0
    origins = np.concatenate((cal, test))
    ends = origins + h
    channels = [*s.targets, *s.predictors]
    num_targets = len(s.targets)
    scaler = StandardScaler().fit(numbers.loc[train_mask, channels].to_numpy(dtype=float))
    raw = numbers[channels].to_numpy(dtype=float)
    # Fit per-channel scales exclusively on reviewed healthy training rows, also for
    # the pretrained comparison. Unusable rows remain missing and never enter a window.
    scaled = (raw - scaler.mean_) / scaler.scale_
    contexts = np.lib.stride_tricks.sliding_window_view(
        scaled, GRANITE_CONTEXT_LENGTH, axis=0
    ).swapaxes(1, 2)
    observed = numbers[s.targets]
    issue = pd.Series(pd.NaT, index=timeline.index, dtype=timeline["Horodatage UTC"].dtype)
    issue.iloc[ends] = timeline["Horodatage UTC"].iloc[origins].array

    def score_at_targets(values: Matrix) -> ConditionScores:
        predicted = pd.DataFrame(np.nan, index=timeline.index, columns=s.targets)
        predicted.iloc[ends] = values
        return _scores(timeline, observed, predicted, issue, s)

    scores, problems = {}, {}
    try:
        scores[PERSISTENCE] = score_at_targets(raw[origins, :num_targets])
    except ConfigurationError as exc:
        problems[PERSISTENCE] = str(exc)
    training_windows = 0
    for method in methods:
        try:
            targets = tuple(range(num_targets))
            if method == ORIGINAL:
                model = load_granite_channels(
                    num_channels=len(channels),
                    target_indices=targets,
                    cache_dir=g.cache_dir,
                    seed=g.seed,
                    offline=True,
                )
            else:
                if len(train) == 0:
                    raise ConfigurationError(
                        "Aucune fenêtre d’apprentissage saine et continue de 512 observations "
                        "suivie des cibles."
                    )
                budget = min(g.max_windows, len(train))
                subset = (
                    train[[-1]]
                    if budget == 1
                    else train[np.linspace(0, len(train) - 1, budget, dtype=np.intp)]
                )
                labels = scaled[(subset[:, None] + np.arange(1, h + 1)), :num_targets]
                model = tune_granite_channels(
                    contexts[subset - GRANITE_CONTEXT_LENGTH + 1],
                    labels,
                    target_indices=targets,
                    cache_dir=g.cache_dir,
                    seed=g.seed,
                    epochs=g.epochs,
                    max_windows=g.max_windows,
                    learning_rate=g.learning_rate,
                )
                training_windows = len(subset)
            # The same fitted object scores the healthy calibration and the later test.
            forecasts = _predict_fixed_lead(contexts, origins, h, num_targets, model)
            scores[method] = score_at_targets(
                forecasts * scaler.scale_[:num_targets] + scaler.mean_[:num_targets]
            )
        except (ConfigurationError, RuntimeError, ImportError, OSError, ValueError) as exc:
            problems[method] = str(exc)
    return scores, problems, training_windows


def compare_condition_errors(
    methods: dict[str, ConditionScores], targets: list[str]
) -> pd.DataFrame:
    """Compare indicator-specific errors on exactly the same scored test source rows."""
    shared: pd.Index | None = None
    for item in methods.values():
        ids = item.readings.index[item.readings.Score.notna()]
        shared = ids if shared is None else shared.intersection(ids, sort=False)
    if shared is None or shared.empty:
        return pd.DataFrame()
    records = []
    for method, item in methods.items():
        for target in targets:
            residual = item.readings.loc[shared, f"Résidu · {target}"].to_numpy(dtype=float)
            records.append(
                {
                    "Méthode": method,
                    "Indicateur": target,
                    "Observations communes": len(shared),
                    "MAE": float(np.mean(abs(residual))),
                    "RMSE": float(np.sqrt(np.mean(residual**2))),
                }
            )
    return pd.DataFrame(records)
