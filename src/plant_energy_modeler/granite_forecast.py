"""IBM Granite TTM R2 point forecasting and local, frozen-backbone decoder tuning."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import ConfigDict, Field

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.forecasting import TORCH_RNG_LOCK
from plant_energy_modeler.pretrained_weights import CheckpointUnavailableError, verified_snapshot

GRANITE_MODEL_ID = "ibm-granite/granite-timeseries-ttm-r2"
GRANITE_REVISION = "d6a79570cac0f33d526601cd3a0fc7c80a8f9a2f"
GRANITE_CONTEXT_LENGTH = 512
GRANITE_HORIZON_LIMIT = 96
_DIGESTS = {
    "config.json": "5e2367547c103e92cb8ebc63cbd5ad4d7bf83facad5a2a2ec261fa770ed659d5",
    "model.safetensors": "a706726a7eb01bbcb42994b7dcb3c06ea9557898dbae8d480eb04fe8ccb89710",
}


class GraniteUnavailableError(RuntimeError):
    """The optional runtime or the verified checkpoint could not be loaded."""


class _TuningSettings(StrictModel):
    model_config = ConfigDict(strict=True, frozen=True)
    seed: int = Field(ge=0, le=2**32 - 1)
    epochs: int = Field(ge=1, le=10)
    max_windows: int = Field(ge=1, le=512)
    learning_rate: float = Field(ge=1e-6, le=1e-3, allow_inf_nan=False)


@dataclass(frozen=True)
class GraniteTuningSummary:
    training_windows: int
    epochs: int
    updates: int
    learning_rate: float
    initial_loss: float
    final_loss: float
    standardized_loss: bool


def _checkpoint(hub: Any, cache_dir: str | Path | None, offline: bool) -> Path:
    try:
        return verified_snapshot(
            hub, GRANITE_MODEL_ID, GRANITE_REVISION, _DIGESTS, cache_dir=cache_dir, offline=offline
        )
    except CheckpointUnavailableError as exc:
        raise GraniteUnavailableError(str(exc)) from exc


def _load(
    num_channels: int, cache_dir: str | Path | None, offline: bool, seed: int, mix: bool
) -> tuple[Any, Any]:
    if sys.version_info >= (3, 14):
        raise GraniteUnavailableError("L'extension TTM de PlantMV requiert Python 3.12 ou 3.13.")
    try:
        torch = import_module("torch")
        hub = import_module("huggingface_hub")
        ttm = import_module("tsfm_public.models.tinytimemixer")
    except (ImportError, OSError, RuntimeError) as exc:
        raise GraniteUnavailableError(
            "Les dépendances de Granite TTM R2 sont indisponibles. "
            "Installez-les avec « uv sync --extra ui --extra ttm »."
        ) from exc
    path = _checkpoint(hub, cache_dir, offline)
    try:
        with TORCH_RNG_LOCK, torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            model, info = ttm.TinyTimeMixerForPrediction.from_pretrained(
                str(path),
                local_files_only=True,
                use_safetensors=True,
                trust_remote_code=False,
                num_input_channels=num_channels,
                decoder_mode="mix_channel" if mix else "common_channel",
                output_loading_info=True,
            )
        missing = info.get("missing_keys", [])
        if any(info.get(k) for k in ("error_msgs", "mismatched_keys", "unexpected_keys")) or any(
            not (mix and name.startswith("decoder.") and ".channel_feature_mixer." in name)
            for name in missing
        ):
            raise GraniteUnavailableError(
                "Les paramètres chargés ne correspondent pas au checkpoint IBM TTM R2."
            )
        if (
            model.config.context_length != GRANITE_CONTEXT_LENGTH
            or model.config.prediction_length != GRANITE_HORIZON_LIMIT
        ):
            raise GraniteUnavailableError("Les dimensions du checkpoint TTM R2 sont incompatibles.")
        model.to("cpu").eval()
        model.requires_grad_(False)
    except (ImportError, ValueError, OSError, RuntimeError) as exc:
        if isinstance(exc, GraniteUnavailableError):
            raise
        raise GraniteUnavailableError(
            "Impossible de charger les poids IBM TTM R2 sur CPU."
        ) from exc
    return torch, model


def _targets(num_channels: int, indices: Sequence[int]) -> tuple[int, ...]:
    if (
        isinstance(num_channels, bool)
        or not isinstance(num_channels, (int, np.integer))
        or num_channels < 1
    ):
        raise ValueError("Sélectionnez au moins un canal historique.")
    targets = tuple(indices)
    if (
        not targets
        or any(
            isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < num_channels
            for i in targets
        )
        or len(set(targets)) != len(targets)
    ):
        raise ValueError(
            "Les indices des canaux cibles doivent être distincts et présents dans le contexte."
        )
    return tuple(int(i) for i in targets)


def _contexts(values: NDArray[np.float64], num_channels: int) -> NDArray[np.float32]:
    with np.errstate(over="ignore", invalid="ignore"):
        data = np.asarray(values, dtype=np.float32)
    if data.ndim != 3 or data.shape[1:] != (GRANITE_CONTEXT_LENGTH, num_channels):
        raise ValueError(
            "TTM R2 requiert exactement 512 observations par fenêtre et les canaux sélectionnés."
        )
    if not np.isfinite(data).all():
        raise ValueError("Les valeurs du contexte TTM doivent être finies.")
    return data


def _horizon(horizon: int) -> None:
    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, (int, np.integer))
        or not 1 <= horizon <= GRANITE_HORIZON_LIMIT
    ):
        raise ValueError("L'horizon TTM R2 doit être un entier compris entre 1 et 96 pas.")


def _batch_size(num_channels: int) -> int:
    return min(8, max(1, 32 // num_channels))


@dataclass
class GraniteForecaster:
    num_channels: int
    target_indices: tuple[int, ...]
    _univariate: bool
    _torch: Any = field(repr=False)
    _model: Any = field(repr=False)
    summary: GraniteTuningSummary | None = None

    def _forward(self, batch: Any, horizon: int) -> Any:
        full = self._model(past_values=batch, return_loss=False).prediction_outputs
        if tuple(full.shape) != (len(batch), GRANITE_HORIZON_LIMIT, self.num_channels):
            raise ValueError("La sortie du modèle TTM R2 a des dimensions inattendues.")
        return full[:, :horizon, list(self.target_indices)]

    def __call__(self, contexts: NDArray[np.float64], horizon: int) -> NDArray[np.float64]:
        _horizon(horizon)
        data = _contexts(
            np.asarray(contexts)[..., None] if self._univariate else contexts, self.num_channels
        )
        result = np.empty((len(data), horizon, len(self.target_indices)), dtype=np.float64)
        size = _batch_size(self.num_channels)
        with self._torch.inference_mode():
            for start in range(0, len(data), size):
                batch = self._torch.tensor(data[start : start + size], device="cpu")
                result[start : start + len(batch)] = self._forward(batch, horizon).cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("TTM R2 a produit une prévision non finie.")
        return result[:, :, 0] if self._univariate else result


def load_granite_channels(
    *,
    num_channels: int,
    target_indices: Sequence[int],
    offline: bool = True,
    cache_dir: str | Path | None = None,
    seed: int = 42,
) -> GraniteForecaster:
    """Load the verified, channel-independent IBM checkpoint without any fitting."""
    targets = _targets(num_channels, target_indices)
    torch, model = _load(num_channels, cache_dir, offline, seed, mix=False)
    return GraniteForecaster(num_channels, targets, False, torch, model)


def load_granite(
    *, offline: bool = True, cache_dir: str | Path | None = None, seed: int = 42
) -> GraniteForecaster:
    """Univariate adapter accepting (batch, 512) and returning (batch, horizon)."""
    torch, model = _load(1, cache_dir, offline, seed, mix=False)
    return GraniteForecaster(1, (0,), True, torch, model)


def tune_granite_channels(
    contexts: NDArray[np.float64],
    futures: NDArray[np.float64],
    *,
    target_indices: Sequence[int],
    cache_dir: str | Path | None = None,
    seed: int = 42,
    epochs: int = 2,
    max_windows: int = 64,
    learning_rate: float = 1e-4,
) -> GraniteForecaster:
    """Adapt the decoder and head using complete past windows and labeled future targets only.

    Contexts have shape (n, 512, input channels), futures (n, horizon, selected targets).
    The target axis follows target_indices. Channel mixing uses past inputs only. With
    multiple targets the training loss uses each target's training-only standard deviation.
    """
    settings = _TuningSettings(
        seed=seed, epochs=epochs, max_windows=max_windows, learning_rate=learning_rate
    )
    x, y = np.asarray(contexts), np.asarray(futures)
    if x.ndim != 3 or not len(x) or x.shape[1] != GRANITE_CONTEXT_LENGTH:
        raise ValueError("L'ajustement de TTM R2 exige des fenêtres de 512 observations.")
    num_channels = x.shape[2]
    targets = _targets(num_channels, target_indices)
    if y.ndim != 3 or len(y) != len(x) or y.shape[2] != len(targets):
        raise ValueError(
            "Fournissez les mesures futures pour chaque fenêtre et chaque cible choisie."
        )
    horizon = y.shape[1]
    _horizon(horizon)
    count = min(len(x), settings.max_windows)
    chosen = [len(x) - 1] if count == 1 else np.linspace(0, len(x) - 1, count, dtype=np.intp)
    data = _contexts(x[chosen], num_channels)
    with np.errstate(over="ignore", invalid="ignore"):
        labels = np.asarray(y[chosen], dtype=np.float32)
    if not np.isfinite(labels).all():
        raise ValueError("Les cibles d'apprentissage de TTM doivent être finies.")
    scale = np.ones(len(targets), dtype=np.float64)
    if len(targets) > 1:
        scale = np.std(labels, axis=(0, 1), dtype=np.float64)
        scale[scale == 0] = 1.0
    torch, model = _load(num_channels, cache_dir, True, settings.seed, mix=num_channels > 1)
    model.decoder.requires_grad_(True)
    model.head.requires_grad_(True)
    forecaster = GraniteForecaster(num_channels, targets, False, torch, model)
    trainable = [*model.decoder.parameters(), *model.head.parameters()]
    size = _batch_size(num_channels)
    x_tensor, y_tensor = torch.from_numpy(data), torch.from_numpy(labels)
    target_scale = torch.tensor(scale, dtype=torch.float64, device="cpu")

    def loss_at(indices: Any) -> Any:
        prediction = forecaster._forward(x_tensor[indices], horizon)
        loss = ((prediction.to(torch.float64) - y_tensor[indices]) / target_scale).square().mean()
        if not torch.isfinite(loss):
            raise ValueError("L'ajustement de TTM a produit une perte non finie.")
        return loss

    def population_loss() -> float:
        model.eval()
        total = 0.0
        with torch.no_grad():
            for start in range(0, count, size):
                stop = min(start + size, count)
                total += loss_at(slice(start, stop)).item() * (stop - start)
        return float(total / count)

    with TORCH_RNG_LOCK, torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(settings.seed)
        initial_loss = population_loss()
        model.train()
        model.backbone.eval()
        optimizer = torch.optim.AdamW(trainable, lr=settings.learning_rate)
        updates = 0
        for _ in range(settings.epochs):
            for indices in torch.randperm(count, device="cpu").split(size):
                optimizer.zero_grad(set_to_none=True)
                loss_at(indices).backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
                optimizer.step()
                updates += 1
        optimizer.zero_grad(set_to_none=True)
        final_loss = population_loss()
    forecaster.summary = GraniteTuningSummary(
        count,
        settings.epochs,
        updates,
        settings.learning_rate,
        initial_loss,
        final_loss,
        len(targets) > 1,
    )
    return forecaster


def tune_granite(
    contexts: NDArray[np.float64],
    futures: NDArray[np.float64],
    *,
    cache_dir: str | Path | None = None,
    seed: int = 42,
    epochs: int = 2,
    max_windows: int = 64,
    learning_rate: float = 1e-4,
) -> GraniteForecaster:
    """Fit the univariate decoder/head from the approved checkpoint in the local cache."""
    forecast = tune_granite_channels(
        np.asarray(contexts)[..., None],
        np.asarray(futures)[..., None],
        target_indices=(0,),
        cache_dir=cache_dir,
        seed=seed,
        epochs=epochs,
        max_windows=max_windows,
        learning_rate=learning_rate,
    )
    forecast._univariate = True
    return forecast
