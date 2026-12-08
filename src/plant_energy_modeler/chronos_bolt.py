"""Direct point forecasting with the native median of the approved Chronos-Bolt Tiny model."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from plant_energy_modeler.chronos_forecast import (
    ChronosForecaster,
    ChronosUnavailableError,
    _chronos_runtime,
)
from plant_energy_modeler.forecasting import TORCH_RNG_LOCK
from plant_energy_modeler.pretrained_weights import CheckpointUnavailableError, verified_snapshot

BOLT_MODEL_ID = "amazon/chronos-bolt-tiny"
BOLT_REVISION = "a0e552de83495b5c28c14c71c374f3e33280b340"
BOLT_CONTEXT_LIMIT = 2048
BOLT_HORIZON_LIMIT = 64
_DIGESTS = {
    "config.json": "278f0086733031635fb1c861cb01c1bad6477420c7fcb19381a2993e335785e0",
    "model.safetensors": "75068728d376d2bec670379eeef4bfb4d24c0cfe24d957451f8d19b447030a32",
}


def load_bolt(
    *, offline: bool = True, cache_dir: str | Path | None = None, seed: int = 42
) -> ChronosForecaster:
    """Load Bolt locally and return a CPU predictor emitting the learned p50 without sampling."""
    torch, chronos, hub = _chronos_runtime()
    try:
        snapshot = verified_snapshot(
            hub, BOLT_MODEL_ID, BOLT_REVISION, _DIGESTS, cache_dir=cache_dir, offline=offline
        )
    except CheckpointUnavailableError as exc:
        raise ChronosUnavailableError(str(exc)) from exc
    try:
        with TORCH_RNG_LOCK, torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            pipeline = chronos.ChronosBoltPipeline.from_pretrained(
                str(snapshot),
                device_map="cpu",
                use_safetensors=True,
                local_files_only=True,
                trust_remote_code=False,
            )
            pipeline.model.eval()
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise ChronosUnavailableError(
            "Impossible de charger Chronos-Bolt Tiny depuis le cache local."
        ) from exc

    def predict(contexts: NDArray[np.float64], horizon: int) -> NDArray[np.float64]:
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.asarray(contexts, dtype=np.float32)
        if values.ndim != 2 or not 1 <= values.shape[1] <= BOLT_CONTEXT_LIMIT:
            raise ValueError("Chronos-Bolt accepte de 1 à 2048 observations par contexte.")
        if not np.isfinite(values).all():
            raise ValueError("Les valeurs du contexte de Chronos-Bolt doivent être finies.")
        if (
            isinstance(horizon, bool)
            or not isinstance(horizon, (int, np.integer))
            or not 1 <= horizon <= BOLT_HORIZON_LIMIT
        ):
            raise ValueError("L'horizon de Chronos-Bolt doit être un entier compris entre 1 et 64.")
        result = np.empty((len(values), horizon), dtype=np.float64)
        with torch.inference_mode():
            for start in range(0, len(values), 32):
                batch = torch.tensor(values[start : start + 32], device="cpu")
                quantile, _ = pipeline.predict_quantiles(
                    batch,
                    prediction_length=int(horizon),
                    quantile_levels=[0.5],
                    limit_prediction_length=True,
                )
                median = quantile[:, :, 0].cpu().numpy()
                if median.shape != (len(batch), horizon) or not np.isfinite(median).all():
                    raise ValueError("Chronos-Bolt a renvoyé des prévisions invalides.")
                result[start : start + len(batch)] = median
        return result

    return predict
