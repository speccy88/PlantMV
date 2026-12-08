"""Local point forecasts from the approved Chronos-T5 Tiny checkpoint."""

from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

CHRONOS_MODEL_ID = "amazon/chronos-t5-tiny"
CHRONOS_REVISION = "29d808298f1a62493e7b9a5e08529d0d930fa189"
CHRONOS_CONTEXT_LIMIT = 512
CHRONOS_HORIZON_LIMIT = 64
_MODEL_FILES = ("config.json", "generation_config.json", "model.safetensors")
_BATCH_SIZE = 8

ChronosForecaster = Callable[[NDArray[np.float64], int], NDArray[np.float64]]


class ChronosUnavailableError(RuntimeError):
    """The approved checkpoint or its local inference runtime could not be loaded."""


def load_chronos(
    *, offline: bool = True, cache_dir: str | Path | None = None, seed: int = 0
) -> ChronosForecaster:
    """Load pinned public weights from the Hugging Face cache, then run entirely on CPU.

    Setting ``offline=False`` explicitly allows fetching the three checkpoint files.
    The returned predictor makes no Hub requests and accepts batches in chronological order.
    """
    torch, chronos, hub = _chronos_runtime()
    snapshot = _base_snapshot(hub, cache_dir, offline=offline)
    pipeline = _load_cpu_pipeline(torch, chronos, snapshot)
    return _point_predictor(torch, pipeline, seed)


def _chronos_runtime() -> tuple[Any, Any, Any]:
    try:
        return import_module("torch"), import_module("chronos"), import_module("huggingface_hub")
    except (ImportError, OSError, RuntimeError) as exc:
        raise ChronosUnavailableError(
            "Les dépendances locales de Chronos sont indisponibles. "
            "Installez l'extension de prévision Hugging Face de PlantMV."
        ) from exc


def _base_snapshot(hub: Any, cache_dir: str | Path | None, *, offline: bool) -> Path:
    try:
        snapshot = Path(
            hub.snapshot_download(
                repo_id=CHRONOS_MODEL_ID,
                revision=CHRONOS_REVISION,
                cache_dir=cache_dir,
                allow_patterns=list(_MODEL_FILES),
                local_files_only=offline,
                token=False,
            )
        )
        if not all((snapshot / name).is_file() for name in _MODEL_FILES):
            raise FileNotFoundError("Paquet Chronos incomplet")
    except (OSError, ValueError, RuntimeError) as exc:
        message = (
            "Les poids complets de Chronos-T5 Tiny sont absents du cache local. "
            "Autorisez leur téléchargement pour préparer le cache."
            if offline
            else "Le téléchargement des poids de Chronos-T5 Tiny a échoué. "
            "Vérifiez la connexion à Hugging Face et l'accès au cache local."
        )
        raise ChronosUnavailableError(message) from exc

    return snapshot


def _load_cpu_pipeline(torch: Any, chronos: Any, snapshot: Path) -> Any:
    from plant_energy_modeler.forecasting import TORCH_RNG_LOCK

    try:
        with TORCH_RNG_LOCK, torch.random.fork_rng(devices=[]):
            return chronos.ChronosPipeline.from_pretrained(
                str(snapshot),
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                device_map="cpu",
            )
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        raise ChronosUnavailableError(
            "Impossible de charger Chronos-T5 Tiny depuis les fichiers du cache local."
        ) from exc


def _point_predictor(torch: Any, pipeline: Any, seed: int) -> ChronosForecaster:
    from plant_energy_modeler.forecasting import TORCH_RNG_LOCK

    def predict(contexts: NDArray[np.float64], horizon: int) -> NDArray[np.float64]:
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.asarray(contexts, dtype=np.float32)
        if values.ndim != 2 or not 1 <= values.shape[1] <= CHRONOS_CONTEXT_LIMIT:
            raise ValueError("Chronos accepte de 1 à 512 observations par fenêtre de contexte.")
        if not np.isfinite(values).all():
            raise ValueError(
                "Chaque observation du contexte de Chronos doit être une valeur finie."
            )
        if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)):
            raise ValueError("L'horizon de Chronos doit être un nombre entier de pas.")
        if not 1 <= horizon <= CHRONOS_HORIZON_LIMIT:
            raise ValueError("L'horizon de Chronos doit être compris entre 1 et 64 pas.")
        result = np.empty((len(values), horizon), dtype=np.float64)
        with TORCH_RNG_LOCK, torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.default_generator.manual_seed(seed)
            for start in range(0, len(values), _BATCH_SIZE):
                batch = values[start : start + _BATCH_SIZE]
                quantiles, _ = pipeline.predict_quantiles(
                    torch.tensor(batch),
                    prediction_length=int(horizon),
                    quantile_levels=[0.5],
                    num_samples=20,
                    limit_prediction_length=True,
                )
                median = quantiles[:, :, 0].cpu().numpy()
                if median.shape != (len(batch), horizon) or not np.isfinite(median).all():
                    raise ValueError("Chronos a renvoyé des prévisions invalides.")
                result[start : start + len(batch)] = median
        return result

    return predict
