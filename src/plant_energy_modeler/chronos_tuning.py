"""Supervised local adaptation of the approved Chronos-T5 Tiny checkpoint on CPU."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import ConfigDict, Field, model_validator

from plant_energy_modeler.chronos_forecast import (
    CHRONOS_CONTEXT_LIMIT,
    CHRONOS_HORIZON_LIMIT,
    CHRONOS_MODEL_ID,
    CHRONOS_REVISION,
    ChronosForecaster,
    _base_snapshot,
    _chronos_runtime,
    _load_cpu_pipeline,
    _point_predictor,
)
from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.forecasting import TORCH_RNG_LOCK

_BATCH_SIZE = 4


class ChronosTuningSettings(StrictModel):
    model_config = ConfigDict(frozen=True, strict=True)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    epochs: int = Field(default=2, ge=1, le=10)
    max_windows: int = Field(default=64, ge=1, le=512)
    learning_rate: float = Field(default=1e-4, ge=1e-6, le=1e-3, allow_inf_nan=False)


class ChronosTuningSummary(ChronosTuningSettings):
    schema_version: Literal[1] = 1
    model_id: str = CHRONOS_MODEL_ID
    revision: str = CHRONOS_REVISION
    training_windows: int = Field(ge=1, le=512)
    context_length: int = Field(ge=1, le=CHRONOS_CONTEXT_LIMIT)
    target_length: int = Field(ge=1, le=CHRONOS_HORIZON_LIMIT)
    updates: int = Field(ge=1)
    initial_loss: float = Field(ge=0, allow_inf_nan=False)
    final_loss: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_summary(self) -> Self:
        if self.model_id != CHRONOS_MODEL_ID or self.revision != CHRONOS_REVISION:
            raise ValueError("Le modèle de base de cet ajustement est inconnu.")
        if self.training_windows > self.max_windows or self.updates != self.epochs * ceil(
            self.training_windows / _BATCH_SIZE
        ):
            raise ValueError("Le bilan des fenêtres et des mises à jour est incohérent.")
        return self


@dataclass(frozen=True)
class TunedChronosForecaster:
    summary: ChronosTuningSummary
    _pipeline: Any
    _predict: ChronosForecaster
    _protected_dir: Path

    def __call__(self, contexts: NDArray[np.float64], horizon: int) -> NDArray[np.float64]:
        return self._predict(contexts, horizon)

    def save_pretrained(self, directory: str | Path) -> Path:
        """Publish this fitted model to a new directory when explicitly requested."""
        target = Path(directory).resolve()
        hub_folder = "models--" + CHRONOS_MODEL_ID.replace("/", "--")
        if (
            target.is_relative_to(self._protected_dir)
            or hub_folder in target.parts
            or target.exists()
        ):
            raise ValueError("Choisissez un nouveau dossier de modèle distinct du cache source.")
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent, prefix=".chronos-") as temporary:
            staging = Path(temporary) / "model"
            self._pipeline.model.model.save_pretrained(staging, safe_serialization=True)
            (staging / "tuning.json").write_text(self.summary.model_dump_json(), encoding="utf-8")
            staging.rename(target)
        return target


def tune_chronos(
    contexts: NDArray[np.float64],
    futures: NDArray[np.float64],
    *,
    cache_dir: str | Path | None = None,
    seed: int = 42,
    epochs: int = 2,
    max_windows: int = 64,
    learning_rate: float = 1e-4,
) -> TunedChronosForecaster:
    """Fit a new, in-memory T5 to complete consecutive training targets.

    The caller supplies only eligible training windows, ordered by time. Every target
    token uses the scale of its input context. Each epoch visits every retained window.
    """
    settings = ChronosTuningSettings(
        seed=seed, epochs=epochs, max_windows=max_windows, learning_rate=learning_rate
    )
    x = np.asarray(contexts)
    y = np.asarray(futures)
    if x.ndim != 2 or not 1 <= x.shape[1] <= CHRONOS_CONTEXT_LIMIT:
        raise ValueError("Le contexte de Chronos doit contenir de 1 à 512 mesures par fenêtre.")
    if y.ndim != 2 or not 1 <= y.shape[1] <= CHRONOS_HORIZON_LIMIT:
        raise ValueError("Fournissez les mesures des 1 à 64 pas consécutifs de chaque cible.")
    if not len(x) or len(x) != len(y):
        raise ValueError("Il faut une cible future par fenêtre d'apprentissage.")
    count = min(len(x), settings.max_windows)
    retained = (
        np.array([len(x) - 1], dtype=np.intp)
        if count == 1
        else np.linspace(0, len(x) - 1, count, dtype=np.intp)
    )
    with np.errstate(invalid="ignore", over="ignore"):
        x = np.asarray(x[retained], dtype=np.float32)
        y = np.asarray(y[retained], dtype=np.float32)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Les contextes et les cibles de Chronos doivent être des mesures finies.")

    torch, chronos, hub = _chronos_runtime()
    snapshot = _base_snapshot(hub, cache_dir, offline=True)
    pipeline = _load_cpu_pipeline(torch, chronos, snapshot)
    model = pipeline.model.model  # T5ForConditionalGeneration; the Chronos wrapper generates paths.
    # The public label tokenizer expects the exact configured horizon. Its binning, EOS and
    # context scale stay identical to the base tokenizer, even when the study uses <64 targets.
    label_tokenizer = replace(
        pipeline.model.config, prediction_length=y.shape[1]
    ).create_tokenizer()
    inputs, attention, scale = pipeline.tokenizer.context_input_transform(torch.from_numpy(x))
    if not torch.isfinite(scale).all():
        raise ValueError("L'échelle des mesures historiques dépasse la plage numérique de Chronos.")
    labels, label_mask = label_tokenizer.label_input_transform(torch.from_numpy(y), scale)
    labels = labels.masked_fill(~label_mask, -100)

    def loss_at(indices: Any) -> Any:
        loss = model(
            input_ids=inputs[indices],
            attention_mask=attention[indices],
            labels=labels[indices],
            use_cache=False,
        ).loss
        if not torch.isfinite(loss):
            raise ValueError("L'ajustement de Chronos a produit une perte non finie.")
        return loss

    def training_loss() -> float:
        model.eval()
        total = 0.0
        with torch.no_grad():
            for start in range(0, count, _BATCH_SIZE):
                stop = min(start + _BATCH_SIZE, count)
                total += float(loss_at(slice(start, stop)).item()) * (stop - start)
        return total / count

    with TORCH_RNG_LOCK, torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(settings.seed)
        initial_loss = training_loss()
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate)
        updates = 0
        for _ in range(settings.epochs):
            indices = torch.randperm(count)
            for batch in indices.split(_BATCH_SIZE):
                optimizer.zero_grad(set_to_none=True)
                loss_at(batch).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                updates += 1
        optimizer.zero_grad(set_to_none=True)
        final_loss = training_loss()
    summary = ChronosTuningSummary(
        **settings.model_dump(),
        training_windows=count,
        updates=updates,
        context_length=x.shape[1],
        target_length=y.shape[1],
        initial_loss=initial_loss,
        final_loss=final_loss,
    )
    # Hub layout is '<cache>/models--…/snapshots/<revision>'. Never write a tuned model there.
    cache = Path(cache_dir).resolve() if cache_dir is not None else snapshot.resolve().parents[2]
    return TunedChronosForecaster(summary, pipeline, _point_predictor(torch, pipeline, seed), cache)


def load_tuned_chronos(directory: str | Path, *, seed: int | None = None) -> TunedChronosForecaster:
    """Load an independent safetensors checkpoint without consulting the Hub or the base weights."""
    root = Path(directory).resolve()
    files = ("tuning.json", "config.json", "generation_config.json", "model.safetensors")
    if any(not (root / name).is_file() or (root / name).is_symlink() for name in files):
        raise ValueError("Le dossier du modèle Chronos ajusté est incomplet.")
    summary = ChronosTuningSummary.model_validate_json((root / "tuning.json").read_bytes())
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    tiny = {
        "model_type": "t5",
        "d_model": 256,
        "d_ff": 1024,
        "d_kv": 64,
        "num_layers": 4,
        "num_decoder_layers": 4,
        "num_heads": 4,
        "vocab_size": 4096,
    }
    if (
        not isinstance(config, dict)
        or "auto_map" in config
        or any(config.get(k) != v for k, v in tiny.items())
        or not isinstance(config.get("chronos_config"), dict)
        or config["chronos_config"].get("tokenizer_class") != "MeanScaleUniformBins"
    ):
        raise ValueError("La configuration du dossier ne correspond pas à Chronos-T5 Tiny.")
    torch, chronos, _ = _chronos_runtime()
    pipeline = _load_cpu_pipeline(torch, chronos, root)
    predictor = _point_predictor(torch, pipeline, summary.seed if seed is None else seed)
    return TunedChronosForecaster(summary, pipeline, predictor, root)
