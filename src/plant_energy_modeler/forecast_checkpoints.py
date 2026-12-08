# ruff: noqa: RUF001
"""Analysis-local snapshots of Chronos weights tuned for future forecasting."""

from __future__ import annotations

import hashlib
import re
import tempfile
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from importlib import import_module
from pathlib import Path
from typing import Annotated, Literal, Protocol
from uuid import uuid4

import pandas as pd
from pydantic import AwareDatetime, Field, model_validator

from plant_energy_modeler.analysis_catalog import analysis_write_lock
from plant_energy_modeler.chronos_forecast import (
    CHRONOS_CONTEXT_LIMIT,
    CHRONOS_HORIZON_LIMIT,
    CHRONOS_MODEL_ID,
    CHRONOS_REVISION,
)
from plant_energy_modeler.chronos_tuning import ChronosTuningSummary, TunedChronosForecaster
from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ConfigurationError, PersistenceError
from plant_energy_modeler.forecasting import ForecastSettings
from plant_energy_modeler.workbench import _atomic_write

_FILES = ("config.json", "generation_config.json", "model.safetensors", "tuning.json")
_ID = re.compile(r"[0-9a-f]{32}")
type _Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class _TrainedChronos(Protocol):
    @property
    def summary(self) -> ChronosTuningSummary: ...

    def save_pretrained(self, directory: Path) -> Path: ...


def _time(value: datetime | str, utc: bool) -> pd.Timestamp:
    if isinstance(value, str):
        # Forbid relative/partial dates before parsing at pandas' nanosecond precision.
        datetime.fromisoformat(value)
    elif not isinstance(value, datetime):
        raise ValueError("Un horodatage complet est nécessaire.")
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("Un horodatage complet est nécessaire.")
    if stamp.tz is not None:
        if not utc:
            raise ValueError("La convention des heures locales et UTC est incompatible.")
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp


class _TrainingRecord(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    id: str = Field(pattern=r"^[a-f0-9]{32}$")
    name: str = Field(min_length=1, max_length=150)
    saved_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    base_model: str = CHRONOS_MODEL_ID
    base_revision: str = CHRONOS_REVISION
    target: str = Field(min_length=1)
    time_column: str = Field(min_length=1)
    context_length: int = Field(ge=1, le=CHRONOS_CONTEXT_LIMIT)
    horizons: list[Annotated[int, Field(ge=1, le=CHRONOS_HORIZON_LIMIT)]] = Field(min_length=1)
    cadence_ns: int = Field(gt=0)
    utc: bool
    training_end: str
    training_scope: Literal["full_history"] = "full_history"
    seed: int = Field(ge=0, le=2**32 - 1)
    tuning: ChronosTuningSummary

    @model_validator(mode="after")
    def validate_record(self) -> _TrainingRecord:
        if self.horizons != sorted(set(self.horizons)) or self.target == self.time_column:
            raise ValueError("Cible, horodatage ou horizons incohérents.")
        if (
            self.base_model != CHRONOS_MODEL_ID
            or self.base_revision != CHRONOS_REVISION
            or self.base_model != self.tuning.model_id
            or self.base_revision != self.tuning.revision
            or self.context_length != self.tuning.context_length
            or self.horizons[-1] != self.tuning.target_length
            or self.seed != self.tuning.seed
        ):
            raise ValueError("Les métadonnées ne correspondent pas à l’ajustement Chronos épinglé.")
        if _time(self.training_end, self.utc).isoformat() != self.training_end:
            raise ValueError("L’horodatage de fin d’entraînement doit être en format ISO.")
        return self


class ChronosCheckpoint(_TrainingRecord):
    sha256: dict[str, _Digest]

    @model_validator(mode="after")
    def validate_signatures(self) -> ChronosCheckpoint:
        if set(self.sha256) != set(_FILES):
            raise ValueError("Les empreintes des fichiers du modèle sont incomplètes.")
        return self


def _local(path: Path) -> Path:
    if path.is_symlink() or path.is_junction():
        raise PersistenceError("Le modèle Chronos doit être enregistré directement dans l’analyse.")
    return path


def _store(workspace: Path) -> Path:
    return _local(workspace / "chronos_checkpoints")


def _model_files(directory: Path) -> list[Path]:
    if {p.name for p in _local(directory).iterdir()} != set(_FILES):
        raise PersistenceError(
            "Le répertoire du modèle Chronos ne contient pas les fichiers prévus."
        )
    paths = [_local(directory / name) for name in _FILES]
    if not all(p.is_file() for p in paths):
        raise PersistenceError("Un fichier du modèle Chronos est introuvable.")
    return paths


def _hash_files(paths: Iterable[Path]) -> dict[str, str]:
    result = {}
    for path in paths:
        with path.open("rb") as stream:
            result[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def _check_model(directory: Path, summary: ChronosTuningSummary) -> None:
    stored = ChronosTuningSummary.model_validate_json((directory / "tuning.json").read_bytes())
    if stored != summary:
        raise PersistenceError("Le résumé de l’ajustement ne correspond pas au manifeste.")
    try:
        safetensors = import_module("safetensors")
    except ImportError as exc:
        raise ConfigurationError("Installez les dépendances Hugging Face de PlantMV.") from exc
    try:
        with safetensors.safe_open(directory / "model.safetensors", framework="numpy") as weights:
            if not weights.keys():
                raise PersistenceError("Le fichier de poids Chronos est vide.")
    except safetensors.SafetensorError as exc:
        raise PersistenceError(
            "Le fichier de poids Chronos au format safetensors est invalide."
        ) from exc


def _manifest(directory: Path) -> ChronosCheckpoint:
    try:
        _local(directory)
        saved = ChronosCheckpoint.model_validate_json(
            _local(directory / "manifest.json").read_bytes()
        )
        if saved.id != directory.name:
            raise PersistenceError("L’identifiant du manifeste Chronos diffère de son répertoire.")
    except (OSError, ValueError) as exc:
        raise PersistenceError(
            f"Le manifeste Chronos {directory.name} est illisible ({exc})."
        ) from exc
    return saved


def list_chronos_checkpoints(
    workspace: Path, *, errors: list[str] | None = None
) -> list[ChronosCheckpoint]:
    """List published records without creating directories or reading large weight files."""
    store = _store(workspace)
    if not store.exists():
        return []
    records = []
    try:
        for path in store.iterdir():
            if _ID.fullmatch(path.name):
                try:
                    records.append(_manifest(path))
                except PersistenceError as exc:
                    if errors is None:
                        raise
                    errors.append(str(exc))
    except OSError as exc:
        raise PersistenceError(
            f"Le catalogue des modèles Chronos est inaccessible ({exc})."
        ) from exc
    return sorted(records, key=lambda item: item.saved_at, reverse=True)


def save_chronos_checkpoint(
    workspace: Path,
    *,
    name: str,
    settings: ForecastSettings,
    training_end: datetime | str,
    cadence: timedelta,
    utc: bool,
    model: _TrainedChronos,
) -> ChronosCheckpoint:
    """Publish a complete, independently named future-fit snapshot after explicit saving."""
    if settings.method != "foundation_tuned":
        raise ConfigurationError("Seul un modèle Chronos ajusté peut être enregistré ici.")
    store = _store(workspace)
    try:
        # Validate all caller-supplied metadata before creating any files.
        metadata = _TrainingRecord(
            id=uuid4().hex,
            name=name.strip(),
            target=settings.target,
            time_column=settings.time_column,
            context_length=settings.context_length,
            horizons=settings.horizons,
            seed=settings.seed,
            training_end=_time(training_end, utc).isoformat(),
            cadence_ns=pd.Timedelta(cadence).value,
            utc=utc,
            tuning=model.summary,
        )
        store.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=store, prefix=".enregistrement-") as temporary:
            staged = Path(temporary) / metadata.id
            staged.mkdir()
            directory = staged / "model"
            model.save_pretrained(directory)
            signatures = _hash_files(_model_files(directory))
            _check_model(directory, metadata.tuning)
            record = ChronosCheckpoint.model_validate(
                {**metadata.model_dump(), "sha256": signatures}
            )
            _atomic_write(staged / "manifest.json", record.model_dump_json(indent=2).encode())
            with analysis_write_lock(store):
                destination = _local(store / record.id)
                if destination.exists():
                    raise PersistenceError("L’identifiant du modèle Chronos est déjà utilisé.")
                staged.rename(destination)
        return record
    except (OSError, ValueError, OverflowError) as exc:
        raise PersistenceError(f"Impossible d’enregistrer ce modèle Chronos ({exc}).") from exc


def load_chronos_checkpoint(
    workspace: Path,
    checkpoint_id: str,
    *,
    settings: ForecastSettings,
    origin: datetime | str,
    cadence: timedelta,
    utc: bool,
) -> TunedChronosForecaster:
    """Reuse a saved fit only at a compatible future origin, after verifying every local file."""
    if not _ID.fullmatch(checkpoint_id):
        raise ConfigurationError("Identifiant du modèle Chronos invalide.")
    directory = _store(workspace) / checkpoint_id
    record = _manifest(directory)
    if (
        settings.method != "foundation_tuned"
        or settings.target != record.target
        or settings.time_column != record.time_column
        or settings.context_length != record.context_length
        or max(settings.horizons) > record.horizons[-1]
        or pd.Timedelta(cadence).value != record.cadence_ns
        or utc != record.utc
    ):
        raise ConfigurationError(
            "Réutilisez la cible, l’horodatage, la cadence et le contexte du modèle. "
            f"Ses horizons sont limités à {record.horizons[-1]} pas."
        )
    if _time(origin, utc) < _time(record.training_end, utc):
        raise ConfigurationError(
            "L’origine de prévision précède la fin de l’entraînement du modèle."
        )
    try:
        path = directory / "model"
        if _hash_files(_model_files(path)) != record.sha256:
            raise PersistenceError("Un fichier du modèle Chronos a changé depuis l’enregistrement.")
        _check_model(path, record.tuning)
    except (OSError, ValueError) as exc:
        raise PersistenceError(f"Impossible de vérifier le modèle Chronos ({exc}).") from exc
    from plant_energy_modeler.chronos_tuning import load_tuned_chronos

    return load_tuned_chronos(path, seed=record.seed)
