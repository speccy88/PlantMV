"""Typed, replayable configuration for the Feature 003 modeling core."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator

from plant_energy_modeler import __version__
from plant_energy_modeler.config import SCHEMA_VERSION, Frequency, StrictModel
from plant_energy_modeler.errors import ConfigurationError

DEFAULT_MODEL_TERM_LIMIT = 5
DEFAULT_REPLAY_RELATIVE_TOLERANCE = 1e-9
DEFAULT_REPLAY_ABSOLUTE_TOLERANCE = 1e-12


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _nonblank(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError("value must not be blank")
    return stripped


def _aware(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must include a UTC offset")
    return value


class SplitKind(StrEnum):
    """The two chronological split contracts supported in P0."""

    CUTOFF = "cutoff"
    EXPLICIT_RANGES = "explicit_ranges"


class ChronologicalSplit(StrictModel):
    """One cutoff or two ordered, half-open UTC ranges; never a random split."""

    kind: SplitKind
    cutoff_utc: datetime | None = None
    train_start_utc: datetime | None = None
    train_end_utc: datetime | None = None
    validation_start_utc: datetime | None = None
    validation_end_utc: datetime | None = None

    @field_validator(
        "cutoff_utc",
        "train_start_utc",
        "train_end_utc",
        "validation_start_utc",
        "validation_end_utc",
    )
    @classmethod
    def boundaries_must_be_aware(cls, value: datetime | None) -> datetime | None:
        return value if value is None else _aware(value, "split boundary")

    @model_validator(mode="after")
    def validate_split_fields(self) -> ChronologicalSplit:
        range_values = (
            self.train_start_utc,
            self.train_end_utc,
            self.validation_start_utc,
            self.validation_end_utc,
        )
        if self.kind == SplitKind.CUTOFF:
            if self.cutoff_utc is None:
                raise ValueError("cutoff split requires cutoff_utc")
            if any(value is not None for value in range_values):
                raise ValueError("cutoff split cannot contain explicit range boundaries")
            return self

        if self.cutoff_utc is not None:
            raise ValueError("explicit_ranges split cannot contain cutoff_utc")
        if any(value is None for value in range_values):
            raise ValueError(
                "explicit_ranges requires train_start_utc, train_end_utc, "
                "validation_start_utc, and validation_end_utc"
            )
        assert self.train_start_utc is not None
        assert self.train_end_utc is not None
        assert self.validation_start_utc is not None
        assert self.validation_end_utc is not None
        if self.train_start_utc >= self.train_end_utc:
            raise ValueError("train_end_utc must be later than train_start_utc")
        if self.validation_start_utc >= self.validation_end_utc:
            raise ValueError("validation_end_utc must be later than validation_start_utc")
        if self.train_end_utc > self.validation_start_utc:
            raise ValueError(
                "training and validation ranges must not overlap, and validation must be later"
            )
        return self


class ReplayTolerance(StrictModel):
    """Declared all-close contract for unchanged-input numerical replay."""

    relative: float = Field(default=DEFAULT_REPLAY_RELATIVE_TOLERANCE, ge=0)
    absolute: float = Field(default=DEFAULT_REPLAY_ABSOLUTE_TOLERANCE, ge=0)
    formula: Literal["abs(actual - expected) <= absolute + relative * abs(expected)"] = (
        "abs(actual - expected) <= absolute + relative * abs(expected)"
    )
    equal_nan: Literal[False] = False

    @field_validator("relative", "absolute", mode="before")
    @classmethod
    def tolerance_must_be_finite(cls, value: object) -> object:
        try:
            numeric = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return value
        if not math.isfinite(numeric):
            raise ValueError("replay tolerances must be finite")
        return value


class ModelRunRecipe(StrictModel):
    """Complete effective settings for one paired OLS/PLS candidate run."""

    schema_version: str = SCHEMA_VERSION
    project_name: str = Field(min_length=1)
    created_at: datetime = Field(default_factory=_utc_now)
    application_version: str = __version__
    prepared_features_path: Path
    included_rows_path: Path
    feature_recipe_path: Path
    filter_recipe_path: Path
    target_column: str = Field(min_length=1)
    model_terms: list[str] = Field(min_length=1)
    prepared_frequency: Frequency
    model_term_limit: int = Field(default=DEFAULT_MODEL_TERM_LIMIT, ge=1)
    split: ChronologicalSplit
    pls_components: int = Field(ge=1)
    validation_used_iteratively: bool = False
    replay_tolerance: ReplayTolerance = Field(default_factory=ReplayTolerance)

    @field_validator("schema_version")
    @classmethod
    def supported_schema(cls, value: str) -> str:
        if value != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {value!r}; expected {SCHEMA_VERSION!r}")
        return value

    @field_validator("project_name", "target_column")
    @classmethod
    def required_text_must_not_be_blank(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator("model_terms")
    @classmethod
    def terms_must_be_unique_and_nonblank(cls, value: list[str]) -> list[str]:
        normalized = [_nonblank(item) for item in value]
        if len(normalized) != len(set(normalized)):
            raise ValueError("model_terms must be unique")
        return normalized

    @field_validator("created_at")
    @classmethod
    def created_at_must_be_aware(cls, value: datetime) -> datetime:
        return _aware(value, "created_at")

    @model_validator(mode="after")
    def validate_candidate(self) -> ModelRunRecipe:
        if self.target_column in self.model_terms:
            raise ValueError("target_column cannot also be a model term")
        if len(self.model_terms) > self.model_term_limit:
            raise ValueError(
                f"selected {len(self.model_terms)} model terms but saved model_term_limit is "
                f"{self.model_term_limit}; the default limit is {DEFAULT_MODEL_TERM_LIMIT}"
            )
        return self

    def resolved(self, base_directory: Path) -> ModelRunRecipe:
        """Resolve all Feature 002 input paths relative to the recipe location."""

        updates: dict[str, Path] = {}
        for field_name in (
            "prepared_features_path",
            "included_rows_path",
            "feature_recipe_path",
            "filter_recipe_path",
        ):
            path = getattr(self, field_name)
            updates[field_name] = path if path.is_absolute() else (base_directory / path).resolve()
        return self.model_copy(update=updates)


def load_model_recipe(path: Path) -> ModelRunRecipe:
    """Load a direct model recipe or the recipe embedded in a saved model-run wrapper."""

    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"Invalid model recipe {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigurationError(f"Invalid model recipe {path}: root must be an object")
    artifact_kind = raw.get("artifact_kind")
    if "recipe" in raw and artifact_kind not in {None, "model_run"}:
        raise ConfigurationError(
            f"Invalid model recipe {path}: expected artifact_kind='model_run', "
            f"got {artifact_kind!r}"
        )
    payload = raw.get("recipe", raw)
    if not isinstance(payload, dict):
        raise ConfigurationError(f"Invalid model recipe {path}: recipe must be an object")
    try:
        recipe = ModelRunRecipe.model_validate(payload)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"Invalid model recipe {path}: {exc}") from exc
    if artifact_kind == "model_run" and raw.get("schema_version") != recipe.schema_version:
        raise ConfigurationError(
            f"Invalid model recipe {path}: model_run wrapper schema_version must be "
            f"{recipe.schema_version!r}"
        )
    return recipe.resolved(path.parent)
