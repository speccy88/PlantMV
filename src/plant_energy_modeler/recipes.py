"""Typed, closed recipes for Feature 002 feature engineering and filtering."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import Field, field_validator, model_validator

from plant_energy_modeler import __version__
from plant_energy_modeler.config import SCHEMA_VERSION, Frequency, StrictModel
from plant_energy_modeler.errors import ConfigurationError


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


class FeatureOperation(StrEnum):
    ADD = "add"
    SUBTRACT = "subtract"
    MULTIPLY = "multiply"
    DIVIDE = "divide"
    LAG = "lag"
    ROLLING_MEAN = "rolling_mean"


class DivisionZeroPolicy(StrEnum):
    MISSING_WITH_WARNING = "missing_with_warning"
    ERROR = "error"


class LagDirection(StrEnum):
    EARLIER_SOURCE_TO_CURRENT = "earlier_source_to_current"


class FeatureDefinition(StrictModel):
    """One safe feature operation with no expression-language escape hatch."""

    name: str = Field(min_length=1)
    operation: FeatureOperation
    inputs: list[str] = Field(min_length=1)
    unit_label: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    order: int = Field(ge=0)
    zero_denominator_policy: DivisionZeroPolicy | None = None
    periods: int | None = Field(default=None, ge=1)
    lag_direction: LagDirection | None = None
    window: int | None = Field(default=None, ge=1)
    min_periods: int | None = Field(default=None, ge=1)
    include_current: bool | None = None

    @field_validator("name", "unit_label", "rationale")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator("inputs")
    @classmethod
    def inputs_must_not_be_blank(cls, value: list[str]) -> list[str]:
        if any(not item.strip() for item in value):
            raise ValueError("feature inputs must not be blank")
        return [item.strip() for item in value]

    @model_validator(mode="after")
    def validate_operation_settings(self) -> FeatureDefinition:
        binary = {
            FeatureOperation.ADD,
            FeatureOperation.SUBTRACT,
            FeatureOperation.MULTIPLY,
            FeatureOperation.DIVIDE,
        }
        temporal_fields = (self.periods, self.lag_direction, self.window, self.min_periods)
        if self.operation in binary:
            if len(self.inputs) != 2:
                raise ValueError(f"{self.operation.value} requires exactly two ordered inputs")
            if (
                any(value is not None for value in temporal_fields)
                or self.include_current is not None
            ):
                raise ValueError(f"{self.operation.value} cannot use lag or rolling settings")
            if self.operation == FeatureOperation.DIVIDE:
                if self.zero_denominator_policy is None:
                    self.zero_denominator_policy = DivisionZeroPolicy.MISSING_WITH_WARNING
            elif self.zero_denominator_policy is not None:
                raise ValueError("zero_denominator_policy is only valid for divide")
            return self

        if len(self.inputs) != 1:
            raise ValueError(f"{self.operation.value} requires exactly one input")
        if self.zero_denominator_policy is not None:
            raise ValueError("zero_denominator_policy is only valid for divide")
        if self.operation == FeatureOperation.LAG:
            if self.periods is None:
                raise ValueError("lag requires a positive periods setting")
            if self.lag_direction is None:
                self.lag_direction = LagDirection.EARLIER_SOURCE_TO_CURRENT
            if (
                self.window is not None
                or self.min_periods is not None
                or self.include_current is not None
            ):
                raise ValueError("lag cannot use rolling settings")
            return self

        if self.window is None:
            raise ValueError("rolling_mean requires a positive window")
        if self.periods is not None or self.lag_direction is not None:
            raise ValueError("rolling_mean cannot use lag settings")
        if self.min_periods is None:
            self.min_periods = self.window
        if self.min_periods > self.window:
            raise ValueError("rolling_mean min_periods cannot exceed window")
        if self.include_current is None:
            self.include_current = True
        return self


class FeatureSetRecipe(StrictModel):
    schema_version: str = SCHEMA_VERSION
    project_name: str = Field(min_length=1)
    created_at: datetime = Field(default_factory=_utc_now)
    application_version: str = __version__
    prepared_data_path: Path
    prepared_frequency: Frequency
    features: list[FeatureDefinition] = Field(default_factory=list)

    @field_validator("schema_version")
    @classmethod
    def supported_schema(cls, value: str) -> str:
        if value != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {value!r}; expected {SCHEMA_VERSION!r}")
        return value

    @field_validator("project_name")
    @classmethod
    def project_name_must_not_be_blank(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator("created_at")
    @classmethod
    def created_at_must_be_aware(cls, value: datetime) -> datetime:
        return _aware(value, "created_at")

    @model_validator(mode="after")
    def validate_feature_graph(self) -> FeatureSetRecipe:
        names = [definition.name for definition in self.features]
        orders = [definition.order for definition in self.features]
        if len(names) != len(set(names)):
            raise ValueError("feature names must be unique")
        if len(orders) != len(set(orders)):
            raise ValueError("feature order values must be unique")

        definitions = {definition.name: definition for definition in self.features}
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(name: str) -> None:
            if name in visiting:
                raise ValueError(f"cyclic feature dependency includes {name!r}")
            if name in visited:
                return
            visiting.add(name)
            for dependency in definitions[name].inputs:
                if dependency in definitions:
                    visit(dependency)
            visiting.remove(name)
            visited.add(name)

        for name in names:
            visit(name)
        for definition in self.features:
            for dependency in definition.inputs:
                dependency_definition = definitions.get(dependency)
                if (
                    dependency_definition is not None
                    and dependency_definition.order >= definition.order
                ):
                    raise ValueError(
                        f"feature {definition.name!r} depends on {dependency!r}, which must have "
                        "an earlier order"
                    )
        return self

    def ordered_features(self) -> list[FeatureDefinition]:
        return sorted(self.features, key=lambda item: item.order)

    def resolved(self, base_directory: Path) -> FeatureSetRecipe:
        path = self.prepared_data_path
        if not path.is_absolute():
            path = (base_directory / path).resolve()
        return self.model_copy(update={"prepared_data_path": path})


class ReferencePopulationKind(StrEnum):
    ALL_NONMISSING = "all_nonmissing"
    DATE_RANGE = "date_range"


class ReferencePopulation(StrictModel):
    kind: ReferencePopulationKind = ReferencePopulationKind.ALL_NONMISSING
    start_utc: datetime | None = None
    end_utc: datetime | None = None

    @field_validator("start_utc", "end_utc")
    @classmethod
    def boundaries_must_be_aware(cls, value: datetime | None) -> datetime | None:
        return value if value is None else _aware(value, "reference boundary")

    @model_validator(mode="after")
    def validate_range(self) -> ReferencePopulation:
        if self.kind == ReferencePopulationKind.ALL_NONMISSING:
            if self.start_utc is not None or self.end_utc is not None:
                raise ValueError("all_nonmissing reference cannot define date boundaries")
            return self
        if self.start_utc is None and self.end_utc is None:
            raise ValueError("date_range reference requires start_utc or end_utc")
        if (
            self.start_utc is not None
            and self.end_utc is not None
            and self.start_utc >= self.end_utc
        ):
            raise ValueError("reference end_utc must be later than start_utc")
        return self


class OutlierMethod(StrEnum):
    IQR = "iqr"
    STANDARD_DEVIATION = "standard_deviation"


class OutlierTail(StrEnum):
    BOTH = "both"
    LOWER = "lower"
    UPPER = "upper"


class OutlierFlagDefinition(StrictModel):
    name: str = Field(min_length=1)
    column: str = Field(min_length=1)
    method: OutlierMethod
    multiplier: float | None = Field(default=None, gt=0)
    tail: OutlierTail = OutlierTail.BOTH
    reference: ReferencePopulation = Field(default_factory=ReferencePopulation)
    rationale: str = Field(min_length=1)
    order: int = Field(ge=0)
    active: bool = True

    @field_validator("name", "column", "rationale")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator("multiplier")
    @classmethod
    def multiplier_must_be_finite(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("flag multiplier must be finite")
        return value

    @model_validator(mode="after")
    def default_multiplier(self) -> OutlierFlagDefinition:
        if self.multiplier is None:
            self.multiplier = 1.5 if self.method == OutlierMethod.IQR else 3.0
        return self


class FilterOperation(StrEnum):
    DATE_RANGE = "date_range"
    REQUIRE_NONMISSING = "require_nonmissing"
    MINIMUM = "minimum"
    MAXIMUM = "maximum"
    PRODUCTION_STOP = "production_stop"
    EXCLUDE_FLAGGED = "exclude_flagged"
    MANUAL_EXCLUSION = "manual_exclusion"


class FilterDefinition(StrictModel):
    name: str = Field(min_length=1)
    operation: FilterOperation
    order: int = Field(ge=0)
    active: bool = True
    reason: str = Field(min_length=1)
    column: str | None = None
    start_utc: datetime | None = None
    end_utc: datetime | None = None
    threshold: float | None = None
    flag_name: str | None = None
    timestamps: list[datetime] | None = None

    @field_validator("name", "reason")
    @classmethod
    def required_text_must_not_be_blank(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator("column", "flag_name")
    @classmethod
    def optional_text_must_not_be_blank(cls, value: str | None) -> str | None:
        return None if value is None else _nonblank(value)

    @field_validator("start_utc", "end_utc")
    @classmethod
    def filter_boundaries_must_be_aware(cls, value: datetime | None) -> datetime | None:
        return value if value is None else _aware(value, "filter boundary")

    @field_validator("threshold")
    @classmethod
    def threshold_must_be_finite(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("filter threshold must be finite")
        return value

    @field_validator("timestamps")
    @classmethod
    def manual_timestamps_must_be_aware(cls, value: list[datetime] | None) -> list[datetime] | None:
        if value is None:
            return None
        normalized = [_aware(item, "manual exclusion timestamp") for item in value]
        instants = [item.astimezone(UTC) for item in normalized]
        if len(instants) != len(set(instants)):
            raise ValueError("manual exclusion timestamps must be unique instants")
        return normalized

    @model_validator(mode="after")
    def validate_operation_settings(self) -> FilterDefinition:
        if self.operation == FilterOperation.DATE_RANGE:
            if self.start_utc is None and self.end_utc is None:
                raise ValueError("date_range requires start_utc or end_utc")
            if (
                self.start_utc is not None
                and self.end_utc is not None
                and self.start_utc >= self.end_utc
            ):
                raise ValueError("date_range end_utc must be later than start_utc")
            if any(
                value is not None
                for value in (self.column, self.threshold, self.flag_name, self.timestamps)
            ):
                raise ValueError("date_range cannot use column, threshold, flag, or timestamps")
            return self

        if self.start_utc is not None or self.end_utc is not None:
            raise ValueError("date boundaries are only valid for date_range")
        if self.operation == FilterOperation.REQUIRE_NONMISSING:
            if self.column is None:
                raise ValueError("require_nonmissing requires column")
            self._reject_values(
                "require_nonmissing", self.threshold, self.flag_name, self.timestamps
            )
        elif self.operation in {
            FilterOperation.MINIMUM,
            FilterOperation.MAXIMUM,
            FilterOperation.PRODUCTION_STOP,
        }:
            if self.column is None or self.threshold is None:
                raise ValueError(f"{self.operation.value} requires column and threshold")
            self._reject_values(self.operation.value, self.flag_name, self.timestamps)
        elif self.operation == FilterOperation.EXCLUDE_FLAGGED:
            if self.flag_name is None:
                raise ValueError("exclude_flagged requires flag_name")
            self._reject_values("exclude_flagged", self.column, self.threshold, self.timestamps)
        elif self.operation == FilterOperation.MANUAL_EXCLUSION:
            if not self.timestamps:
                raise ValueError("manual_exclusion requires at least one timestamp")
            self._reject_values("manual_exclusion", self.column, self.threshold, self.flag_name)
        return self

    @staticmethod
    def _reject_values(operation: str, *values: object) -> None:
        if any(value is not None for value in values):
            raise ValueError(f"{operation} contains settings for another filter operation")


class FilterSetRecipe(StrictModel):
    schema_version: str = SCHEMA_VERSION
    project_name: str = Field(min_length=1)
    created_at: datetime = Field(default_factory=_utc_now)
    application_version: str = __version__
    flags: list[OutlierFlagDefinition] = Field(default_factory=list)
    filters: list[FilterDefinition] = Field(default_factory=list)

    @field_validator("schema_version")
    @classmethod
    def supported_schema(cls, value: str) -> str:
        if value != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {value!r}; expected {SCHEMA_VERSION!r}")
        return value

    @field_validator("project_name")
    @classmethod
    def project_name_must_not_be_blank(cls, value: str) -> str:
        return _nonblank(value)

    @field_validator("created_at")
    @classmethod
    def created_at_must_be_aware(cls, value: datetime) -> datetime:
        return _aware(value, "created_at")

    @model_validator(mode="after")
    def validate_names_and_references(self) -> FilterSetRecipe:
        flag_names = [definition.name for definition in self.flags]
        flag_orders = [definition.order for definition in self.flags]
        filter_names = [definition.name for definition in self.filters]
        filter_orders = [definition.order for definition in self.filters]
        if len(flag_names) != len(set(flag_names)):
            raise ValueError("outlier flag names must be unique")
        if len(flag_orders) != len(set(flag_orders)):
            raise ValueError("outlier flag order values must be unique")
        if len(filter_names) != len(set(filter_names)):
            raise ValueError("filter names must be unique")
        if len(filter_orders) != len(set(filter_orders)):
            raise ValueError("filter order values must be unique")
        known_flags = set(flag_names)
        for definition in self.filters:
            if (
                definition.operation == FilterOperation.EXCLUDE_FLAGGED
                and definition.flag_name not in known_flags
            ):
                raise ValueError(
                    f"filter {definition.name!r} references unknown flag {definition.flag_name!r}"
                )
        return self

    def ordered_flags(self) -> list[OutlierFlagDefinition]:
        return sorted(self.flags, key=lambda item: item.order)

    def ordered_filters(self) -> list[FilterDefinition]:
        return sorted(self.filters, key=lambda item: item.order)


def _load_payload(path: Path, expected_kind: str) -> dict[str, object]:
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"Invalid {expected_kind} recipe {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigurationError(f"Invalid {expected_kind} recipe {path}: root must be an object")
    recipe = raw.get("recipe", raw)
    if not isinstance(recipe, dict):
        raise ConfigurationError(f"Invalid {expected_kind} recipe {path}: recipe must be an object")
    return recipe


def load_feature_recipe(path: Path) -> FeatureSetRecipe:
    """Load a direct or saved-wrapper feature recipe."""

    try:
        recipe = FeatureSetRecipe.model_validate(_load_payload(path, "feature"))
    except (ValueError, TypeError) as exc:
        raise ConfigurationError(f"Invalid feature recipe {path}: {exc}") from exc
    return recipe.resolved(path.parent)


def load_filter_recipe(path: Path) -> FilterSetRecipe:
    """Load a direct or saved-wrapper flag/filter recipe."""

    try:
        return FilterSetRecipe.model_validate(_load_payload(path, "filter"))
    except (ValueError, TypeError) as exc:
        raise ConfigurationError(f"Invalid filter recipe {path}: {exc}") from exc
