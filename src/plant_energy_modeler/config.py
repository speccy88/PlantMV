"""Typed, versioned configuration for Feature 001 preparation recipes."""

from __future__ import annotations

import json
from datetime import datetime, time
from enum import StrEnum
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from plant_energy_modeler import __version__
from plant_energy_modeler.errors import ConfigurationError

SCHEMA_VERSION = "0.1"


class StrictModel(BaseModel):
    """Base model that rejects misspelled or future-only settings."""

    model_config = ConfigDict(extra="forbid")


class SourceFormat(StrEnum):
    CSV = "csv"
    XLSX = "xlsx"
    PARQUET = "parquet"


class QuantityKind(StrEnum):
    INTERVAL_AVERAGE_POWER = "interval_average_power"
    INSTANTANEOUS_POWER = "instantaneous_power"
    INTERVAL_ENERGY = "interval_energy"


class TimestampRole(StrEnum):
    SAMPLE_TIME = "sample_time"
    INTERVAL_START = "interval_start"
    INTERVAL_END = "interval_end"


class SourceUnit(StrEnum):
    MW = "MW"
    KW = "kW"
    MWH = "MWh"
    KWH = "kWh"


class LastIntervalPolicy(StrEnum):
    EXCLUDE = "exclude"
    USE_EXPLICIT_END = "use_explicit_end"
    USE_NOMINAL_IF_CONFIGURED = "use_nominal_if_configured"


class AmbiguousTimePolicy(StrEnum):
    RAISE = "raise"
    INFER = "infer"
    FIRST = "first"
    SECOND = "second"
    NAT = "nat"


class NonexistentTimePolicy(StrEnum):
    RAISE = "raise"
    SHIFT_FORWARD = "shift_forward"
    SHIFT_BACKWARD = "shift_backward"
    NAT = "nat"


class Frequency(StrEnum):
    HOURLY = "hourly"
    DAILY = "daily"


class ProcessOperation(StrEnum):
    TIME_WEIGHTED_MEAN = "time_weighted_mean"
    MEAN = "mean"
    SUM = "sum"
    MINIMUM = "min"
    MAXIMUM = "max"
    FIRST = "first"
    LAST = "last"


class DuplicatePolicy(StrEnum):
    ERROR = "error"
    KEEP_FIRST = "keep_first"
    KEEP_LAST = "keep_last"
    AGGREGATE = "aggregate"


class DuplicateAggregation(StrEnum):
    MEAN = "mean"
    SUM = "sum"
    MINIMUM = "min"
    MAXIMUM = "max"


class NegativeEnergyPolicy(StrEnum):
    FLAG = "flag"
    ERROR = "error"


class CsvOptions(StrictModel):
    delimiter: str = Field(default=",", min_length=1, max_length=1)
    encoding: str = "utf-8"
    decimal: str = Field(default=".", pattern=r"^[.,]$")
    header_row: int = Field(default=0, ge=0)


class DataSourceConfig(StrictModel):
    path: Path
    format: SourceFormat
    sheet: str | None = None
    csv_options: CsvOptions | None = None
    timestamp_column: str = Field(min_length=1)
    target_column: str = Field(min_length=1)
    process_columns: list[str] = Field(default_factory=list)

    @field_validator("process_columns")
    @classmethod
    def unique_process_columns(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("process_columns must not contain duplicates")
        if any(not column for column in value):
            raise ValueError("process column names must not be empty")
        return value

    @model_validator(mode="after")
    def validate_source_options(self) -> DataSourceConfig:
        if self.timestamp_column == self.target_column:
            raise ValueError("timestamp_column and target_column must be different")
        selected = {self.timestamp_column, self.target_column}
        duplicates = selected.intersection(self.process_columns)
        if duplicates:
            raise ValueError(
                f"process columns overlap timestamp/target columns: {sorted(duplicates)}"
            )
        if self.format == SourceFormat.XLSX and self.sheet is None:
            raise ValueError("data.sheet must select a worksheet for an XLSX source")
        if self.format != SourceFormat.XLSX and self.sheet is not None:
            raise ValueError("data.sheet is only valid for an XLSX source")
        if self.format == SourceFormat.CSV and self.csv_options is None:
            raise ValueError("data.csv_options must be explicit for a CSV source")
        if self.format != SourceFormat.CSV and self.csv_options is not None:
            raise ValueError("data.csv_options is only valid for a CSV source")
        return self


class TimeConfig(StrictModel):
    source_timezone: str | None = None
    plant_timezone: str = "America/Toronto"
    ambiguous_time_policy: AmbiguousTimePolicy = AmbiguousTimePolicy.RAISE
    nonexistent_time_policy: NonexistentTimePolicy = NonexistentTimePolicy.RAISE
    plant_day_start: time = time(0, 0)

    @field_validator("source_timezone", "plant_timezone")
    @classmethod
    def validate_timezone(cls, value: str | None) -> str | None:
        if value is None:
            return value
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"unknown IANA time zone: {value}") from exc
        return value

    @field_serializer("plant_day_start")
    def serialize_day_start(self, value: time) -> str:
        return value.strftime("%H:%M")


class TargetConfig(StrictModel):
    quantity_kind: QuantityKind
    timestamp_role: TimestampRole
    source_unit: SourceUnit
    interval_end_column: str | None = None
    nominal_interval_minutes: float | None = Field(default=None, gt=0)
    last_interval_policy: LastIntervalPolicy = LastIntervalPolicy.EXCLUDE

    @model_validator(mode="after")
    def validate_semantics(self) -> TargetConfig:
        power_units = {SourceUnit.MW, SourceUnit.KW}
        energy_units = {SourceUnit.MWH, SourceUnit.KWH}
        if (
            self.quantity_kind
            in {
                QuantityKind.INTERVAL_AVERAGE_POWER,
                QuantityKind.INSTANTANEOUS_POWER,
            }
            and self.source_unit not in power_units
        ):
            raise ValueError(f"{self.quantity_kind.value} requires MW or kW")
        if (
            self.quantity_kind == QuantityKind.INTERVAL_ENERGY
            and self.source_unit not in energy_units
        ):
            raise ValueError("interval_energy requires MWh or kWh")
        if self.quantity_kind == QuantityKind.INSTANTANEOUS_POWER:
            if self.timestamp_role != TimestampRole.SAMPLE_TIME:
                raise ValueError("instantaneous_power requires timestamp_role='sample_time'")
            if self.interval_end_column is not None:
                raise ValueError("instantaneous_power cannot use interval_end_column")
            if self.last_interval_policy != LastIntervalPolicy.EXCLUDE:
                raise ValueError(
                    "instantaneous_power has no edge extrapolation; "
                    "use last_interval_policy='exclude'"
                )
        elif self.timestamp_role == TimestampRole.SAMPLE_TIME:
            raise ValueError(f"{self.quantity_kind.value} requires interval_start or interval_end")
        if (
            self.interval_end_column is not None
            and self.timestamp_role != TimestampRole.INTERVAL_START
        ):
            raise ValueError(
                "interval_end_column is only meaningful when timestamps mark interval starts"
            )
        if self.last_interval_policy == LastIntervalPolicy.USE_EXPLICIT_END:
            if (
                self.timestamp_role != TimestampRole.INTERVAL_START
                or self.interval_end_column is None
            ):
                raise ValueError(
                    "use_explicit_end requires timestamp_role='interval_start' "
                    "and interval_end_column"
                )
        if (
            self.last_interval_policy == LastIntervalPolicy.USE_NOMINAL_IF_CONFIGURED
            and self.nominal_interval_minutes is None
        ):
            raise ValueError("use_nominal_if_configured requires nominal_interval_minutes")
        return self


class ProcessAggregation(StrictModel):
    column: str = Field(min_length=1)
    operation: ProcessOperation
    unit_label: str | None = None


class AggregationConfig(StrictModel):
    frequency: Frequency
    process_aggregations: list[ProcessAggregation] = Field(
        default_factory=list, alias="process_columns"
    )
    completeness_threshold: float = Field(default=0.95, ge=0, le=1)

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    @field_validator("process_aggregations")
    @classmethod
    def unique_aggregation_columns(
        cls, value: list[ProcessAggregation]
    ) -> list[ProcessAggregation]:
        columns = [item.column for item in value]
        if len(columns) != len(set(columns)):
            raise ValueError("each process column must have exactly one aggregation")
        return value

    @field_serializer("process_aggregations")
    def serialize_process_aggregations(
        self, value: list[ProcessAggregation]
    ) -> list[dict[str, object]]:
        return [item.model_dump(mode="json") for item in value]


class QualityPolicy(StrictModel):
    duplicate_policy: DuplicatePolicy = DuplicatePolicy.ERROR
    duplicate_aggregation: DuplicateAggregation | None = None
    negative_energy_policy: NegativeEnergyPolicy = NegativeEnergyPolicy.FLAG
    maximum_gap_minutes: float | None = Field(default=None, gt=0)
    drop_incomplete_periods: bool = False

    @model_validator(mode="after")
    def validate_duplicate_policy(self) -> QualityPolicy:
        if (
            self.duplicate_policy == DuplicatePolicy.AGGREGATE
            and self.duplicate_aggregation is None
        ):
            raise ValueError("duplicate_policy='aggregate' requires duplicate_aggregation")
        if (
            self.duplicate_policy != DuplicatePolicy.AGGREGATE
            and self.duplicate_aggregation is not None
        ):
            raise ValueError("duplicate_aggregation is only valid for duplicate_policy='aggregate'")
        return self


class PreparationRecipe(StrictModel):
    schema_version: str = SCHEMA_VERSION
    project_name: str = Field(min_length=1)
    description: str | None = None
    created_at: datetime
    application_version: str = __version__
    data: DataSourceConfig
    time: TimeConfig
    target: TargetConfig
    aggregation: AggregationConfig
    quality: QualityPolicy = Field(default_factory=QualityPolicy)

    @field_validator("schema_version")
    @classmethod
    def supported_schema(cls, value: str) -> str:
        if value != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {value!r}; expected {SCHEMA_VERSION!r}")
        return value

    @field_validator("created_at")
    @classmethod
    def created_at_must_be_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must include a UTC offset")
        return value

    @model_validator(mode="after")
    def validate_cross_settings(self) -> PreparationRecipe:
        configured = set(self.data.process_columns)
        aggregated = {item.column for item in self.aggregation.process_aggregations}
        if configured != aggregated:
            raise ValueError(
                "every data.process_columns entry requires exactly one aggregation; "
                f"missing={sorted(configured - aggregated)}, "
                f"extra={sorted(aggregated - configured)}"
            )
        if self.target.interval_end_column in {
            self.data.timestamp_column,
            self.data.target_column,
            *self.data.process_columns,
        }:
            raise ValueError("interval_end_column must be a separate source column")
        if (
            self.target.quantity_kind == QuantityKind.INSTANTANEOUS_POWER
            and self.quality.maximum_gap_minutes is None
        ):
            raise ValueError("instantaneous_power requires quality.maximum_gap_minutes")
        return self

    def resolved(self, base_directory: Path) -> PreparationRecipe:
        """Return a copy whose relative source path is resolved from a recipe directory."""

        from plant_energy_modeler.dataset_library import LIBRARY_PREFIX, resolve_reference

        source_path = self.data.path
        if source_path.as_posix().startswith(LIBRARY_PREFIX):
            source_path = resolve_reference(source_path.as_posix())
        elif not source_path.is_absolute():
            source_path = (base_directory / source_path).resolve()
        return self.model_copy(update={"data": self.data.model_copy(update={"path": source_path})})


def load_recipe(path: Path) -> PreparationRecipe:
    """Load and validate a JSON recipe, resolving its source path from the recipe file."""

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        recipe_payload = raw["recipe"] if isinstance(raw, dict) and "recipe" in raw else raw
        recipe = PreparationRecipe.model_validate(recipe_payload)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ConfigurationError(f"Invalid preparation recipe {path}: {exc}") from exc
    return recipe.resolved(path.parent)
