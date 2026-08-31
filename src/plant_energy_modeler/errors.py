"""Actionable domain errors raised by the headless preparation and modeling core."""


class PlantEnergyModelerError(Exception):
    """Base class for errors intended to be shown to the engineer."""


class ConfigurationError(PlantEnergyModelerError):
    """The saved preparation recipe is inconsistent or unsafe."""


class IngestionError(PlantEnergyModelerError):
    """A source file cannot be read without guessing its meaning."""


class TimeNormalizationError(PlantEnergyModelerError):
    """Source timestamps cannot be normalized under the declared policy."""


class EnergyIntegrationError(PlantEnergyModelerError):
    """Target intervals cannot be integrated under the declared semantics."""


class PersistenceError(PlantEnergyModelerError):
    """Prepared artifacts cannot be written or read."""


class FeatureEngineeringError(PlantEnergyModelerError):
    """A structured feature or outlier preview cannot be evaluated safely."""


class FilterError(PlantEnergyModelerError):
    """An included-row filter cannot be evaluated or audited safely."""


class ModelingError(PlantEnergyModelerError):
    """A shared model dataset or statistical fit cannot be built honestly."""
