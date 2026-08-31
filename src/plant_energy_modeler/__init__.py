"""Headless data and energy preparation core for Plant Energy Modeler."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("plant-energy-modeler")
except PackageNotFoundError:  # pragma: no cover - editable/source-tree fallback
    __version__ = "0.1.0"

__all__ = ["__version__"]
