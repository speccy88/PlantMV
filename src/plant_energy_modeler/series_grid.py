# ruff: noqa: RUF001
"""Display settings of a named time-series chart in a variable grid."""

from __future__ import annotations

from typing import Annotated, Literal, Self
from uuid import uuid4

from pydantic import Field, FiniteFloat, field_validator, model_validator

from plant_energy_modeler.config import StrictModel


class GridScale(StrictModel):
    minimum: FiniteFloat | None = None
    maximum: FiniteFloat | None = None

    @model_validator(mode="after")
    def increasing_bounds(self) -> Self:
        if self.minimum is not None and self.maximum is not None and self.minimum >= self.maximum:
            raise ValueError("Le minimum Y doit être inférieur au maximum Y.")
        return self


class GridCurve(GridScale):
    variable: str
    color: Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")]
    side: Literal["Gauche", "Droite"] = "Gauche"
    axis_visible: bool = True


class GridChart(GridScale):
    id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")] = Field(
        default_factory=lambda: uuid4().hex
    )
    title: str = Field(min_length=1, max_length=150)
    visible: bool = True
    shared_y: bool = True
    color_mode: Literal["Par variable", "Par groupe"] = "Par variable"
    curves: list[GridCurve] = Field(default_factory=list)

    @field_validator("title", mode="before")
    @classmethod
    def chart_name(cls, value: object) -> str:
        value = value.strip() if isinstance(value, str) else ""
        if not value or any(ord(c) < 32 for c in value):
            raise ValueError("Saisissez un titre sur une seule ligne.")
        return value

    @field_validator("curves")
    @classmethod
    def unique_variables(cls, curves: list[GridCurve]) -> list[GridCurve]:
        if len({c.variable for c in curves}) != len(curves):
            raise ValueError("Une variable ne peut figurer qu’une fois dans le même graphique.")
        return curves
