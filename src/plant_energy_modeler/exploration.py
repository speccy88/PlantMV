"""Shared observation groups for exploratory views."""

from __future__ import annotations

from collections.abc import Collection
from typing import Literal

from pydantic import Field, model_validator

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.preprocessing import PreprocessingStep

Marker = Literal["circle", "square", "diamond", "triangle-up", "cross", "x"]


class ObservationGroup(StrictModel):
    name: str = Field(min_length=1, max_length=80)
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    marker: Marker = "circle"
    size: int = Field(default=7, ge=2, le=20)
    rows: list[int] = Field(default_factory=list)


class ObservationGroups(StrictModel):
    schema_version: Literal["0.1"] = "0.1"
    groups: list[ObservationGroup] = Field(default_factory=list)
    steps: list[PreprocessingStep] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def unique_assignments(self) -> ObservationGroups:
        names = [group.name.casefold() for group in self.groups]
        rows = [row for group in self.groups for row in group.rows]
        if (
            len(set(names)) != len(names)
            or len(set(rows)) != len(rows)
            or any(row < 0 for row in rows)
        ):
            raise ValueError(
                "Les noms de groupe et les identifiants de ligne doivent être uniques."
            )
        return self

    def assign(self, group: ObservationGroup, selection: Collection[int]) -> ObservationGroups:
        assigned = set(selection)
        groups = []
        for existing in self.groups:
            if existing.name == group.name:
                assigned.update(existing.rows)
            elif existing.name.casefold() == group.name.casefold():
                raise ConfigurationError(f"Le nom {group.name!r} est déjà utilisé.")
            else:
                groups.append(existing)
        target = group.model_copy(update={"rows": sorted(assigned)})
        updated = [
            existing.model_copy(
                update={"rows": [row for row in existing.rows if row not in assigned]}
            )
            for existing in groups
        ]
        index = next(
            (i for i, existing in enumerate(self.groups) if existing.name == group.name),
            len(updated),
        )
        updated.insert(index, target)
        return ObservationGroups(groups=updated, steps=self.steps, notes=self.notes)
