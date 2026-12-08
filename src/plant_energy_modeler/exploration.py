"""Shared observation groups for exploratory views."""

from __future__ import annotations

import json
from collections.abc import Collection
from typing import Literal
from uuid import NAMESPACE_URL, uuid5

from pydantic import Field, model_validator

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.preprocessing import PreprocessingStep, TrimRule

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

    @model_validator(mode="before")
    @classmethod
    def identify_legacy_trims(cls, value: object) -> object:
        """Give persisted rules from older projects repeatable IDs, including duplicate rules."""

        if not isinstance(value, dict) or not isinstance(value.get("steps"), list):
            return value
        steps = []
        occurrences: dict[str, int] = {}
        for step in value["steps"]:
            if (
                isinstance(step, dict)
                and step.get("kind") in ("selection", "limits")
                and "trim_id" not in step
            ):
                content = json.dumps(
                    step, sort_keys=True, ensure_ascii=False, separators=(",", ":")
                )
                occurrence = occurrences.get(content, 0)
                occurrences[content] = occurrence + 1
                identity = uuid5(NAMESPACE_URL, f"PlantMV/trim/{occurrence}/{content}").hex
                step = {**step, "trim_id": identity}
            steps.append(step)
        return {**value, "steps": steps}

    @model_validator(mode="after")
    def unique_assignments(self) -> ObservationGroups:
        ids = [step.trim_id for step in self.steps if isinstance(step, TrimRule)]
        if len(set(ids)) != len(ids):
            raise ValueError("Chaque rognage doit avoir un identifiant unique.")
        names = [group.name.casefold() for group in self.groups]
        if len(set(names)) != len(names):
            raise ValueError("Les noms de groupe doivent être uniques.")
        for group in self.groups:
            if len(set(group.rows)) != len(group.rows) or any(row < 0 for row in group.rows):
                raise ValueError(
                    "Les identifiants de ligne doivent être positifs ou nuls et "
                    "uniques dans un même groupe."
                )
        return self

    def _trim_position(self, trim_id: str) -> int:
        for i, step in enumerate(self.steps):
            if isinstance(step, TrimRule) and step.trim_id == trim_id:
                return i
        raise ConfigurationError("Ce rognage est introuvable dans cette analyse.")

    def set_trim_active(self, trim_id: str, active: bool) -> ObservationGroups:
        steps = list(self.steps)
        index = self._trim_position(trim_id)
        steps[index] = steps[index].model_copy(update={"active": active})
        return self.model_copy(update={"steps": steps})

    def remove_trim(self, trim_id: str) -> ObservationGroups:
        steps = list(self.steps)
        del steps[self._trim_position(trim_id)]
        return self.model_copy(update={"steps": steps})

    def remove_group(self, name: str) -> ObservationGroups:
        """Remove the assignment while preserving the preparation and notes."""
        return self.model_copy(
            update={"groups": [group for group in self.groups if group.name != name]}
        )

    def rows_in_other_groups(self, selection: Collection[int], target: str | None) -> set[int]:
        selected = set(selection)
        return {
            row
            for group in self.groups
            if group.name != target
            for row in selected.intersection(group.rows)
        }

    def assign(
        self,
        group: ObservationGroup,
        selection: Collection[int],
        *,
        keep_memberships: bool = False,
    ) -> ObservationGroups:
        selected = set(selection)
        assigned = selected.copy()
        groups = []
        for existing in self.groups:
            if existing.name == group.name:
                assigned.update(existing.rows)
            elif existing.name.casefold() == group.name.casefold():
                raise ConfigurationError(f"Le nom {group.name!r} est déjà utilisé.")
            else:
                if selected and not keep_memberships:
                    rows = [row for row in existing.rows if row not in selected]
                    existing = existing.model_copy(update={"rows": rows})
                groups.append(existing)
        target = group.model_copy(update={"rows": sorted(assigned)})
        index = next(
            (i for i, existing in enumerate(self.groups) if existing.name == group.name),
            len(groups),
        )
        groups.insert(index, target)
        return ObservationGroups(groups=groups, steps=self.steps, notes=self.notes)
