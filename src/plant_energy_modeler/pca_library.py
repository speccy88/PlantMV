"""Named snapshots of an exploratory PCA on a particular source and preparation stage."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

import pandas as pd
from pydantic import AwareDatetime, Field, FiniteFloat, model_validator

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.exercise_pca import DiagnosticProjection, ExploratoryPCA
from plant_energy_modeler.workbench import _atomic_write

type PcaDataKey = tuple[str, tuple[str, ...]]


class PcaDisplay(StrictModel):
    tab: Literal[
        "Projections et validation", "Indicateurs T² et SPE", "Contributions et mesures"
    ] = "Projections et validation"
    time_column: str | None = None
    x_component: str = "CP1"
    y_component: str = "CP2"
    percentile: Literal[95, 99] = 95
    show_tables: bool = False


class SavedPCA(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    name: str = Field(min_length=1, max_length=150)
    saved_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    source_key: str = Field(pattern=r"^[a-f0-9]{64}$")
    preparation_steps: tuple[str, ...]
    model: ExploratoryPCA
    training_scope: str
    reference_rows: list[int]
    validation_r2: list[FiniteFloat]
    validation_q2: list[FiniteFloat | None]
    display: PcaDisplay

    @model_validator(mode="after")
    def validate_training_record(self) -> SavedPCA:
        k = len(self.model.loadings[0])
        if (
            len(self.reference_rows) != self.model.training_rows
            or len(set(self.reference_rows)) != len(self.reference_rows)
            or min(self.reference_rows) < 0
            or len(self.validation_r2) != k
            or len(self.validation_q2) != k
        ):
            raise ValueError("Les observations de référence ou les coefficients sont incohérents.")
        return self

    def restore(
        self, data_key: PcaDataKey, frame: pd.DataFrame
    ) -> tuple[DiagnosticProjection, pd.DataFrame, pd.Index]:
        if data_key[0] != self.source_key:
            raise ConfigurationError(
                "Ouvrez la source et la feuille utilisées lors de la sauvegarde."
            )
        if data_key[1] != self.preparation_steps:
            raise ConfigurationError(
                "Choisissez l'étape de préparation utilisée lors de la sauvegarde."
            )
        projected = self.model.project(frame)
        reference = pd.Index(self.reference_rows)
        if not reference.isin(projected.scores.index).all():
            raise ConfigurationError("Des observations de référence manquent dans cette étape.")
        validation = pd.DataFrame(
            {
                "Composantes": range(1, len(self.validation_r2) + 1),
                "R²": self.validation_r2,
                "Q²": pd.Series(self.validation_q2, dtype=float),
            }
        )
        return projected, validation, reference

    def save(self, root: Path) -> None:
        _atomic_write(
            root / "exploration" / "acp" / f"{uuid4().hex}.json",
            self.model_dump_json(indent=2).encode(),
        )
