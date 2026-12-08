"""Geometry and validation of a fitted, sample-standardized PCA reference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.exercise_pca import DiagnosticProjection, ExploratoryPCA


@dataclass(frozen=True)
class ProjectionPlane:
    correlations: pd.DataFrame
    variable_quality: pd.Series
    observation_quality: pd.Series
    variable_contributions: pd.DataFrame
    reference_contributions: pd.DataFrame


def projection_plane(
    model: ExploratoryPCA,
    projection: DiagnosticProjection,
    reference: pd.Index,
    components: tuple[str, str],
) -> ProjectionPlane:
    """The cos² denominator uses the complete standardized observation, including residuals."""
    if components[0] == components[1]:
        raise ConfigurationError("Choisissez deux composantes distinctes.")
    axes = list(components)
    indices = [projection.scores.columns.get_loc(axis) for axis in axes]
    spectrum = np.asarray(model.eigenvalues)[indices]
    basis = pd.DataFrame(
        np.asarray(model.loadings)[:, indices], index=model.variables, columns=axes
    )
    correlations = basis * np.sqrt(spectrum)
    energy = projection.standardized.pow(2).sum(axis=1)
    scores = projection.scores[axes]
    quality = scores.pow(2).sum(axis=1).div(energy.where(energy.gt(0)))
    ref = scores.loc[reference]
    return ProjectionPlane(
        correlations,
        correlations.pow(2).sum(axis=1).clip(0, 1),
        quality.clip(0, 1),
        100 * basis.pow(2),
        100 * ref.pow(2) / ((model.training_rows - 1) * spectrum),
    )


def biplot_coordinates(
    model: ExploratoryPCA, scores: pd.DataFrame, components: tuple[str, str], alpha: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gabriel coordinates G = U D^alpha, H = V D^(1-alpha), also for supplementary rows."""
    if not 0 <= alpha <= 1 or components[0] == components[1]:
        raise ConfigurationError("Le biplot exige deux axes distincts et 0 ≤ alpha ≤ 1.")
    axes = list(components)
    indices = [scores.columns.get_loc(axis) for axis in axes]
    singular = np.sqrt((model.training_rows - 1) * np.asarray(model.eigenvalues)[indices])
    multiplier = singular ** (1 - alpha)
    vectors = pd.DataFrame(
        np.asarray(model.loadings)[:, indices] * multiplier, index=model.variables, columns=axes
    )
    return scores[axes] / multiplier, vectors


def spectrum_diagnostics(model: ExploratoryPCA) -> tuple[pd.DataFrame, int, float]:
    """Condition number of the standardized design in the full variable space."""
    values = np.asarray(model.eigenvalues)
    singular = np.sqrt((model.training_rows - 1) * values)
    tolerance = np.finfo(float).eps * max(model.training_rows, len(model.variables)) * singular[0]
    rank = int(np.count_nonzero(singular > tolerance))
    condition = float(singular[0] / singular[-1]) if rank == len(model.variables) else np.inf
    explained = 100 * values / values.sum()
    return (
        pd.DataFrame(
            {
                "Composante": [f"CP{i + 1}" for i in range(len(values))],
                "Valeur propre": values,
                "Variance (%)": explained,
                "Variance cumulative (%)": np.cumsum(explained),
            }
        ),
        rank,
        condition,
    )


def component_sensitivity(
    model: ExploratoryPCA, projection: DiagnosticProjection, reference: pd.Index, holdout: pd.Index
) -> pd.DataFrame:
    """Evaluate all nested truncations on the same observations without fitting again."""
    if not holdout.is_unique or not reference.intersection(holdout).empty:
        raise ConfigurationError("La validation doit être distincte de l'apprentissage.")
    rows = holdout.intersection(projection.scores.index, sort=False)
    if rows.empty:
        raise ConfigurationError("La validation ne contient aucune observation complète.")
    scores = projection.scores.loc[rows].to_numpy()
    z = projection.standardized.loc[rows].to_numpy()
    total = float(np.square(z).sum())
    residual = z.copy()
    t2 = np.zeros(len(rows))
    records = []
    for j, loading in enumerate(np.asarray(model.loadings).T):
        residual -= np.outer(scores[:, j], loading)
        t2 += scores[:, j] ** 2 / model.eigenvalues[j]
        if j + 1 == scores.shape[1]:
            spe = projection.indicators.loc[rows, "SPE"].to_numpy()
        else:
            spe = np.square(residual).sum(axis=1)
        records.append(
            {
                "Composantes": j + 1,
                "Observations": len(rows),
                "R² de reconstruction": 1 - spe.sum() / total if total > 0 else np.nan,
                "T² moyen": t2.mean(),
                "SPE moyen": spe.mean(),
                "SPE au 95e percentile": np.quantile(spe, 0.95),
            }
        )
    return pd.DataFrame(records)


def validation_blocks(
    design: pd.Series, *, chronological: bool, retained: int = 1
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return train/test positions, keeping equal times or complete batches together."""
    if design.isna().any():
        raise ConfigurationError("Écartez explicitement les repères manquants pour la validation.")
    levels, ordered = pd.factorize(design, sort=chronological)
    if len(ordered) < 2:
        raise ConfigurationError("Cette validation demande au moins deux repères distincts.")
    if chronological:
        # Reserve an initial block that can fit the requested rank where possible.
        # Do not split replicates at the same instant or use future values for this choice.
        cumulative = np.bincount(levels).cumsum()
        if cumulative[-2] < 3:
            raise ConfigurationError(
                "La validation chronologique exige trois observations antérieures "
                "à au moins un instant réservé."
            )
        first_count = min(max(3, retained + 1), cumulative[-2])
        initial = max(
            int(np.ceil(len(ordered) / 6)), int(np.searchsorted(cumulative, first_count)) + 1
        )
        tested = np.arange(initial, len(ordered))
        parts = np.array_split(tested, min(len(tested), 5))
    else:
        parts = np.array_split(np.arange(len(ordered)), min(len(ordered), 5))
    blocks = []
    for part in parts:
        test = np.isin(levels, part)
        train = levels < part[0] if chronological else ~test
        blocks.append((np.flatnonzero(train), np.flatnonzero(test)))
    return blocks
