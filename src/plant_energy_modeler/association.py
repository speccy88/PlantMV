# ruff: noqa: RUF001
"""Descriptive statistics on a common cohort and coverage of a fixed PCA basis."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import rankdata  # type: ignore[import-untyped]

from plant_energy_modeler.exercise_pca import ExploratoryPCA
from plant_energy_modeler.pca_reconstruction import reconstruct_variable, validation_errors


@dataclass(frozen=True)
class PairReview:
    available_pairs: int
    common_rows: int
    controls: tuple[str, ...]
    raw_pearson: float
    raw_spearman: float
    partial_pearson: float
    points: pd.DataFrame


def _numeric(frame: pd.DataFrame, columns: list[str]) -> NDArray[np.float64]:
    if not frame.columns.is_unique or not frame.index.is_unique:
        raise ValueError("Utilisez des identifiants et des colonnes uniques.")
    if len(set(columns)) != len(columns):
        raise ValueError("Choisissez des variables distinctes.")
    for col in columns:
        if col not in frame:
            raise ValueError(f"Mesure absente : {col}")
        s = frame[col]
        if not pd.api.types.is_numeric_dtype(s) or s.dtype.kind in "bc":
            raise ValueError(f"Mesure numérique requise pour {col}")
    return np.asarray(frame.loc[:, list(columns)].to_numpy(dtype=float, na_value=np.nan))


def _scaled(a: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    z = a - a.mean(axis=0)
    scale = np.max(abs(z), axis=0)
    if np.any(scale == 0) or not np.isfinite(scale).all():
        raise ValueError("Variable constante ou hors plage.")
    return z / scale, scale


def review_pair(frame: pd.DataFrame, x: str, y: str, controls: Sequence[str]) -> PairReview:
    """Use one finite mask; callers select the allowed rows first. No IID p-values."""
    if isinstance(controls, str):
        raise ValueError("Fournissez une liste de contrôles.")
    data = _numeric(frame, [x, y, *controls])
    valid = np.isfinite(data)
    common = valid.all(axis=1)
    n = int(common.sum())
    if n <= len(controls) + 2:
        raise ValueError("Trop peu de lignes complètes pour ces contrôles.")
    a = data[common]
    z, scale = _scaled(a)
    design = np.column_stack((np.ones(n), z[:, 2:]))
    if np.linalg.cond(design) > 1e10:
        raise ValueError("Contrôles redondants ou quasi colinéaires.")
    q, _ = np.linalg.qr(design, mode="reduced")
    residuals = z[:, :2] - q @ (q.T @ z[:, :2])
    if np.any(np.linalg.norm(residuals, axis=0) <= 1e-10 * np.linalg.norm(z[:, :2], axis=0)):
        raise ValueError("Aucune variation exploitable après ajustement.")
    points = pd.DataFrame(
        np.column_stack([a[:, :2], residuals * scale[:2]]),
        columns=["x", "y", "x_residual", "y_residual"],
        index=frame.index[common],
    )
    return PairReview(
        int(valid[:, :2].all(axis=1).sum()),
        n,
        tuple(controls),
        float(np.asarray(np.corrcoef(z[:, :2].T))[0, 1]),
        float(np.asarray(np.corrcoef(rankdata(a[:, :2], axis=0, method="average").T))[0, 1]),
        float(np.asarray(np.corrcoef(residuals.T))[0, 1]),
        points,
    )


def sensor_coverage(
    model: ExploratoryPCA, rank: int, held_out: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Compute per-tag communalities without refitting or changing alarm thresholds."""
    basis = np.asarray(model.loadings)
    if not 1 <= rank <= basis.shape[1]:
        raise ValueError("Rang absent du modèle entraîné.")
    basis = basis[:, :rank]
    fraction = (basis**2) @ np.asarray(model.eigenvalues[:rank])
    if np.any(fraction > 1 + 1e-7):
        raise ValueError("La base ne correspond pas à des variables centrées et réduites.")
    table = pd.DataFrame(
        {"Variable": model.variables, "Variance représentée (%)": 100 * fraction.clip(0, 1)}
    )
    if held_out is not None and len(held_out):
        reduced = model.model_copy(update={"loadings": basis.tolist()})
        errors = pd.DataFrame(
            [
                validation_errors(reconstruct_variable(reduced, held_out, c, masked=True))
                for c in model.variables
            ]
        )
        table["Unité"] = [
            held_out.attrs.get("plantmv_units", {}).get(c, "") for c in model.variables
        ]
        table["RMSE masquée"] = errors["RMSE"]
        table["Biais mesuré − estimé"] = errors["Biais (mesuré − reconstruit)"]
        table["Paires"] = errors["Paires évaluées"]
        table["Indéterminées"] = errors["Indéterminées"]
    return table
