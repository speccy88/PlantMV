# ruff: noqa: RUF001
"""Classic and masked reconstruction in original units, including held-out validation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from plant_energy_modeler.exercise_pca import (
    MIN_IDENTIFIABLE_FRACTION,
    ExploratoryPCA,
    reconstruction_residuals,
)


def _masked_predictions(
    model: ExploratoryPCA, standardized: np.ndarray, variable_index: int
) -> np.ndarray:
    """Predict the target from finite predictors without looking at its measured value.

    For complete predictors use the leave-one-variable-out solution. With missing
    predictors solve the observed loading system only when the requested loading lies
    in its numerically identifiable row space.
    """
    basis = np.asarray(model.loadings)
    target = basis[variable_index]
    predictors = np.arange(basis.shape[0]) != variable_index
    observed = standardized[:, predictors]
    loadings = basis[predictors]
    estimates = np.full(len(observed), np.nan)
    finite = np.isfinite(observed)
    complete = finite.all(axis=1)
    identified = 1 - target @ target
    if identified > MIN_IDENTIFIABLE_FRACTION:
        estimates[complete] = observed[complete] @ (loadings @ target / identified)
    partial = np.flatnonzero(~complete & finite.any(axis=1))
    masks, codes = np.unique(finite[partial], axis=0, return_inverse=True)
    for code, mask in enumerate(masks):
        rows = partial[codes == code]
        left, singular, right = np.linalg.svd(loadings[mask], full_matrices=False)
        usable = singular > np.sqrt(MIN_IDENTIFIABLE_FRACTION)
        space = right[usable]
        target_in_space = space @ target
        if np.linalg.norm(target - target_in_space @ space) > 1e-10:
            continue
        weights = (left[:, usable] / singular[usable]) @ target_in_space
        estimates[rows] = observed[np.ix_(rows, mask)] @ weights
    return estimates


def reconstruct_variable(
    model: ExploratoryPCA, frame: pd.DataFrame, variable: str, *, masked: bool
) -> pd.DataFrame:
    """Return measured/classic SPE and the chosen reconstruction; preserve all source rows."""
    numeric = frame[model.variables].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    z = (numeric - model.center) / model.scale
    pos = model.variables.index(variable)
    valid = np.isfinite(z).all(axis=1)
    basis = np.asarray(model.loadings)
    classic_residual = np.full(len(z), np.nan)
    classic_residual[valid] = reconstruction_residuals(z[valid], z[valid] @ basis, basis, pos)
    measured = np.where(np.isfinite(numeric[:, pos]), numeric[:, pos], np.nan)
    if masked:
        estimate = _masked_predictions(model, z, pos)
        predicted = estimate * model.scale[pos] + model.center[pos]
        residual = measured - predicted
    else:
        residual = classic_residual * model.scale[pos]
        predicted = measured - residual
    return pd.DataFrame(
        {
            "Valeur mesurée": measured,
            "Valeur reconstruite": predicted,
            "Résidu signé": residual,
            "Contribution SPE classique": np.square(classic_residual),
        },
        index=frame.index,
    )


def validation_errors(values: pd.DataFrame) -> dict[str, float | int]:
    residual = values["Résidu signé"].dropna()
    measured = values.loc[residual.index, "Valeur mesurée"]
    centered_ss = (measured - measured.mean()).pow(2).sum()
    return {
        "Paires évaluées": len(residual),
        "Indéterminées": len(values) - len(residual),
        "MAE": residual.abs().mean(),
        "RMSE": float(np.sqrt(residual.pow(2).mean())),
        "Biais (mesuré − reconstruit)": residual.mean(),
        "R²": 1 - residual.pow(2).sum() / centered_ss if centered_ss > 0 else np.nan,
        "P50 |erreur|": residual.abs().quantile(0.5),
        "P95 |erreur|": residual.abs().quantile(0.95),
        "P99 |erreur|": residual.abs().quantile(0.99),
    }
