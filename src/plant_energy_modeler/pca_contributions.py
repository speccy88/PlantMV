"""Variable contribution profiles for a frozen, standardized PCA model."""

from __future__ import annotations

import numpy as np
import pandas as pd

from plant_energy_modeler.exercise_pca import DiagnosticProjection, ExploratoryPCA

ASCENDING = "Valeur ascendante"
DESCENDING = "Valeur descendante"
SOURCE_ORDER = "Ordre des variables dans la source"

RANKINGS = (
    "Plus grandes contributions absolues",
    ASCENDING,
    DESCENDING,
    "Plus grandes augmentations",
    "Plus grandes diminutions",
    "Plus grandes différences absolues",
    SOURCE_ORDER,
)


def contribution_values(
    model: ExploratoryPCA, projection: DiagnosticProjection, metric: str
) -> pd.DataFrame:
    if metric == "SPE":
        return projection.spe_contributions
    if metric == "T² quadratique":
        return projection.t2_contributions
    if metric == "T² signé":
        return projection.signed_t2
    if metric == "T² par composante":
        return projection.scores.pow(2).div(model.eigenvalues[: projection.scores.shape[1]])
    if metric == "Résidu standardisé signé":
        return projection.standardized_residuals
    if metric == "Écart centré-réduit":
        return projection.standardized
    if metric not in projection.scores:
        raise ValueError("Composante ou méthode de contribution inconnue.")
    idx = projection.scores.columns.get_loc(metric)
    return projection.standardized.mul(np.asarray(model.loadings)[:, idx])


def compare_contributions(
    values: pd.DataFrame, focus: pd.Index, other: pd.Index, order: str
) -> pd.DataFrame:
    if focus.empty or other.empty:
        raise ValueError("Chaque profil doit contenir au moins une observation projetée.")
    table = pd.DataFrame(
        {"Profil examiné": values.loc[focus].mean(), "Comparaison": values.loc[other].mean()}
    )
    diff = table["Profil examiné"] - table["Comparaison"]
    table["Différence"] = diff
    focus_mean = table["Profil examiné"]
    if order == SOURCE_ORDER:
        return table
    sort = {
        ASCENDING: focus_mean,
        DESCENDING: focus_mean,
        "Plus grandes contributions absolues": focus_mean.abs(),
        "Plus grandes augmentations": diff,
        "Plus grandes diminutions": -diff,
        "Plus grandes différences absolues": diff.abs(),
    }
    ordered = sort[order].sort_values(ascending=order == ASCENDING, kind="stable")
    return table.loc[ordered.index]


def measurement_profile(
    model: ExploratoryPCA, projection: DiagnosticProjection, rows: pd.Index
) -> pd.DataFrame:
    """Original units for measurements/residuals, squared standardized units for SPE."""

    if rows.empty:
        raise ValueError("Le profil doit contenir au moins une observation projetée.")
    z = projection.standardized.loc[rows].mean()
    residual = projection.standardized_residuals.loc[rows].mean()
    predicted = z - residual
    spe = projection.spe_contributions.loc[rows].mean()
    return pd.DataFrame(
        {
            "Valeur mesurée": z * model.scale + model.center,
            "Moyenne de référence": model.center,
            "Écart-type de référence": model.scale,
            "Valeur reconstruite": predicted * model.scale + model.center,
            "Résidu signé": residual * model.scale,
            "Résidu standardisé": residual,
            "Écart centré-réduit": z,
            "Contribution SPE": spe,
            "Part du SPE (%)": spe * 100 / spe.sum() if spe.sum() > 0 else np.nan,
            "Contribution T²": projection.t2_contributions.loc[rows].mean(),
        }
    ).rename_axis("Variable")
