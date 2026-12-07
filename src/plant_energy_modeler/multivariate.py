"""Principal component analysis of tabular measurements."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from plant_energy_modeler.errors import ConfigurationError

COMPONENTS = ("CP1", "CP2")


@dataclass(frozen=True)
class PcaProjection:
    scores: pd.DataFrame
    loadings: pd.DataFrame
    standardized: pd.DataFrame
    ellipse: pd.DataFrame
    explained_variance_percent: tuple[float, float]
    source_rows: int

    def mean_score_contributions(self, rows: Collection[int]) -> pd.DataFrame:
        """Return signed per-variable contributions to the selected observations' mean score."""

        selected = self.standardized.loc[self.standardized.index.isin(rows)]
        if selected.empty:
            return self.loadings.iloc[0:0]
        return self.loadings.mul(selected.mean(), axis="index")


def project_pca(
    frame: pd.DataFrame, columns: list[str], *, source_rows: pd.Index | None = None
) -> PcaProjection:
    """Standardize finite complete rows and project them onto two principal components."""

    if len(columns) < 2 or len(set(columns)) != len(columns):
        raise ConfigurationError("Sélectionnez au moins deux variables différentes pour l'ACP.")
    numeric = frame[columns].apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=np.float64, na_value=np.nan)
    complete = np.isfinite(values).all(axis=1)
    observations = values[complete]
    if len(observations) < 2:
        raise ConfigurationError("L'ACP nécessite au moins deux observations complètes.")
    constant = [
        column
        for column, span in zip(columns, np.ptp(observations, axis=0), strict=True)
        if span == 0
    ]
    if constant:
        raise ConfigurationError(
            f"Retirez les variables constantes de l'ACP ({', '.join(constant)})."
        )

    standardized = StandardScaler().fit_transform(observations)
    pca = PCA(n_components=2, svd_solver="full")
    scores = pca.fit_transform(standardized)
    # The ellipse encloses the empirical 95th percentile of standardized score distances.
    # A rank-one projection has no two-dimensional ellipse.
    standard_deviations = scores.std(axis=0, ddof=1)
    ellipse = pd.DataFrame(columns=list(COMPONENTS))
    if standard_deviations[1] > standard_deviations[0] * np.finfo(float).eps:
        squared_distances = ((scores / standard_deviations) ** 2).sum(axis=1)
        radius = np.sqrt(np.quantile(squared_distances, 0.95))
        angle = np.linspace(0, 2 * np.pi, 181)
        ellipse = pd.DataFrame(
            radius * np.column_stack((np.cos(angle), np.sin(angle))) * standard_deviations,
            columns=list(COMPONENTS),
        )

    rows = np.flatnonzero(complete) if source_rows is None else source_rows[complete]
    return PcaProjection(
        scores=pd.DataFrame(scores, index=rows, columns=list(COMPONENTS)),
        loadings=pd.DataFrame(pca.components_.T, index=columns, columns=list(COMPONENTS)),
        standardized=pd.DataFrame(standardized, index=rows, columns=columns),
        ellipse=ellipse,
        explained_variance_percent=(
            float(pca.explained_variance_ratio_[0] * 100),
            float(pca.explained_variance_ratio_[1] * 100),
        ),
        source_rows=len(frame),
    )
