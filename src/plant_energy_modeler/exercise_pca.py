"""Standardized PCA with a reusable training reference and observation diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import Field, model_validator
from sklearn.decomposition import PCA

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ConfigurationError

# Masking a variable requires sufficient information from the remaining loadings.
MIN_IDENTIFIABLE_FRACTION = 1e-10


def _complete(frame: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    missing = set(variables).difference(frame.columns)
    if missing:
        raise ConfigurationError(
            "Le fichier ne contient pas les variables " + ", ".join(sorted(missing))
        )
    if len(variables) < 2 or len(set(variables)) != len(variables):
        raise ConfigurationError("Choisissez au moins deux variables distinctes.")
    data = frame[variables].apply(pd.to_numeric, errors="coerce").astype(float)
    return data.loc[np.isfinite(data.to_numpy()).all(axis=1)]


def reconstruction_residuals(
    standardized: np.ndarray,
    scores: np.ndarray,
    basis: np.ndarray,
    variable: int | None = None,
) -> np.ndarray:
    """Return signed residuals resolved above projection roundoff, per variable or full row.

    The two dot products have inner dimensions p and k. An orthonormal square basis
    represents the whole space. Otherwise use a backward-error scale proportional to
    the magnitude of each observation, including when all its values are small.
    """
    observed = standardized if variable is None else standardized[:, variable]
    variables, components = basis.shape
    if variables == components:
        return np.zeros_like(observed)
    weights = basis.T if variable is None else basis[variable]
    residuals = observed - scores @ weights
    tolerance = (
        np.finfo(float).eps * (variables + components) * np.linalg.norm(standardized, axis=1)
    )
    if variable is None:
        tolerance = tolerance[:, None]
    return np.where(np.abs(residuals) <= tolerance, 0.0, residuals)


@dataclass(frozen=True)
class DiagnosticProjection:
    standardized: pd.DataFrame
    scores: pd.DataFrame
    indicators: pd.DataFrame
    signed_t2: pd.DataFrame
    t2_contributions: pd.DataFrame
    spe_contributions: pd.DataFrame
    standardized_residuals: pd.DataFrame


class ExploratoryPCA(StrictModel):
    """Serialisable projection parameters. Loadings are stored by variable, then component."""

    schema_version: Literal["1.0"] = "1.0"
    variables: list[str] = Field(min_length=2)
    center: list[float]
    scale: list[float]
    loadings: list[list[float]]
    eigenvalues: list[float]
    training_rows: int = Field(ge=3)

    @model_validator(mode="after")
    def validate_basis(self) -> ExploratoryPCA:
        p = len(self.variables)
        basis = np.asarray(self.loadings, dtype=float)
        spectrum = np.asarray(self.eigenvalues)
        if (
            len(set(self.variables)) != p
            or len(self.center) != p
            or len(self.scale) != p
            or basis.ndim != 2
            or basis.shape[0] != p
            or not 1 <= basis.shape[1] <= min(len(spectrum), self.training_rows - 1, p)
            or len(spectrum) > p
            or not np.isfinite(self.center + self.scale).all()
            or not np.isfinite(basis).all()
            or not np.isfinite(spectrum).all()
            or np.any(np.asarray(self.scale) <= 0)
            or (spectrum < 0).any()
            or (spectrum[: basis.shape[1]] <= 0).any()
            or (np.diff(spectrum) > 0).any()
            or not np.allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-7)
        ):
            raise ValueError("Les paramètres de la base ACP sont incohérents.")
        return self

    def project(self, frame: pd.DataFrame) -> DiagnosticProjection:
        """Project finite complete rows in the original training coordinates."""

        data = _complete(frame, self.variables)
        standardized = (data - self.center) / self.scale
        basis = np.asarray(self.loadings)
        k = basis.shape[1]
        scores = standardized.to_numpy() @ basis
        residuals = reconstruction_residuals(standardized.to_numpy(), scores, basis)
        # Orthonormality makes the sum of squared, signed contributions equal to T².
        signed = (scores / np.sqrt(self.eigenvalues[:k])) @ basis.T
        signed_t2 = pd.DataFrame(signed, index=data.index, columns=self.variables)
        t2 = signed_t2.pow(2)
        spe = pd.DataFrame(residuals**2, index=data.index, columns=self.variables)
        return DiagnosticProjection(
            standardized=standardized,
            scores=pd.DataFrame(scores, index=data.index, columns=[f"CP{i + 1}" for i in range(k)]),
            indicators=pd.DataFrame({"T²": t2.sum(axis=1), "SPE": spe.sum(axis=1)}),
            signed_t2=signed_t2,
            t2_contributions=t2,
            spe_contributions=spe,
            standardized_residuals=pd.DataFrame(
                residuals, index=data.index, columns=self.variables
            ),
        )


def fit_exercise_pca(
    frame: pd.DataFrame, variables: list[str], components: int, *, cap_to_rank: bool = False
) -> ExploratoryPCA:
    """Fit the requested reference observations, dropping complete-case failures explicitly."""

    data = _complete(frame, variables)
    if len(data) < 3:
        raise ConfigurationError(
            "La référence doit contenir au moins trois observations complètes."
        )
    constants = data.columns[data.nunique().le(1)].tolist()
    if constants:
        raise ConfigurationError("Retirez les variables constantes (" + ", ".join(constants) + ").")
    center = data.mean().to_numpy()
    scale = data.std(ddof=1).to_numpy()
    standardized = (data.to_numpy() - center) / scale
    pca = PCA(svd_solver="full").fit(standardized)
    tolerance = np.finfo(float).eps * max(standardized.shape) * pca.singular_values_[0]
    rank = int((pca.singular_values_ > tolerance).sum())
    if cap_to_rank:
        components = min(components, rank)
    if not 1 <= components <= rank:
        raise ConfigurationError(f"La référence permet de retenir de 1 à {rank} composantes.")
    return ExploratoryPCA(
        variables=list(variables),
        center=(center + scale * pca.mean_).tolist(),
        scale=scale.tolist(),
        loadings=pca.components_[:components].T.tolist(),
        eigenvalues=pca.explained_variance_.tolist(),
        training_rows=len(data),
    )


def component_validation(
    frame: pd.DataFrame,
    model: ExploratoryPCA,
    *,
    blocks: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> pd.DataFrame:
    """Cumulative R² and cross-validated Q² with held-out rows and masked cells.

    Contiguous folds follow the supplied reference order. For each validation row each
    variable is predicted using only the others and the fold's training basis. The
    leave-one-variable-out residual equals the full projection residual divided by
    one minus that variable's leverage. An unidentifiable fold yields an undefined Q².
    """

    data = _complete(frame, model.variables).to_numpy()
    k = len(model.loadings[0])
    spectrum = np.asarray(model.eigenvalues)
    r2 = np.cumsum(spectrum)[:k] / spectrum.sum()
    return component_curve(data, r2, blocks=blocks)


def component_curve(
    data: np.ndarray, r2: np.ndarray, *, blocks: list[tuple[np.ndarray, np.ndarray]] | None = None
) -> pd.DataFrame:
    """Pair cumulative explained variance with masked-variable cross-validation by rank."""
    n, p = data.shape
    k = len(r2)
    press = np.zeros(k)
    baseline = 0.0
    row_numbers = np.arange(n)
    if blocks is None:
        blocks = [
            (row_numbers[~np.isin(row_numbers, test)], test)
            for test in np.array_split(row_numbers, min(5, n))
        ]
    for training, validation in blocks:
        if np.intersect1d(training, validation).size:
            raise ConfigurationError("Les plis d'apprentissage et de validation se chevauchent.")
        train = data[training]
        if len(train) < 2 or np.any(np.ptp(train, axis=0) == 0):
            press[:] = np.nan
            break
        center = train.mean(axis=0)
        scale = train.std(axis=0, ddof=1)
        normalized_train = (train - center) / scale
        fold = PCA(svd_solver="full").fit(normalized_train)
        test = (data[validation] - center) / scale - fold.mean_
        baseline += float(np.square(test).sum())
        residual = test.copy()
        leverage = np.zeros(p)
        threshold = np.finfo(float).eps * max(train.shape) * fold.singular_values_[0]
        for j in range(k):
            if j >= len(fold.singular_values_) or fold.singular_values_[j] <= threshold:
                press[j:] = np.nan
                break
            loading = fold.components_[j]
            residual -= np.outer(test @ loading, loading)
            leverage += loading**2
            if np.any(1 - leverage <= MIN_IDENTIFIABLE_FRACTION):
                press[j:] = np.nan
                break
            press[j] += np.square(residual / (1 - leverage)).sum()
    q2 = 1 - press / baseline if baseline > 0 else np.full(k, np.nan)
    return pd.DataFrame({"Composantes": np.arange(1, k + 1), "R²": r2, "Q²": q2})
