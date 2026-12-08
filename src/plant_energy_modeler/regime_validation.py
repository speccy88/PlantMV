# ruff: noqa: RUF001
"""Held-out comparisons for bounded-reference PCA, lagged PCA and supervised models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.exercise_pca import fit_exercise_pca
from plant_energy_modeler.pca_reconstruction import reconstruct_variable
from plant_energy_modeler.pls import calculate_vip


def lagged_observations(
    data: pd.DataFrame,
    time: pd.Series,
    lags: list[int],
    cadence: pd.Timedelta,
    campaign: pd.Series | None = None,
) -> pd.DataFrame:
    """Construct past predictors only within a segment with the exact declared cadence.

    Keep source order and row IDs. Missing timestamps, repeats, gaps, reversals and changes
    of campaign break the segment. Excluded rows are removed before this function is called.
    """
    if not lags or min(lags) < 1 or len(set(lags)) != len(lags) or cadence <= pd.Timedelta(0):
        raise ConfigurationError("Choisissez des retards entiers positifs et une cadence positive.")
    dates = time.reindex(data.index)
    if not pd.api.types.is_datetime64_any_dtype(dates):
        raise ConfigurationError("Les retards temporels exigent un horodatage.")
    start = dates.diff().ne(cadence)
    if campaign is not None:
        lots = campaign.reindex(data.index)
        start |= lots.isna() | lots.ne(lots.shift()).fillna(True)
    segment = start.cumsum()
    values = data.where(dates.notna(), axis=0)
    if campaign is not None:
        values = values.where(lots.notna(), axis=0)
    frames = [values]
    for lag in sorted(lags):
        if lag >= len(data):
            raise ConfigurationError("Un retard dépasse la longueur de la série.")
        frames.append(values.groupby(segment, sort=False).shift(lag).add_suffix(f" [t−{lag}]"))
    result = pd.concat(frames, axis=1)
    if not result.columns.is_unique:
        raise ConfigurationError("Un nom de colonne retardée existe déjà dans la source.")
    return result


def _independent_rows(train: pd.Index, validation: pd.Index) -> None:
    if len(train.intersection(validation)):
        raise ConfigurationError("Les deux ensembles doivent être disjoints.")
    if len(train) < 3 or len(validation) < 2:
        raise ConfigurationError(
            "Il faut trois observations d’apprentissage et deux de validation."
        )


def evaluate_pca_variant(
    frame: pd.DataFrame,
    variables: list[str],
    train: pd.Index,
    validation: pd.Index,
    components: int,
    *,
    bound: float = 3.0,
    time: pd.Series | None = None,
    cadence: pd.Timedelta | None = None,
    lags: list[int] | None = None,
    campaign: pd.Series | None = None,
) -> pd.DataFrame:
    """Compare masked current-variable errors in physical units on identical held-out rows."""
    train, validation = train.unique(), validation.unique()
    _independent_rows(train, validation)
    values = (
        frame[variables].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    )
    if lags:
        if time is None or cadence is None:
            raise ConfigurationError(
                "Choisissez une cadence et un horodatage pour l’ACP dynamique."
            )
        if time.loc[train].max() >= time.loc[validation].min():
            raise ConfigurationError("La validation dynamique doit suivre l’apprentissage.")
        xfit = lagged_observations(values.loc[train], time, lags, cadence, campaign).dropna()
        xval = lagged_observations(values.loc[validation], time, lags, cadence, campaign).dropna()
        name = "ACP dynamique"
    else:
        train_values = values.loc[train].dropna()
        if not np.isfinite(bound) or bound <= 0:
            raise ConfigurationError("La borne de la référence doit être positive.")
        center = train_values.median()
        scale = (train_values - center).abs().median() * 1.4826
        if (scale.le(0) | scale.isna()).any():
            raise ConfigurationError(
                "L’écart absolu médian de la référence est nul ou indéterminé."
            )
        xfit = train_values.clip(center - bound * scale, center + bound * scale, axis=1)
        xval = values.loc[validation].dropna()
        name = "ACP à référence bornée"
    _independent_rows(xfit.index, xval.index)
    common_train = values.loc[xfit.index]
    models = [
        ("ACP classique", fit_exercise_pca(common_train, variables, components), xval[variables]),
        (name, fit_exercise_pca(xfit, xfit.columns.tolist(), components), xval),
    ]
    rows = []
    for label, model, test in models:
        for var in variables:
            reconstructed = reconstruct_variable(model, test, var, masked=True)
            e = reconstructed["Résidu signé"].dropna()
            rows.append(
                {
                    "Modèle": label,
                    "Variable masquée": var,
                    "n apprentissage": len(xfit),
                    "n validation commune": len(xval),
                    "n estimable": len(e),
                    "MAE": e.abs().mean(),
                    "RMSE": np.sqrt(e.pow(2).mean()),
                    "Biais (mesure − estimation)": e.mean(),
                }
            )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class SupervisedComparison:
    metrics: pd.DataFrame
    coefficients: pd.DataFrame
    scores: pd.DataFrame
    loadings: pd.DataFrame


def compare_supervised(
    frame: pd.DataFrame,
    predictors: list[str],
    target: str,
    train: pd.Index,
    validation: pd.Index,
    components: int,
    ridge_alpha: float,
) -> SupervisedComparison:
    """Compare OLS/PLS/PCR/Ridge on identical, independently specified validation rows."""
    if not predictors or target in predictors or len(set(predictors)) != len(predictors):
        raise ConfigurationError("Choisissez des entrées distinctes de la cible.")
    if not np.isfinite(ridge_alpha) or ridge_alpha <= 0:
        raise ConfigurationError("La pénalité Ridge doit être positive.")
    _independent_rows(train, validation)
    values = (
        frame[[*predictors, target]]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )
    a, b = values.loc[train.unique()].dropna(), values.loc[validation.unique()].dropna()
    _independent_rows(a.index, b.index)
    scale, center = a.std(), a.mean()
    if not np.isfinite(scale).all() or scale.le(0).any():
        raise ConfigurationError("Une entrée ou la cible est constante dans l’apprentissage.")
    x = ((a[predictors] - center[predictors]) / scale[predictors]).to_numpy()
    test = ((b[predictors] - center[predictors]) / scale[predictors]).to_numpy()
    y = ((a[target] - center[target]) / scale[target]).to_numpy()
    if not 1 <= components <= np.linalg.matrix_rank(x):
        raise ConfigurationError("Le nombre de composantes dépasse le rang d’apprentissage.")
    pls = PLSRegression(n_components=components, scale=False).fit(x, y)
    pca = PCA(n_components=components, svd_solver="full").fit(x)
    pcr = LinearRegression().fit(pca.transform(x), y)
    models = {
        "PLS": (pls, test),
        "OLS": (LinearRegression().fit(x, y), test),
        "PCR": (pcr, pca.transform(test)),
        "Ridge": (Ridge(ridge_alpha).fit(x, y), test),
    }
    coef = pd.DataFrame(index=predictors)
    metrics = []
    for name, (model, tx) in models.items():
        estimates = model.predict(tx).reshape(-1) * scale[target] + center[target]
        error = b[target] - estimates
        baseline = ((b[target] - b[target].mean()) ** 2).sum()
        metrics.append(
            {
                "Modèle": name,
                "n apprentissage": len(a),
                "n validation": len(b),
                "MAE": error.abs().mean(),
                "RMSE": np.sqrt(error.pow(2).mean()),
                "Biais (mesure − prédiction)": error.mean(),
                "R² validation": 1 - error.pow(2).sum() / baseline if baseline > 0 else np.nan,
            }
        )
        weights = model.coef_.reshape(-1)
        if name == "PCR":
            weights = pca.components_.T @ weights
        coef[f"{name} standardisé"] = weights
        coef[f"{name} physique"] = weights * scale[target] / scale[predictors]
    usable = np.linalg.norm(pls.x_weights_, axis=0) > 0
    if usable.any() and np.any(pls.y_loadings_[:, usable]):
        coef["VIP PLS"] = calculate_vip(
            pls.x_scores_[:, usable], pls.x_weights_[:, usable], pls.y_loadings_[:, usable]
        )
    else:
        coef["VIP PLS"] = np.nan
    axes = [f"PLS{i + 1}" for i in range(components)]
    scores = pd.concat(
        [
            pd.DataFrame(pls.transform(x), index=a.index, columns=axes).assign(
                Ensemble="Apprentissage"
            ),
            pd.DataFrame(pls.transform(test), index=b.index, columns=axes).assign(
                Ensemble="Validation"
            ),
        ]
    )
    loadings = pd.DataFrame(pls.x_loadings_, index=predictors, columns=axes)
    return SupervisedComparison(
        pd.DataFrame(metrics), coef.rename_axis("Variable"), scores, loadings
    )
