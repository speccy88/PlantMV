# ruff: noqa: RUF001
"""Supervised process models, chronological validation and exportable virtual sensors."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import Field, model_validator
from sklearn.cross_decomposition import PLSRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ModelingError
from plant_energy_modeler.metrics import prediction_metrics
from plant_energy_modeler.pls import calculate_vip
from plant_energy_modeler.predictive_booster import (
    make_booster,
    predict_booster,
    validate_booster_json,
)
from plant_energy_modeler.timebase import display_timestamps
from plant_energy_modeler.workbench import _atomic_write

type Matrix = NDArray[np.float64]
type Method = Literal["pls", "mlp", "ols", "ridge", "xgboost"]
type Estimator = LinearRegression | Ridge | PLSRegression | MLPRegressor | MultiOutputRegressor


class PredictiveSettings(StrictModel):
    predictors: list[str] = Field(min_length=1)
    targets: list[str] = Field(min_length=1)
    time_column: str
    method: Method = "pls"
    components: int = Field(default=2, ge=1)
    hidden_neurons: int = Field(default=8, ge=1, le=256)
    iterations: int = Field(default=150, ge=1, le=5000)
    validation_fraction: float = Field(default=0.20, gt=0, lt=1)
    folds: int = Field(default=3, ge=2, le=8)
    ridge_alpha: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    xgb_estimators: int = Field(default=100, ge=1, le=2000)
    xgb_max_depth: int = Field(default=3, ge=1, le=12)
    xgb_learning_rate: float = Field(default=0.1, gt=0, le=1)

    @model_validator(mode="after")
    def distinct_variables(self) -> PredictiveSettings:
        names = [*self.predictors, *self.targets, self.time_column]
        if len(names) != len(set(names)):
            raise ValueError("Le temps, les sorties et les entrées doivent être distincts.")
        return self


class PredictiveArtifact(StrictModel):
    """One deployable output with its training scales and linear, neural or tree parameters."""

    schema_version: Literal["1.0"] = "1.0"
    kind: Method
    target: str = Field(min_length=1)
    predictors: list[str] = Field(min_length=1)
    x_center: list[float]
    x_scale: list[float]
    y_center: float
    y_scale: float
    coefficients: list[float] = Field(default_factory=list)
    intercept: float = 0.0
    hidden_weights: list[list[float]] = Field(default_factory=list)
    hidden_bias: list[float] = Field(default_factory=list)
    output_weights: list[float] = Field(default_factory=list)
    output_bias: float = 0.0
    booster_json: str | None = None

    @model_validator(mode="after")
    def dimensions(self) -> PredictiveArtifact:
        p = len(self.predictors)
        h = len(self.hidden_bias)
        if self.target in self.predictors or len(set(self.predictors)) != p:
            raise ValueError("Variables répétées dans le modèle.")
        if len(self.x_center) != p or len(self.x_scale) != p:
            raise ValueError("Dimensions de la normalisation incompatibles.")
        if self.y_scale <= 0 or any(item <= 0 for item in self.x_scale):
            raise ValueError("Les échelles doivent être positives.")
        if self.kind in {"pls", "ols", "ridge"} and len(self.coefficients) != p:
            raise ValueError("Nombre de coefficients du modèle linéaire incompatible.")
        if self.kind == "mlp" and (
            not h
            or len(self.output_weights) != h
            or len(self.hidden_weights) != p
            or any(len(row) != h for row in self.hidden_weights)
        ):
            raise ValueError("Dimensions du réseau incompatibles.")
        if self.kind == "xgboost":
            if not self.booster_json:
                raise ValueError("Le modèle XGBoost doit contenir ses arbres au format JSON.")
            validate_booster_json(self.booster_json, p)
        elif self.booster_json is not None:
            raise ValueError("Les arbres XGBoost sont réservés aux modèles XGBoost.")
        numbers = [
            self.intercept,
            self.y_center,
            self.y_scale,
            self.output_bias,
            *self.x_center,
            *self.x_scale,
            *self.coefficients,
            *self.hidden_bias,
            *self.output_weights,
        ]
        if not np.isfinite(numbers).all() or any(
            not np.isfinite(row).all() for row in self.hidden_weights
        ):
            raise ValueError("Les paramètres doivent être finis.")
        return self

    def predict(self, frame: pd.DataFrame) -> pd.Series:
        missing = set(self.predictors).difference(frame.columns)
        if missing:
            raise ModelingError(
                f"Entrées manquantes dans la source : {', '.join(sorted(missing))}."
            )
        values = frame[self.predictors].apply(pd.to_numeric, errors="coerce")
        x = values.to_numpy(dtype=float, na_value=np.nan)
        valid = np.isfinite(x).all(axis=1)
        output = np.full(len(x), np.nan)
        if self.kind in {"pls", "ols", "ridge"}:
            output[valid] = self.intercept + x[valid] @ self.coefficients
        elif self.kind == "mlp":
            z = (x[valid] - self.x_center) / self.x_scale
            hidden = np.tanh(z @ self.hidden_weights + self.hidden_bias)
            output[valid] = self.y_center + self.y_scale * (
                hidden @ self.output_weights + self.output_bias
            )
        elif valid.any() and self.booster_json is not None:
            z = (x[valid] - self.x_center) / self.x_scale
            output[valid] = self.y_center + self.y_scale * predict_booster(self.booster_json, z)
        return pd.Series(output, index=frame.index, name=self.target)


@dataclass(frozen=True)
class PredictiveResult:
    settings: PredictiveSettings
    artifacts: dict[str, PredictiveArtifact]
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    component_metrics: pd.DataFrame
    coefficients: pd.DataFrame
    loadings: pd.DataFrame
    correlations: pd.DataFrame
    cohort: pd.Index
    notes: tuple[str, ...]
    feature_importances: pd.DataFrame = field(default_factory=pd.DataFrame)
    target_loadings: pd.DataFrame = field(default_factory=pd.DataFrame)


def _maximum(x: Matrix) -> int:
    return int(np.linalg.matrix_rank(StandardScaler().fit_transform(x)))


def _estimator(settings: PredictiveSettings, k: int) -> Estimator:
    if settings.method == "pls":
        return PLSRegression(n_components=k, scale=False, max_iter=500)
    if settings.method == "ols":
        return LinearRegression()
    if settings.method == "ridge":
        return Ridge(alpha=settings.ridge_alpha, solver="svd")
    if settings.method == "xgboost":
        booster = make_booster(
            trees=settings.xgb_estimators,
            depth=settings.xgb_max_depth,
            learning_rate=settings.xgb_learning_rate,
        )
        return MultiOutputRegressor(booster, n_jobs=1)
    return MLPRegressor(
        hidden_layer_sizes=(settings.hidden_neurons,),
        activation="tanh",
        random_state=42,
        max_iter=settings.iterations,
        early_stopping=False,
    )


def _fit(
    x: Matrix, y: Matrix, settings: PredictiveSettings, k: int
) -> tuple[Estimator, StandardScaler, StandardScaler, list[str]]:
    xs, ys = StandardScaler().fit(x), StandardScaler().fit(y)
    if np.any(ys.var_ == 0):
        raise ModelingError("Une sortie est constante durant l’apprentissage.")
    model = _estimator(settings, k)
    standardized_y = ys.transform(y)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if y.shape[1] == 1 and isinstance(model, PLSRegression | MLPRegressor):
            standardized_y = standardized_y.ravel()
        model.fit(xs.transform(x), standardized_y)
    notes = []
    if any(issubclass(item.category, ConvergenceWarning) for item in caught):
        notes.append("L’algorithme a atteint sa limite d’itérations avant convergence.")
    if settings.method == "ols" and model.rank_ < x.shape[1]:
        notes.append(
            "Des entrées sont colinéaires. La solution OLS de norme minimale donne des "
            "prédictions, mais les coefficients individuels ne sont pas identifiables."
        )
    return model, xs, ys, notes


def chronological_split(dates: pd.Series, fraction: float) -> int:
    """Return the training count for ordered complete cases, keeping equal dates together."""
    n = len(dates)
    if n < 5:
        raise ModelingError("Il faut au moins cinq observations datées et complètes.")
    boundaries = np.flatnonzero(dates.to_numpy()[1:] != dates.to_numpy()[:-1]) + 1
    boundaries = boundaries[(boundaries >= 3) & (boundaries <= n - 2)]
    if not len(boundaries):
        raise ModelingError("Le partage nécessite des dates distinctes dans les deux périodes.")
    return int(boundaries[np.argmin(abs(boundaries - n * (1 - fraction)))])


def _component_curve(
    x: Matrix, y: Matrix, dates: pd.Series, settings: PredictiveSettings
) -> pd.DataFrame:
    date_codes = pd.factorize(dates, sort=False)[0]
    unique = np.arange(date_codes[-1] + 1)
    folds = min(settings.folds, len(unique) - 1)
    records = []
    for k in range(1, settings.components + 1):
        model, xs, ys, _ = _fit(x, y, settings, k)
        fitted = ys.inverse_transform(np.asarray(model.predict(xs.transform(x))).reshape(y.shape))
        errors = np.zeros(y.shape[1])
        baseline_errors = np.zeros(y.shape[1])
        scored_folds = 0
        if folds >= 2:
            for fit_dates, test_dates in TimeSeriesSplit(n_splits=folds).split(unique):
                fit_rows = date_codes <= fit_dates[-1]
                test = (date_codes >= test_dates[0]) & (date_codes <= test_dates[-1])
                if (
                    fit_rows.sum() < 3
                    or k > _maximum(x[fit_rows])
                    or np.any(np.ptp(y[fit_rows], axis=0) == 0)
                ):
                    continue
                cv, xcv, ycv, _ = _fit(x[fit_rows], y[fit_rows], settings, k)
                pred = ycv.inverse_transform(
                    np.asarray(cv.predict(xcv.transform(x[test]))).reshape(-1, y.shape[1])
                )
                errors += ((y[test] - pred) ** 2).sum(axis=0)
                baseline_errors += ((y[test] - ycv.mean_) ** 2).sum(axis=0)
                scored_folds += 1
        for i, target in enumerate(settings.targets):
            records.append(
                {
                    "Composantes": k,
                    "Sortie": target,
                    "R² apprentissage": prediction_metrics(y[:, i], fitted[:, i]).r_squared,
                    "Q² chronologique": 1 - errors[i] / baseline_errors[i]
                    if baseline_errors[i] and scored_folds == folds and folds >= 2
                    else np.nan,
                    "Blocs évalués": scored_folds,
                    "Blocs prévus": max(0, folds),
                }
            )
    return pd.DataFrame(records)


def _fitted_artifact(
    model: Estimator, xs: StandardScaler, ys: StandardScaler, settings: PredictiveSettings, i: int
) -> PredictiveArtifact:
    artifact = {
        "kind": settings.method,
        "target": settings.targets[i],
        "predictors": settings.predictors,
        "x_center": xs.mean_.tolist(),
        "x_scale": xs.scale_.tolist(),
        "y_center": float(ys.mean_[i]),
        "y_scale": float(ys.scale_[i]),
    }
    if isinstance(model, MLPRegressor):
        artifact.update(
            hidden_weights=model.coefs_[0].tolist(),
            hidden_bias=model.intercepts_[0].tolist(),
            output_weights=model.coefs_[1][:, i].tolist(),
            output_bias=float(model.intercepts_[1][i]),
        )
    elif isinstance(model, MultiOutputRegressor):
        booster = model.estimators_[i].get_booster()
        artifact["booster_json"] = booster.save_raw(raw_format="json").decode("utf-8")
    else:
        coef = np.atleast_2d(model.coef_)[i] * ys.scale_[i] / xs.scale_
        artifact.update(
            coefficients=coef.tolist(),
            intercept=float(
                ys.mean_[i] + ys.scale_[i] * np.atleast_1d(model.intercept_)[i] - xs.mean_ @ coef
            ),
        )
    return PredictiveArtifact.model_validate(artifact)


def _fit_checked(
    x: Matrix, y: Matrix, settings: PredictiveSettings
) -> tuple[Estimator, StandardScaler, StandardScaler, list[str]]:
    if settings.method in {"pls", "mlp"} and np.any(np.ptp(x, axis=0) == 0):
        constant = pd.Index(settings.predictors)[np.ptp(x, axis=0) == 0].tolist()
        raise ModelingError(f"Entrées constantes durant l’apprentissage : {', '.join(constant)}.")
    if settings.method == "pls" and settings.components > (rank := _maximum(x)):
        raise ModelingError(f"Le rang des entrées d’apprentissage permet {rank} composantes PSL.")
    return _fit(x, y, settings, settings.components)


def fit_sensor_on_training_rows(
    training: pd.DataFrame, settings: PredictiveSettings
) -> PredictiveArtifact:
    """Fit one sensor on an explicitly bounded, complete chronological training cohort."""
    if len(settings.targets) != 1 or len(training) < 3:
        raise ModelingError("La reconstitution exige une cible et trois observations complètes.")
    x = training[settings.predictors].to_numpy(dtype=float)
    y = training[settings.targets].to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ModelingError("Les données d’apprentissage du capteur doivent être finies.")
    model, xs, ys, _ = _fit_checked(x, y, settings)
    return _fitted_artifact(model, xs, ys, settings, 0)


def fit_predictive(frame: pd.DataFrame, settings: PredictiveSettings) -> PredictiveResult:
    """Train on earlier complete cases; score every dated row with complete inputs."""
    names = [*settings.predictors, *settings.targets]
    if set([settings.time_column, *names]).difference(frame.columns) or not frame.index.is_unique:
        raise ModelingError("Vérifiez les colonnes choisies et les identifiants des observations.")
    numbers = frame[names].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    dates, _ = display_timestamps(frame[settings.time_column])
    times = pd.Series(dates, index=frame.index, name="Horodatage")
    dated = times.dropna().sort_values(kind="stable")
    complete = numbers.loc[dated.index].dropna()
    n = chronological_split(dated.loc[complete.index], settings.validation_fraction)
    train = complete.iloc[:n]
    x = train[settings.predictors].to_numpy(dtype=float)
    y = train[settings.targets].to_numpy(dtype=float)
    model, xs, ys, notes = _fit_checked(x, y, settings)
    curve = pd.DataFrame()
    target_loadings = pd.DataFrame()
    coefficient_rows, loading_rows, importances = [], [], []
    if settings.method == "pls":
        vip = calculate_vip(model.x_scores_, model.x_weights_, model.y_loadings_)
        curve = _component_curve(x, y, dated.loc[train.index], settings)
        target_loadings = pd.DataFrame(
            model.y_loadings_,
            index=pd.Index(settings.targets, name="Variable"),
            columns=pd.RangeIndex(1, settings.components + 1, name="Composante"),
        )
        loading_rows = [
            {"Variable": v, "Composante": k + 1, "Loading X": model.x_loadings_[j, k]}
            for k in range(settings.components)
            for j, v in enumerate(settings.predictors)
        ]
    predictions = pd.DataFrame(index=frame.index)
    predictions["Horodatage"] = times
    predictions["Période"] = "Entrées ou date manquantes"
    can_predict = numbers[settings.predictors].notna().all(axis=1) & times.notna()
    predictions.loc[can_predict, "Période"] = "Prédiction seule"
    predictions.loc[train.index, "Période"] = "Apprentissage"
    validation = complete.index[n:]
    predictions.loc[validation, "Période"] = "Validation"
    artifacts: dict[str, PredictiveArtifact] = {}
    metrics = []
    correlations = []
    for i, target in enumerate(settings.targets):
        artifact = _fitted_artifact(model, xs, ys, settings, i)
        artifacts[target] = artifact
        actual = numbers[target]
        predictions[f"Mesure · {target}"] = actual
        pred = artifact.predict(numbers).where(times.notna())
        predictions[f"Prédiction · {target}"] = pred
        predictions[f"Résidu · {target}"] = actual - pred
        for period, ids in [("Apprentissage", train.index), ("Validation", validation)]:
            a, b = actual.loc[ids], pred.loc[ids]
            metric = prediction_metrics(a.to_numpy(dtype=float), b.to_numpy(dtype=float))
            metrics.append(
                {
                    "Sortie": target,
                    "Période": period,
                    "Observations": len(ids),
                    "R²": metric.r_squared,
                    "r de Pearson": a.corr(b) if a.nunique() > 1 and b.nunique() > 1 else None,
                    "MAE": float((a - b).abs().mean()),
                    "RMSE": metric.rmse_prediction,
                    "Biais (mesure − prédiction)": metric.residual_bias_actual_minus_predicted,
                }
            )
        gains = model.estimators_[i].feature_importances_ if settings.method == "xgboost" else None
        for j, var in enumerate(settings.predictors):
            correlations.append(
                {
                    "Sortie": target,
                    "Variable": var,
                    "r de Pearson": train[target].corr(train[var]) if xs.var_[j] > 0 else np.nan,
                }
            )
            if settings.method in {"pls", "ols", "ridge"}:
                coefficient = {
                    "Sortie": target,
                    "Variable": var,
                    "Coefficient normalisé": np.atleast_2d(model.coef_)[i, j],
                    "Coefficient physique": artifact.coefficients[j],
                }
                if settings.method == "pls":
                    coefficient["IVP"] = vip[j]
                coefficient_rows.append(coefficient)
            elif gains is not None:
                importances.append(
                    {
                        "Sortie": target,
                        "Variable": var,
                        "Importance (gain normalisé)": gains[j],
                    }
                )
    return PredictiveResult(
        settings,
        artifacts,
        predictions,
        pd.DataFrame(metrics),
        curve,
        pd.DataFrame(coefficient_rows),
        pd.DataFrame(loading_rows),
        pd.DataFrame(correlations),
        complete.index,
        tuple(notes),
        pd.DataFrame(importances),
        target_loadings,
    )


def reconcile_turbine(frame: pd.DataFrame, predicted_gap: pd.Series, sensor: str) -> pd.DataFrame:
    """Attribute the predicted signed flow imbalance to the operator-selected sensor."""
    flows = ["Débit HP", "Débit MP", "Débit BP"]
    if sensor not in flows or not set(flows).issubset(frame):
        raise ModelingError("Choisissez un débit HP, MP ou BP du bilan de la turbine.")
    output = frame.copy()
    new_columns = ["Écart prédit", f"{sensor} corrigé", "Écart après correction"]
    if set(new_columns).intersection(frame.columns):
        raise ModelingError("La source contient déjà des colonnes de réconciliation du même nom.")
    gap = predicted_gap.reindex(frame.index)
    corrected = frame[sensor] + (-gap if sensor == "Débit HP" else gap)
    output[new_columns[0]] = gap
    output[new_columns[1]] = corrected
    balance = output[flows].copy()
    balance[sensor] = corrected
    output[new_columns[2]] = balance[flows[0]] - balance[flows[1]] - balance[flows[2]]
    return output


class SavedPredictiveModel(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    name: str = Field(min_length=1, max_length=150)
    created: str
    source_key: str
    settings: PredictiveSettings
    outputs: list[PredictiveArtifact] = Field(min_length=1)
    train_count: int = Field(ge=1)
    validation_count: int = Field(ge=1)
    validation_metrics: dict[str, dict[str, float | None]] = Field(default_factory=dict)


def save_predictive_model(
    root: Path, source_key: str, name: str, result: PredictiveResult
) -> SavedPredictiveModel:
    periods = result.predictions["Période"]
    record = SavedPredictiveModel(
        name=name.strip(),
        created=datetime.now(UTC).isoformat(timespec="seconds"),
        source_key=source_key,
        settings=result.settings,
        outputs=list(result.artifacts.values()),
        train_count=int(periods.eq("Apprentissage").sum()),
        validation_count=int(periods.eq("Validation").sum()),
        validation_metrics={
            str(row["Sortie"]): {
                field: float(row[field]) if pd.notna(row[field]) else None
                for field in ["R²", "r de Pearson", "MAE", "RMSE", "Biais (mesure − prédiction)"]
            }
            for _, row in result.metrics.loc[result.metrics["Période"].eq("Validation")].iterrows()
        },
    )
    _atomic_write(
        root / "predictive" / f"{uuid4().hex}.json", record.model_dump_json(indent=2).encode()
    )
    return record
