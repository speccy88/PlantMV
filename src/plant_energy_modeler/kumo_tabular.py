"""Chronological, local Kumo Tabular regression using NVIDIA's optional SDM runtime."""

from dataclasses import dataclass
from importlib import import_module
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from plant_energy_modeler.errors import ModelingError
from plant_energy_modeler.exercise_predictive import chronological_split
from plant_energy_modeler.metrics import prediction_metrics
from plant_energy_modeler.timebase import display_timestamps

type KumoSize = Literal["small", "medium", "large"]
type KumoDevice = Literal["auto", "cpu", "cuda", "directml"]
_QUERY_BATCH = 64


@dataclass(frozen=True)
class KumoResult:
    predictions: pd.DataFrame
    metrics: dict[str, float | None]
    baseline_metrics: dict[str, float | None]
    training_rows: int
    context_rows: int
    validation_rows: int
    prediction_only_rows: int
    excluded_rows: int
    training_end: pd.Timestamp
    device: str


def _predict(
    x_context: pd.DataFrame,
    y_context: pd.DataFrame,
    x_query: pd.DataFrame,
    stypes: dict[str, str],
    size: KumoSize,
    device: KumoDevice,
) -> tuple[NDArray[np.float64], str]:
    if device == "directml":
        from plant_energy_modeler.kumo_directml import directml_session, predict_onnx

        if size != "small":
            raise ModelingError("La version ONNX pour DirectML est disponible en taille Small.")
        session, execution_device = directml_session()
        values = predict_onnx(session, x_context, y_context, x_query, stypes, _QUERY_BATCH)
        return values, execution_device
    try:
        torch = import_module("torch")
        sdm = import_module("sdm")
    except (ImportError, OSError, RuntimeError) as exc:
        raise ModelingError(
            "Installez le moteur local avec uv sync --extra ui --extra kumo, puis relancez PlantMV."
        ) from exc
    use_gpu = device != "cpu" and torch.version.cuda is not None and torch.cuda.is_available()
    if device == "cuda" and not use_gpu:
        raise ModelingError(
            "Le moteur PyTorch de PlantMV ne détecte aucun périphérique CUDA. "
            "Sélectionnez CPU ou vérifiez le pilote et la version de PyTorch."
        )
    actual_device = "cuda" if use_gpu else "cpu"
    predictions = []
    # The fitted SDM model stores a context cache. Keep it local to this evaluation.
    try:
        model = sdm.models.KumoTabular(task="regression", size=size, device=actual_device)
        try:
            tensor = sdm.TableTensor.from_pandas
            with torch.inference_mode():
                model.fit(
                    x=tensor(x_context, stypes=stypes, device=actual_device),
                    y=tensor(
                        y_context, stypes={y_context.columns[0]: "numerical"}, device=actual_device
                    ),
                    num_estimators=1,
                    generator=torch.Generator(device=actual_device).manual_seed(42),
                )
                for start in range(0, len(x_query), _QUERY_BATCH):
                    batch = x_query.iloc[start : start + _QUERY_BATCH]
                    output = model.predict(tensor(batch, stypes=stypes, device=actual_device))
                    median = output["q500"].numerical.squeeze(-1).cpu().numpy()
                    if median.shape != (len(batch),) or not np.isfinite(median).all():
                        raise ModelingError("Kumo a renvoyé des médianes invalides.")
                    predictions.append(median.astype(np.float64))
        finally:
            model.clear()
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        raise ModelingError(f"Échec du moteur local Kumo ({exc}).") from exc
    return np.concatenate(predictions), actual_device


def _metrics(
    actual: NDArray[np.float64], predicted: NDArray[np.float64]
) -> dict[str, float | None]:
    metrics = prediction_metrics(actual, predicted)
    return {
        "MAE": float(np.mean(np.abs(actual - predicted))),
        "RMSE": metrics.rmse_prediction,
        "R²": metrics.r_squared,
        "Biais": metrics.residual_bias_actual_minus_predicted,
    }


def evaluate_kumo(
    frame: pd.DataFrame,
    *,
    predictors: list[str],
    target: str,
    time_column: str,
    validation_fraction: float = 0.2,
    size: KumoSize = "small",
    device: KumoDevice = "auto",
    context_limit: int = 512,
) -> KumoResult:
    """Predict later rows from the newest complete training rows, without updating the weights."""
    columns = [*predictors, target, time_column]
    if (
        not predictors
        or len(set(columns)) != len(columns)
        or not frame.index.is_unique
        or not frame.columns.is_unique
        or set(columns).difference(frame.columns)
    ):
        raise ModelingError("Vérifiez les colonnes de temps, de cible et de prédicteurs.")
    if not 0 < validation_fraction < 1 or not 3 <= context_limit <= 4096:
        raise ModelingError(
            "Vérifiez la fraction de validation et la taille du contexte (3 à 4096)."
        )
    if size not in {"small", "medium", "large"} or device not in {
        "auto",
        "cpu",
        "cuda",
        "directml",
    }:
        raise ModelingError("Taille de modèle ou périphérique Kumo inconnu.")
    if len(predictors) > 500:
        raise ModelingError("Sélectionnez au plus 500 prédicteurs pour cet estimateur Kumo.")
    x = frame[predictors].copy()
    stypes = {}
    for col in predictors:
        dtype = x[col].dtype
        if (
            pd.api.types.is_bool_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(dtype)
        ):
            x[col] = x[col].astype("string")
            stypes[col] = "categorical"
        elif pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_complex_dtype(dtype):
            x[col] = x[col].replace([np.inf, -np.inf], np.nan)
            stypes[col] = "numerical"
        else:
            raise ModelingError(f"Type de prédicteur non pris en charge pour « {col} ».")
    y = pd.to_numeric(frame[target], errors="coerce").replace([np.inf, -np.inf], np.nan)
    dates, _ = display_timestamps(frame[time_column])
    dated = pd.Series(dates, index=frame.index).where(x.notna().all(axis=1)).dropna()
    dated = dated.sort_values(kind="stable")
    complete = dated[y.loc[dated.index].notna()]
    n = chronological_split(complete, validation_fraction)
    training = complete.iloc[:n]
    context = training.tail(context_limit).index
    if y.loc[context].nunique() < 2 or not x.loc[context].nunique().gt(1).any():
        raise ModelingError("Le contexte doit contenir une cible et un prédicteur qui varient.")
    cutoff = training.iloc[-1]
    query = dated[(dated > cutoff) & (y.notna() | frame[target].isna()).loc[dated.index]]
    observed = y.loc[query.index]
    prediction, actual_device = _predict(
        x.loc[context], y.loc[context].to_frame(), x.loc[query.index], stypes, size, device
    )
    mean = float(y.loc[context].mean())
    scored = observed.notna().to_numpy()
    actual = observed[scored].to_numpy(dtype=np.float64)
    result = pd.DataFrame(
        {
            "Horodatage": query,
            "Période": np.where(scored, "Validation", "Prédiction seule"),
            "Mesure": observed,
            "Prédiction": prediction,
            "Résidu": observed - prediction,
            "Moyenne du contexte": mean,
        },
        index=query.index,
    )
    return KumoResult(
        predictions=result,
        metrics=_metrics(actual, prediction[scored]),
        baseline_metrics=_metrics(actual, np.full(len(actual), mean)),
        training_rows=n,
        context_rows=len(context),
        validation_rows=len(actual),
        prediction_only_rows=len(query) - len(actual),
        excluded_rows=len(frame) - n - len(query),
        training_end=cutoff,
        device=actual_device,
    )
