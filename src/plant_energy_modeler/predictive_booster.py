"""Optional CPU XGBoost models stored in their native, non-executable JSON format."""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import import_module
from types import ModuleType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from plant_energy_modeler.errors import ModelingError


def _xgboost() -> ModuleType:
    try:
        return import_module("xgboost")
    except (ImportError, OSError) as exc:
        raise ModelingError(
            "XGBoost est indisponible. Installez la dépendance optionnelle de PlantMV "
            "avec pip install '.[xgboost]'."
        ) from exc


def make_booster(*, trees: int, depth: int, learning_rate: float) -> Any:
    return _xgboost().XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        n_estimators=trees,
        max_depth=depth,
        learning_rate=learning_rate,
        importance_type="gain",
        random_state=42,
        n_jobs=1,
    )


def validate_booster_json(payload: str, predictors: int) -> None:
    """Check the deployable model's type and dimensions without loading the native library."""
    try:
        learner = json.loads(payload)["learner"]
        parameters = learner["learner_model_param"]
        if (
            int(parameters["num_feature"]) == predictors
            and int(parameters.get("num_target", "1")) == 1
            and learner["gradient_booster"]["name"] == "gbtree"
            and learner["objective"]["name"] == "reg:squarederror"
        ):
            return
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Le modèle JSON XGBoost est illisible.") from exc
    raise ValueError("Le type, les entrées ou la sortie du modèle XGBoost sont incompatibles.")


@lru_cache(maxsize=4)
def _load_booster(payload: str) -> Any:
    engine = _xgboost()
    try:
        return engine.Booster(params={"nthread": 1}, model_file=bytearray(payload, "utf-8"))
    except engine.core.XGBoostError as exc:
        raise ModelingError("Le moteur XGBoost ne peut pas charger le modèle enregistré.") from exc


def predict_booster(payload: str, standardized: NDArray[np.float64]) -> NDArray[np.float64]:
    prediction = _load_booster(payload).inplace_predict(standardized)
    return np.asarray(prediction, dtype=np.float64)
