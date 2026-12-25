# ruff: noqa: RUF001
"""Read-only OLS investigations on an archived candidate's exact observations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm
from numpy.typing import NDArray
from pydantic import AwareDatetime, Field, model_validator
from scipy.special import ndtri  # type: ignore[import-untyped]

from plant_energy_modeler.config import Frequency, StrictModel
from plant_energy_modeler.errors import ModelingError
from plant_energy_modeler.features import PERIOD_START_UTC as TIME
from plant_energy_modeler.metrics import prediction_metrics
from plant_energy_modeler.model_config import ModelRunRecipe
from plant_energy_modeler.modeling import SharedModelDataset, build_shared_model_dataset
from plant_energy_modeler.recipes import FeatureSetRecipe
from plant_energy_modeler.workbench import SavedCandidate

FloatArray = NDArray[np.float64]


class RegressionOptions(StrictModel):
    """A lower block number enters earlier. Tied terms enter together."""

    schema_version: Literal["1"] = "1"
    blocks: dict[str, int] = Field(default_factory=dict)
    max_lag: int = Field(default=7, ge=1, le=168)
    omitted_utc: AwareDatetime | None = None
    reason: str = ""

    @model_validator(mode="after")
    def validate_experiment(self) -> RegressionOptions:
        if (self.omitted_utc is not None) != bool(self.reason.strip()):
            raise ValueError("Une période omise et un motif explicite sont requis ensemble.")
        if any(rank < 1 for rank in self.blocks.values()):
            raise ValueError("Chaque bloc doit avoir un numéro positif.")
        return self


@dataclass(frozen=True)
class RegressionReview:
    metadata: dict[str, Any]
    influence: pd.DataFrame
    stages: pd.DataFrame
    coefficients: pd.DataFrame
    errors: pd.DataFrame
    lags: pd.DataFrame
    segments: pd.DataFrame
    validation: pd.DataFrame

    def to_json(self) -> bytes:
        """Export options, observation identities and separate sensitivity results."""
        data = dict(self.metadata)
        for key in (
            "influence",
            "stages",
            "coefficients",
            "errors",
            "lags",
            "segments",
            "validation",
        ):
            data[key] = json.loads(
                getattr(self, key).to_json(
                    orient="records", date_format="iso", date_unit="ns", double_precision=15
                )
            )
        return json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")


def _dataset(candidate: SavedCandidate) -> SharedModelDataset:
    inputs = candidate.report_inputs
    ds = build_shared_model_dataset(
        inputs.prepared_features,
        inputs.included_rows,
        FeatureSetRecipe.model_validate(inputs.feature_manifest["recipe"]),
        ModelRunRecipe.model_validate(candidate.manifest["recipe"]),
    )
    saved = candidate.model_rows.reset_index(drop=True)
    rows = ds.row_mask
    if not (
        len(saved) == len(rows)
        and pd.DatetimeIndex(saved[TIME]).equals(pd.DatetimeIndex(rows[TIME]))
        and np.array_equal(saved["selected_for_model"], rows["selected_for_model"])
        and np.array_equal(saved["split"], rows["split"])
    ):
        raise ModelingError("Les périodes reconstruites diffèrent du masque du candidat.")
    pred = candidate.predictions
    if not (
        pd.DatetimeIndex(pred[TIME]).equals(pd.DatetimeIndex(ds.selected_rows[TIME]))
        and np.array_equal(pred["split"], ds.selected_rows["split"])
        and np.array_equal(pred["actual"], ds.selected_rows[ds.recipe.target_column])
    ):
        raise ModelingError("Les observations ne correspondent pas aux prédictions archivées.")
    return ds


def _fit(x: FloatArray, y: FloatArray) -> Any:
    design = sm.add_constant(x, has_constant="add")
    if (
        len(y) <= design.shape[1]
        or np.linalg.matrix_rank(design) != design.shape[1]
        or np.ptp(y) == 0
    ):
        raise ModelingError("Rang incomplet, cible constante ou degrés de liberté insuffisants.")
    return sm.OLS(y, design, hasconst=True).fit(use_t=True)


def _chronology(
    dates: pd.DatetimeIndex,
    frequency: Frequency,
    timezone: str,
    residuals: FloatArray,
    max_lag: int,
) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Never correlate across a missing interval, even when lag exceeds the gap."""
    if dates.tz is None or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ModelingError("La chronologie exige des dates uniques, ordonnées et avec fuseau.")
    elapsed = np.asarray((dates[1:] - dates[:-1]) / pd.Timedelta(1, unit="h"))
    if frequency == Frequency.HOURLY:
        adjacent = elapsed == 1
    else:
        local_days = dates.tz_convert(timezone).tz_localize(None).normalize()
        adjacent = (local_days[1:] - local_days[:-1] == pd.Timedelta(1, unit="D")) & np.isin(
            elapsed, [23, 24, 25]
        )
    segment = np.r_[0, (~adjacent).cumsum()]
    starts = np.r_[0, np.flatnonzero(~adjacent) + 1]
    ends = np.r_[starts[1:], len(dates)]
    boundaries = pd.DataFrame(
        {
            "first_utc": dates[starts],
            "last_utc": dates[ends - 1],
            "n": ends - starts,
        }
    )
    pairs = []
    for lag in range(1, min(max_lag + 1, len(dates))):
        same = segment[lag:] == segment[:-lag]
        hours = np.asarray((dates[lag:] - dates[:-lag]) / pd.Timedelta(1, unit="h"))
        # A calendar day across a DST change contributes to its true 23/25-hour bin.
        for duration in np.unique(hours[same]) if same.any() else [np.nan]:
            valid = same & (hours == duration)
            left, right = residuals[:-lag][valid], residuals[lag:][valid]
            r = None
            if len(left) >= 3 and np.ptp(left) > 0 and np.ptp(right) > 0:
                r = float(np.corrcoef(left, right)[0, 1])
            pairs.append({"lag": lag, "hours": duration, "pairs": len(left), "correlation": r})
    return pd.DataFrame(pairs), boundaries, bool(adjacent.all() and (elapsed == elapsed[0]).all())


def _influence(
    fit: Any, ds: SharedModelDataset, candidate: SavedCandidate, timezone: str
) -> tuple[pd.DataFrame, bool]:
    resid = np.asarray(fit.resid)
    y = ds.y_train
    scale_ok = np.linalg.norm(resid) > 1e-10 * np.linalg.norm(y - y.mean())
    leverage = np.asarray(fit.get_influence().hat_matrix_diag)
    studentized = np.full_like(resid, np.nan)
    cook = np.full_like(resid, np.nan)
    usable = (1.0 - leverage > 1e-10) & scale_ok
    if usable.any():
        h = leverage[usable]
        studentized[usable] = resid[usable] / np.sqrt(fit.mse_resid * (1 - h))
        cook[usable] = studentized[usable] ** 2 * h / (len(fit.params) * (1 - h))
    n = len(y)
    ranks = pd.Series(resid).rank(method="average").to_numpy()
    infl = pd.DataFrame(
        {
            TIME: ds.train_timestamps,
            "local": [stamp.isoformat() for stamp in ds.train_timestamps.tz_convert(timezone)],
            "observation_index": candidate.predictions["observation_index"].to_numpy()[:n],
            "actual": y,
            "fitted": fit.fittedvalues,
            "residual": resid,
            "leverage": leverage,
            "studentized": studentized,
            "cook_d": cook,
            "normal_quantile": ndtri((ranks - 0.5) / n),
        }
    )
    return infl, bool(scale_ok)


def _standard_errors(
    ds: SharedModelDataset, fit: Any, regular: bool, scale_ok: bool, lag: int
) -> tuple[pd.DataFrame, str]:
    stable = bool(np.all(1 - fit.get_influence().hat_matrix_diag > 1e-10))
    se = pd.DataFrame(
        {
            "term": ["intercept", *ds.recipe.model_terms],
            "estimate": fit.params,
            "se_ols": fit.bse if scale_ok else np.nan,
            "se_hc3": fit.HC3_se if scale_ok and stable else np.nan,
            "se_hac": np.nan,
        }
    )
    if not scale_ok:
        return se, "Variance résiduelle négligeable. Erreurs-types et influence indéfinies."
    if not regular:
        return se, "HAC indisponible en présence de lacunes ou d’intervalles inégaux."
    if lag >= len(ds.y_train):
        return se, "HAC indisponible. Réduisez le retard maximal sous l’effectif d’entraînement."
    robust = fit.get_robustcov_results(
        cov_type="HAC", maxlags=lag, kernel="bartlett", use_correction=True
    )
    se["se_hac"] = robust.bse
    return se, f"HAC de Newey-West, noyau de Bartlett, retard maximal {lag}, correction n/(n−p)."


def review_regression(candidate: SavedCandidate, options: RegressionOptions) -> RegressionReview:
    """Explicit diagnostic refits only. Never changes candidate diagnostics or training rows."""
    ds = _dataset(candidate)
    terms = ds.recipe.model_terms
    block = options.blocks or {term: i + 1 for i, term in enumerate(terms)}
    if set(block) != set(terms):
        raise ModelingError("Attribuez exactement une fois chaque prédicteur du candidat.")
    timezone = candidate.report_inputs.project["time"]["plant_timezone"]
    fit = _fit(ds.x_train, ds.y_train)
    val_design = sm.add_constant(ds.x_validation, has_constant="add")
    base_predictions = fit.predict(val_design)
    tol = ds.recipe.replay_tolerance
    if not np.allclose(
        np.r_[fit.fittedvalues, base_predictions],
        candidate.predictions["ols_predicted"],
        rtol=tol.relative,
        atol=tol.absolute,
    ):
        raise ModelingError("Les prédictions OLS reconstruites diffèrent des valeurs archivées.")

    influence, scale_ok = _influence(fit, ds, candidate, timezone)
    lags, segments, regular = _chronology(
        ds.train_timestamps,
        ds.recipe.prepared_frequency,
        timezone,
        fit.resid,
        options.max_lag,
    )
    if not scale_ok:
        lags["correlation"] = np.nan
    errors, hac_note = _standard_errors(ds, fit, regular, scale_ok, options.max_lag)
    validation = pd.DataFrame(
        {
            TIME: ds.validation_timestamps,
            "actual": ds.y_validation,
            "reference": base_predictions,
        }
    )
    stages: list[dict[str, Any]] = []
    coefficients: list[dict[str, Any]] = []

    def record(label: str, model: Any, columns: list[int], predictions: FloatArray) -> None:
        metrics = prediction_metrics(ds.y_validation, predictions)
        names = [terms[i] for i in columns]
        previous = stages[-1] if stages else None
        stages.append(
            {
                "stage": label,
                "terms": " + ".join(names),
                "n_train": int(model.nobs),
                "n_validation": metrics.row_count,
                "r2_train": float(model.rsquared),
                "delta_r2": model.rsquared - previous["r2_train"] if previous else None,
                "rmse_validation": metrics.rmse_prediction,
                "delta_rmse": (
                    metrics.rmse_prediction - previous["rmse_validation"] if previous else None
                ),
                "bias_validation": metrics.residual_bias_actual_minus_predicted,
            }
        )
        coefficients.extend(
            {"stage": label, "term": name, "estimate": float(b)}
            for name, b in zip(["intercept", *names], model.params, strict=True)
        )

    for rank in sorted(set(block.values())):
        indices = [i for i, term in enumerate(terms) if block[term] <= rank]
        if len(indices) == len(terms):
            record(f"Bloc {rank}", fit, indices, base_predictions)
        else:
            reduced = _fit(ds.x_train[:, indices], ds.y_train)
            pred = reduced.predict(val_design[:, [0, *(i + 1 for i in indices)]])
            record(f"Bloc {rank}", reduced, indices, pred)

    if options.omitted_utc is not None:
        keep = ds.train_timestamps != pd.Timestamp(options.omitted_utc)
        if keep.all():
            raise ModelingError("La période omise doit appartenir à l’entraînement.")
        sensitivity = _fit(ds.x_train[keep], ds.y_train[keep])
        alternative = sensitivity.predict(val_design)
        record("Sensibilité", sensitivity, list(range(len(terms))), alternative)
        # On different samples, a training R² change is not an incremental contribution.
        stages[-1]["delta_r2"] = None
        validation["sensitivity"] = alternative
        validation["change"] = alternative - base_predictions

    metadata = {
        "schema_version": "1",
        "candidate_id": candidate.candidate_id,
        "options": options.model_copy(update={"blocks": block}).model_dump(mode="json"),
        "target": ds.recipe.target_column,
        "timezone": timezone,
        "frequency": ds.recipe.prepared_frequency.value,
        "split": ds.recipe.split.model_dump(mode="json"),
        "validation_role": "development",
        "sample": ds.audit.model_dump(mode="json"),
        "hac_note": hac_note,
        "scale_ok": scale_ok,
        "residual": "actual - predicted",
    }
    return RegressionReview(
        metadata,
        influence,
        pd.DataFrame(stages),
        pd.DataFrame(coefficients),
        errors,
        lags,
        segments,
        validation,
    )
