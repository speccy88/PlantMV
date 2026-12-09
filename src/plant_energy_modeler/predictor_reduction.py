"""Training evidence for reviewing predictors before a user-requested refit."""

import numpy as np
import pandas as pd

from plant_energy_modeler.exercise_predictive import PredictiveResult

COEFFICIENT = "|Coefficient normalisé|"
VIP = "IVP"
GAIN = "Gain normalisé"
PERMUTATION = "Hausse de RMSE normalisée"
TRY_REMOVAL = "Tester le retrait"


def predictor_evidence(result: PredictiveResult, frame: pd.DataFrame) -> pd.DataFrame:
    """Protect predictors that meet the retention criteria for any modeled output."""
    method = result.settings.method
    if method in {"ols", "ridge", "pls"}:
        evidence = result.coefficients.rename(columns={"Coefficient normalisé": COEFFICIENT})
        evidence = evidence.assign(**{COEFFICIENT: evidence[COEFFICIENT].abs()})
        metrics = [COEFFICIENT, VIP] if method == "pls" else [COEFFICIENT]
    elif method == "xgboost":
        evidence = result.feature_importances.rename(columns={"Importance (gain normalisé)": GAIN})
        metrics = [GAIN]
    else:
        # Reorder one input at a time on a shared reproducible sample of training rows.
        rows = result.predictions.index[result.predictions["Période"].eq("Apprentissage")]
        data = frame.loc[rows].sample(n=min(len(rows), 512), random_state=42)
        rng = np.random.default_rng(42)
        permutations = [rng.permutation(len(data)) for _ in range(3)]
        records = []
        for target, artifact in result.artifacts.items():
            actual = pd.to_numeric(data[target])
            baseline = np.sqrt(((artifact.predict(data) - actual) ** 2).mean())
            for predictor in result.settings.predictors:
                values = data[predictor].to_numpy()
                errors = []
                for permutation in permutations:
                    permuted = data.assign(**{predictor: values[permutation]})
                    errors.append(np.sqrt(((artifact.predict(permuted) - actual) ** 2).mean()))
                records.append(
                    {
                        "Variable": predictor,
                        PERMUTATION: (np.mean(errors) - baseline) / artifact.y_scale,
                    }
                )
        evidence = pd.DataFrame(records)
        metrics = [PERMUTATION]
    return evidence.groupby("Variable", sort=False)[metrics].max().loc[result.settings.predictors]


def review_predictors(
    evidence: pd.DataFrame, thresholds: dict[str, float], *, require_all: bool = True
) -> pd.DataFrame:
    """Classify by explicit retention criteria, keeping undetermined inputs for review."""
    table = evidence.copy()
    decisions = []
    reasons = []
    for _, row in evidence.iterrows():
        if any(not np.isfinite(row[column]) for column in thresholds):
            decisions.append("À vérifier")
            reasons.append("Indicateur indisponible")
            continue
        checks = []
        for column, threshold in thresholds.items():
            # Zero gain (or zero permutation impact) supplies no evidence of importance.
            passed = row[column] >= threshold
            if column in {GAIN, PERMUTATION} and threshold == 0:
                passed = row[column] > 0
            checks.append(bool(passed))
        retain = all(checks) if require_all else any(checks)
        decisions.append("Conserver" if retain else TRY_REMOVAL)
        reasons.append(
            " · ".join(
                f"{name} ({'critère rempli' if ok else 'critère non rempli'})"
                for name, ok in zip(thresholds, checks, strict=True)
            )
        )
    table["Proposition"] = decisions
    table["Motif"] = reasons
    return table
