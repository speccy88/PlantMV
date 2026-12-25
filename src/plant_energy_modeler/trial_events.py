# ruff: noqa: RUF001
"""Prospective event matching and chronological validation on a declared sampling grid."""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import AwareDatetime, Field
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.trial_analysis import TrialReport, Vector, require_columns


class EventRecipe(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    campaign: str
    event: str
    clock: str = "period_start_utc"
    cadence_minutes: int = Field(gt=0, le=1440)
    horizon_steps: int = Field(gt=0, le=10080)
    definition: str = Field(min_length=1)
    alarm: str | None = None
    predictors: tuple[str, ...] = ()
    cutoff: AwareDatetime | None = None
    threshold: float = Field(gt=0, lt=1, default=0.5)


def _timeline(frame: pd.DataFrame, spec: EventRecipe) -> pd.DataFrame:
    cols = [spec.campaign, spec.event, spec.clock, *spec.predictors]
    if spec.alarm is not None:
        cols.append(spec.alarm)
    require_columns(frame, cols)
    if not spec.definition.strip():
        raise ConfigurationError("Décrivez la confirmation indépendante des événements.")
    if frame.empty:
        raise ConfigurationError("Sélection vide.")
    clock = frame[spec.clock]
    if pd.api.types.is_numeric_dtype(clock):
        raise ConfigurationError("Choisissez une colonne horodatée en UTC.")
    df = pd.DataFrame(
        {
            "time": pd.to_datetime(clock, errors="coerce", utc=True, format="mixed"),
            "id": frame[spec.campaign].astype("string").str.strip(),
        }
    )
    if df.isna().any().any() or df.time.duplicated().any() or df.id.str.strip().eq("").any():
        raise ConfigurationError("Vérifiez les horodatages uniques et les campagnes complètes.")
    for name, column in [("event", spec.event), ("alarm", spec.alarm)]:
        if column is not None:
            raw = frame[column]
            flag = pd.to_numeric(raw, errors="coerce")
            if (raw.notna() & ~flag.isin([0, 1])).any():
                raise ConfigurationError(f"{column} attend 0, 1 ou une valeur manquante.")
            df[name] = flag.astype(float)
    for i, column in enumerate(spec.predictors):
        df[f"x{i}"] = pd.to_numeric(frame[column], errors="coerce").astype(float)
    df = df.sort_values("time").reset_index(drop=True)
    delta = df.time.diff()
    step = pd.Timedelta(spec.cadence_minutes, unit="min")
    same = df.id.eq(df.id.shift()).fillna(False)
    if (same & delta.lt(step)).any():
        raise ConfigurationError("L’intervalle déclaré dépasse l’espacement des mesures.")
    df["boundary"] = ~same | delta.ne(step)
    return df


def _ratio(num: float, den: float) -> float | None:
    return num / den if den else None


def _segments(df: pd.DataFrame, known: pd.Series) -> pd.Series:
    return (df.boundary | ~known | ~known.shift(fill_value=False)).cumsum()


def _episodes(df: pd.DataFrame, spec: EventRecipe) -> TrialReport:
    """Credit one onset per event. A surviving alarm cannot warn again without clearing."""
    horizon = spec.horizon_steps
    known = df.alarm.notna() & df.event.notna()
    groups = _segments(df, known)
    z = df.loc[known]
    events = []
    episodes = []
    exposure = 0
    for _, seg in z.groupby(groups[known], sort=False):
        event = seg.event.to_numpy() == 1
        alarm = seg.alarm.to_numpy() == 1
        positions = np.flatnonzero(event)
        # Only events with the entire previous horizon can enter the recall denominator.
        starts = np.flatnonzero(alarm & ~np.r_[False, alarm[:-1]])
        exposure += max(len(seg) - horizon, 0)
        matched: dict[int, int] = {}
        for start in starts:
            idx = int(np.searchsorted(positions, start, side="right"))
            stop = int(start + horizon)
            lead = None
            if idx < len(positions) and positions[idx] <= stop:
                at = int(positions[idx])
                if at < horizon:
                    status = "Censuré"
                elif at in matched:
                    status = "Répétition"
                else:
                    matched[at] = int(start)
                    lead = (at - int(start)) * spec.cadence_minutes
                    status = "Détection"
            else:
                status = "Fausse alarme" if stop < len(seg) else "Censuré"
            episodes.append(
                {
                    "Campagne": seg.id.iloc[0],
                    "Début UTC": seg.time.iloc[start],
                    "Classe": status,
                    "Préavis (min)": lead,
                }
            )
        for position in positions:
            at = int(position)
            detected = int(at) in matched
            status = "Censuré" if at < horizon else ("Détecté" if detected else "Manqué")
            events.append(
                {
                    "Campagne": seg.id.iloc[0],
                    "Événement UTC": seg.time.iloc[at],
                    "Classe": status,
                    "Préavis (min)": (at - matched[at]) * spec.cadence_minutes
                    if detected
                    else None,
                }
            )
    if not exposure:
        raise ConfigurationError("Aucune fenêtre complète. Vérifiez la cadence et l’horizon.")
    hours = exposure * spec.cadence_minutes / 60
    hits = sum(r["Classe"] == "Détection" for r in episodes)
    false = sum(r["Classe"] == "Fausse alarme" for r in episodes)
    repeats = sum(r["Classe"] == "Répétition" for r in episodes)
    missed = sum(r["Classe"] == "Manqué" for r in events)
    summary = {
        "Détections": hits,
        "Manqués": missed,
        "Répétitions": repeats,
        "Fausses alarmes": false,
        "Rappel": _ratio(hits, hits + missed),
        "Précision": _ratio(hits, hits + repeats + false),
        "Heures couvertes": hours,
        "Fausses alarmes/h": false / hours,
    }
    counts = {
        "Lignes": len(df),
        "Lignes sans statut complet": int((~known).sum()),
        "Épisodes censurés": len(episodes) - hits - repeats - false,
        "Événements censurés": int(df.event.eq(1).sum()) - hits - missed,
        "Fenêtres complètes": exposure,
    }
    return TrialReport(
        spec,
        {
            "Épisodes et événements": pd.DataFrame([summary]),
            "Couverture": pd.DataFrame([counts]),
            "Épisodes": pd.DataFrame(episodes),
            "Événements": pd.DataFrame(events),
        },
        [
            "Un épisode commence à la première alarme active d’une séquence continue. "
            "Un trou, un statut inconnu ou une nouvelle campagne coupe la séquence.",
            f"Chaque début vise le premier événement strictement futur dans les "
            f"{spec.horizon_steps * spec.cadence_minutes} minutes suivantes. La première alerte "
            "compte une fois. Les répétitions réduisent la précision.",
            "Le rappel exige un historique complet avant la panne. Une alerte sans événement "
            "n’est fausse que si tout son horizon est connu. Les heures couvertes additionnent "
            "un pas par fenêtre complète.",
        ],
    )


def validate_alarms(frame: pd.DataFrame, spec: EventRecipe) -> TrialReport:
    if spec.alarm is None or spec.predictors or spec.cutoff is not None:
        raise ConfigurationError("Choisissez une alarme binaire sans prédicteurs ni coupure.")
    return _episodes(_timeline(frame, spec), spec)


def _forecast_labels(df: pd.DataFrame, horizon: int) -> pd.Series:
    """Mark every fully observed time window (t, t+h] within a known campaign segment."""
    known = df.event.notna()
    segment = _segments(df, known)
    complete = known & segment.eq(segment.shift(-horizon))
    count = df.event.rolling(horizon, min_periods=horizon).sum().shift(-horizon)
    return count.gt(0).astype(float).where(complete)


def _performance(y: Vector, prob: Vector, threshold: float) -> dict[str, object]:
    truth = y == 1
    pred = prob >= threshold
    tp = int((truth & pred).sum())
    tn = int((~truth & ~pred).sum())
    fp = int(pred.sum()) - tp
    fn = int(truth.sum()) - tp
    return {
        "VP": tp,
        "FP": fp,
        "VN": tn,
        "FN": fn,
        "Rappel": _ratio(tp, tp + fn),
        "Précision": _ratio(tp, tp + fp),
        "Spécificité": _ratio(tn, tn + fp),
        "Brier": np.mean((prob - y) ** 2),
        "AUC ROC": roc_auc_score(y, prob) if len(np.unique(y)) == 2 else None,
    }


def forecast_events(frame: pd.DataFrame, spec: EventRecipe) -> TrialReport:
    """Use only predictors at forecast time. Embargo every incomplete label horizon."""
    if not spec.predictors or spec.cutoff is None or spec.alarm is not None:
        raise ConfigurationError("Indiquez les prédicteurs et une coupure chronologique.")
    df = _timeline(frame, spec)
    before = df.time.lt(spec.cutoff)
    if before.groupby(df.id).nunique().gt(1).any():
        raise ConfigurationError("La coupure sépare une campagne. Choisissez le début d’une autre.")
    features = [f"x{i}" for i in range(len(spec.predictors))]
    labels = _forecast_labels(df, spec.horizon_steps)
    finite = pd.Series(np.isfinite(df[features].to_numpy()).all(axis=1), index=df.index)
    train = before & labels.notna() & finite
    valid = ~before & labels.notna() & finite
    y = labels.loc[train].to_numpy(dtype=float)
    actual = labels.loc[valid].to_numpy(dtype=float)
    if not len(actual) or len(np.unique(y)) != 2:
        raise ConfigurationError("Il faut les deux classes en apprentissage et une validation.")
    if len(y) <= len(features) + 1:
        raise ConfigurationError("Trop peu de fenêtres d’apprentissage pour les prédicteurs.")
    scaler = StandardScaler()
    x = scaler.fit_transform(df.loc[train, features].to_numpy())
    if np.linalg.matrix_rank(x) < x.shape[1]:
        raise ConfigurationError("Retirez les prédicteurs constants ou redondants.")
    model = LogisticRegression(C=1.0, max_iter=1000)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            model.fit(x, y)
        except ConvergenceWarning as exc:
            raise ConfigurationError("La régression logistique n’a pas convergé.") from exc
    score = ~before & finite
    probs = pd.Series(np.nan, index=df.index)
    probs.loc[score] = model.predict_proba(scaler.transform(df.loc[score, features].to_numpy()))[
        :, 1
    ]
    estimates = probs.loc[valid].to_numpy()
    labels_table = []
    for part, mask, eligible in [("Apprentissage", before, train), ("Validation", ~before, valid)]:
        labels_table.append(
            {
                "Période": part,
                "Campagnes": df.loc[mask, "id"].nunique(),
                "Événements confirmés": int(df.loc[mask, "event"].eq(1).sum()),
                "Horizons inconnus": int((mask & labels.isna()).sum()),
                "Entrées manquantes": int((mask & labels.notna() & ~finite).sum()),
                "Fenêtres": int(eligible.sum()),
                "Taux positif": labels.loc[eligible].mean(),
            }
        )
    bins = pd.cut(
        estimates,
        [0, 0.1, 0.2, 0.5, 0.8, 1],
        include_lowest=True,
        labels=["0–10 %", "10–20 %", "20–50 %", "50–80 %", "80–100 %"],
    )
    calibration = pd.DataFrame({"Classe": bins, "Estimé": estimates, "Observé": actual})
    cal = calibration.groupby("Classe", observed=True).agg(
        Fenêtres=("Observé", "size"), Probabilité=("Estimé", "mean"), Fréquence=("Observé", "mean")
    )
    val = df.loc[~before].copy()
    val["alarm"] = probs.loc[val.index].ge(spec.threshold).astype(float).where(finite)
    report = TrialReport(
        spec,
        {
            "Fenêtres par période": pd.DataFrame(labels_table),
            "Prévisions en validation": pd.DataFrame(
                [
                    {"Modèle": "Logistique", **_performance(actual, estimates, spec.threshold)},
                    {
                        "Modèle": "Taux d’apprentissage",
                        **_performance(actual, np.full_like(actual, y.mean()), spec.threshold),
                    },
                ]
            ),
            "Étalonnage": cal.reset_index(),
        },
        [
            "Prévisions chronologiques par fenêtre. Les classes positives indiquent au "
            "moins un événement futur. Les fenêtres se chevauchent et restent dépendantes.",
            "Régression logistique pénalisée L2, C = 1. Les prédicteurs sont standardisés "
            "sur l’apprentissage. Le score de Brier moyen diminue avec l’erreur quadratique.",
            "Les rapports de cotes décrivent une unité supplémentaire à conditions égales. "
            "Aucune inférence classique n’est attribuée aux coefficients pénalisés.",
        ],
    )
    if min(y.sum(), len(y) - y.sum()) < 10 or len(np.unique(actual)) < 2:
        report.notes.append(
            "Classe rare ou absente. Vérifiez les événements et la "
            "stabilité sur d’autres campagnes avant toute utilisation."
        )
    try:
        episodes = _episodes(val, spec)
        report.tables.update(episodes.tables)
        report.notes.extend(episodes.notes)
    except ConfigurationError as exc:
        report.notes.append(f"Épisodes de validation non évaluables. {exc}")
    beta = model.coef_[0] / scaler.scale_
    with np.errstate(over="ignore"):
        odds = np.exp(beta)
    report.tables["Coefficients"] = pd.DataFrame(
        {
            "Variable": spec.predictors,
            "Moyenne initiale": scaler.mean_,
            "Écart-type initial": scaler.scale_,
            "Pente": beta,
            "Rapport de cotes": odds,
        }
    )
    report.notes.append(
        f"Constante dans les unités d’origine "
        f"{float(model.intercept_[0] - beta @ scaler.mean_):.8g}."
    )
    points = df.loc[valid, ["time", "id"]].rename(columns={"time": "Heure UTC", "id": "Campagne"})
    points["Probabilité"] = estimates
    points["Vérité"] = actual
    points["Prévision"] = (estimates >= spec.threshold).astype(int)
    report.tables["Prévisions détaillées"] = points
    return report
