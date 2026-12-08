# ruff: noqa: RUF001
"""Descriptive comparisons, historical matching and clustering of retained PCA scores."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.neighbors import KDTree

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.pca_episodes import observation_segments


def _numbers(frame: pd.DataFrame, variables: Sequence[str]) -> pd.DataFrame:
    return (
        frame[list(variables)]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )


def group_profile(
    frame: pd.DataFrame,
    examined: pd.Index,
    comparison: pd.Index,
    reference: pd.Index,
    variables: Sequence[str],
    ratio_variables: Sequence[str] = (),
) -> pd.DataFrame:
    """One finite-value sample per variable and cohort. Positive differences mean A > B."""
    values = _numbers(frame, variables)
    a, b = values.loc[examined.unique()], values.loc[comparison.unique()]
    summary = pd.DataFrame(index=values.columns)
    for tag, data in (("A", a), ("B", b)):
        for name, series in (
            ("n", data.count()),
            ("Moyenne", data.mean()),
            ("Médiane", data.median()),
            ("Écart-type", data.std()),
            ("Q1", data.quantile(0.25)),
            ("Q3", data.quantile(0.75)),
        ):
            summary[f"{name} {tag}"] = series
    delta = a.mean() - b.mean()
    summary["Différence A − B"] = delta
    summary["Différence absolue"] = delta.abs()
    summary["Différence relative (%)"] = (100 * delta / b.mean().where(b.mean().ne(0))).where(
        summary.index.isin(ratio_variables)
    )
    ref_std = values.loc[reference.unique()].std()
    summary["Différence / écart-type de référence"] = delta / ref_std.where(ref_std.gt(0))
    pooled = np.sqrt(
        ((a.count() - 1) * a.var() + (b.count() - 1) * b.var())
        / (a.count() + b.count() - 2).where(a.count() + b.count() > 2)
    )
    # Cohen's independent-sample d is not reported for overlapping finite samples.
    overlap = values.loc[examined.intersection(comparison)].count()
    summary["d de Cohen"] = (delta / pooled.where(pooled.gt(0))).where(
        a.count().ge(2) & b.count().ge(2) & overlap.eq(0)
    )
    return summary.rename_axis("Variable")


def historical_neighbors(
    frame: pd.DataFrame,
    examined: pd.Index,
    history: pd.Index,
    controls: Sequence[str],
    *,
    categories: Sequence[str],
    tolerances: Mapping[str, float],
    k: int,
    time: pd.Series | None = None,
) -> pd.DataFrame:
    """Match on exact categories, raw-unit tolerance and standardized Euclidean distance.

    Scaling uses the admissible historical pool only. If dated, both scaling and matching
    exclude records contemporaneous with or later than the earliest examined observation.
    """
    if k < 1 or not controls or set(controls) & set(categories):
        raise ConfigurationError("Choisissez des critères numériques distincts des catégories.")
    if set(tolerances) - set(controls) or any(
        not np.isfinite(x) or x < 0 for x in tolerances.values()
    ):
        raise ConfigurationError("Les tolérances doivent être finies et positives ou nulles.")
    query = examined.unique()
    pool = history.unique().difference(query, sort=False)
    if time is not None:
        cutoff = time.reindex(query).min()
        pool = pool[time.reindex(pool).lt(cutoff).to_numpy()]
        query = query[time.reindex(query).notna().to_numpy()]
    values = _numbers(frame, controls)
    valid = values.notna().all(axis=1) & frame[list(categories)].notna().all(axis=1)
    pool = pool[valid.loc[pool].to_numpy()]
    result_cols = ["Observation examinée", "Voisin historique", "Distance", "Rang"]
    if pool.empty:
        return pd.DataFrame(columns=result_cols)
    reference = values.loc[pool]
    scale = reference.std().to_numpy(dtype=float)
    varying = np.isfinite(scale) & (scale > 0)
    tol = np.array([tolerances.get(c, np.inf) for c in controls])
    rows: list[tuple[int, int, float, int]] = []
    hist = reference.to_numpy(dtype=float)
    conditions = frame.loc[pool, list(categories)]
    for row in query[valid.loc[query].to_numpy()]:
        delta = np.abs(hist - values.loc[row].to_numpy(dtype=float))
        # A historical constant is comparable only when the query has that same value.
        eligible = (delta <= tol).all(axis=1) & (delta[:, ~varying] == 0).all(axis=1)
        if categories:
            eligible &= conditions.eq(frame.loc[row, list(categories)]).all(axis=1).to_numpy()
        positions = np.flatnonzero(eligible)
        distances = np.linalg.norm(delta[positions][:, varying] / scale[varying], axis=1)
        nearest = np.argsort(distances, kind="stable")[:k]
        rows.extend(
            (row, pool[positions[i]], distances[i], rank) for rank, i in enumerate(nearest, 1)
        )
    return pd.DataFrame(rows, columns=result_cols)


def classify_scores(
    scores: pd.DataFrame,
    method: str,
    *,
    count: int = 3,
    radius: float = 0.5,
    min_samples: int = 5,
) -> pd.Series:
    """Cluster in the retained score coordinates, keeping their explained-variance weighting."""
    n = len(scores)
    if n < 2 or scores.shape[1] < 1 or not np.isfinite(scores).all().all():
        raise ConfigurationError("La classification exige au moins deux observations complètes.")
    if method in {"K-means", "Hiérarchique (Ward)"}:
        if not 2 <= count <= len(scores.drop_duplicates()):
            raise ConfigurationError("Le nombre de classes dépasse le nombre de scores distincts.")
        if method == "K-means":
            estimator = KMeans(n_clusters=count, n_init=10, random_state=42)
        else:
            if n > 5000:
                raise ConfigurationError(
                    "Ward nécessite une matrice de distances quadratique. Choisissez un groupe "
                    "d’au plus 5 000 observations pour cette méthode."
                )
            estimator = AgglomerativeClustering(n_clusters=count, linkage="ward")
    elif method == "DBSCAN":
        if not np.isfinite(radius) or radius <= 0 or not 1 <= min_samples <= n:
            raise ConfigurationError("Vérifiez le rayon et l’effectif minimal DBSCAN.")
        neighbors = KDTree(scores).query_radius(scores, r=radius, count_only=True)
        if np.sum(neighbors) > 15_000_000:
            raise ConfigurationError("Le voisinage DBSCAN est trop dense. Réduisez le rayon.")
        estimator = DBSCAN(eps=radius, min_samples=min_samples)
    else:
        raise ConfigurationError("Méthode de classification inconnue.")
    labels = estimator.fit_predict(scores)
    # Stable labels follow first occurrence in source order. Keep the DBSCAN noise designation.
    mapping = {v: i for i, v in enumerate(pd.unique(labels[labels >= 0]), 1)}
    return pd.Series(
        [f"Classe {mapping[v]}" if v >= 0 else "Hors classe" for v in labels],
        index=scores.index,
        name="Classe",
    )


def class_transitions(
    labels: pd.Series,
    time: pd.Series,
    *,
    campaign: pd.Series | None = None,
    max_gap_minutes: float | None = None,
) -> pd.DataFrame:
    """Observed transitions between adjacent classified rows in an uninterrupted campaign."""
    classes = labels.reindex(time.index)
    segments = observation_segments(time, classes.notna(), campaign, max_gap_minutes)
    changed = (
        segments.ge(0)
        & segments.eq(segments.shift())
        & time.diff().gt(pd.Timedelta(0))
        & classes.ne(classes.shift())
    )
    return pd.DataFrame(
        {
            "Horodatage": time,
            "Classe précédente": classes.shift(),
            "Classe": classes,
        }
    ).loc[changed]
