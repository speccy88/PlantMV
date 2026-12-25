# ruff: noqa: RUF001
"""Reproduce three studies from the 2025 hourly and daily files, entirely locally."""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from plant_energy_modeler.association import review_pair, sensor_coverage
from plant_energy_modeler.exercise_pca import fit_exercise_pca
from plant_energy_modeler.trial_analysis import TrialRecipe, compare_campaigns

COLUMNS = ["Q", "QS", "V", "D", "Y"]


def _read(archive: ZipFile, ending: str) -> pd.DataFrame:
    matches = [p for p in archive.namelist() if p.split("/")[-1] == ending]
    if len(matches) != 1:
        raise ValueError(f"Il faut un fichier unique nommé {ending}.")
    with archive.open(matches[0]) as stream:
        return pd.read_csv(stream)


def selected(frame: pd.DataFrame) -> pd.Series:
    values = frame["retenu_reference_2025"].astype("string").str.lower()
    if values.isna().any() or not values.isin(["true", "false", "1", "0"]).all():
        raise ValueError("Indicateur d’admissibilité absent ou ambigu.")
    return values.isin(["true", "1"])


def paired_phases(hourly: pd.DataFrame) -> pd.DataFrame:
    """Keep hours 1, 2, 7 and 8 of eligible runs beginning at an observed grade change."""
    df = hourly.copy()
    df["t"] = pd.to_datetime(df.timestamp_utc, utc=True)
    df = df.sort_values("t").reset_index(drop=True)
    if not df.t.is_unique or df.t.isna().any() or not df.duree_h.eq(1).all():
        raise ValueError("Vérifiez les doublons, le temps UTC et la durée des intervalles.")
    grade = df.grade_retenu
    continuous = df.t.diff().eq(pd.Timedelta(1, unit="h"))
    start = continuous & grade.notna() & grade.shift().notna() & grade.ne(grade.shift())
    series = (~continuous | grade.ne(grade.shift())).cumsum()
    rank = df.groupby(series).cumcount()
    valid = selected(df) & np.isfinite(df.site_mw)
    eligible = start.groupby(series).transform("any")
    eligible &= (valid & rank.lt(8)).groupby(series).transform("sum").eq(8)
    extract = pd.DataFrame(
        {
            "period_start_utc": df.t,
            "campagne": series,
            "phase": rank.ge(6).astype(int),
            "site_mw": df.site_mw,
        }
    )
    return extract.loc[eligible & rank.isin([0, 1, 6, 7])]


def reference_tables(path: Path) -> dict[str, pd.DataFrame]:
    """Read the source archive in place and compute the six tables for both languages."""
    with ZipFile(path) as archive:
        daily = _read(archive, "reference_2025_quotidienne.csv")
        hourly = _read(archive, "reference_2025_horaire.csv")
    daily = daily.loc[selected(daily), ["date_locale", *COLUMNS]].sort_values("date_locale")
    days = pd.to_datetime(daily.date_locale, format="%Y-%m-%d", errors="raise")
    if not days.is_unique or not days.dt.year.eq(2025).all():
        raise ValueError("La référence doit contenir des jours uniques de 2025.")
    reference = days.lt("2025-10-01")
    train = daily.loc[reference]
    later = daily.loc[~reference]
    if train.empty or later.empty:
        raise ValueError("Les deux périodes sont nécessaires.")
    pairs = []
    for label, cohort in [("Entraînement", train), ("Validation", later), ("Ensemble", daily)]:
        review = review_pair(cohort, "D", "Y", ["Q", "V"])
        pairs.append(
            {
                "Période": label,
                "N": review.common_rows,
                "Pearson": review.raw_pearson,
                "Spearman": review.raw_spearman,
                "Partiel Q et V": review.partial_pearson,
            }
        )
    pca = fit_exercise_pca(train, COLUMNS, 2)
    later.attrs["plantmv_units"] = {
        "Q": "t/j",
        "QS": "t/j normalisé",
        "V": "m/min",
        "D": "t/j",
        "Y": "MWh/j",
    }
    coverage = sensor_coverage(pca, 2, later)
    phases = paired_phases(hourly)
    trial = compare_campaigns(
        phases,
        TrialRecipe(
            campaign="campagne",
            condition="phase",
            outcome="site_mw",
            unit="MW",
            levels=("0", "1"),
            design="paired",
            aggregation="mean",
        ),
    )
    source = hourly[["timestamp_utc", "interval_end_utc", "site_mw", "Q", "QS", "V", "D"]].copy()
    source["retenu_reference_2025"] = selected(hourly).astype(int)
    return {
        "horaire": source,
        "jours": daily,
        "phases_grade": phases,
        "correlations": pd.DataFrame(pairs),
        "couverture": coverage,
        "contrastes": trial.tables["Contrastes"],
    }


def write_tables(directory: Path, tables: dict[str, pd.DataFrame]) -> None:
    """Write only to a new private directory outside the source checkout."""
    if directory.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Choose a private directory outside the repository.")
    directory.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        table.to_csv(directory / (name + ".csv"), index=False, encoding="utf-8-sig")


def run(path: Path, directory: Path) -> None:
    write_tables(directory, reference_tables(path))
    print("Étude locale terminée. Gardez les six fichiers dans votre espace privé.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Étude locale de la référence 2025.")
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    run(args.archive, args.destination)
