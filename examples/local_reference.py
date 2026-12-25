# ruff: noqa: RUF001
"""Run the private reference study with English table names and display labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

if __package__:
    from .reference_locale import reference_tables, write_tables
else:
    from reference_locale import reference_tables, write_tables

_NAMES = {
    "horaire": "hourly",
    "jours": "daily",
    "phases_grade": "grade_phases",
    "correlations": "correlations",
    "couverture": "coverage",
    "contrastes": "contrasts",
}
_COLUMNS = {
    "date_locale": "local_date",
    "retenu_reference_2025": "eligible",
    "campagne": "campaign",
    "Période": "Period",
    "Partiel Q et V": "Partial controlling for Q and V",
    "Variance représentée (%)": "Represented variance (%)",
    "Unité": "Unit",
    "RMSE masquée": "Masked RMSE",
    "Biais mesuré − estimé": "Bias (measured minus estimated)",
    "Paires": "Pairs",
    "Indéterminées": "Indeterminate",
    "Référence": "Reference",
    "Écart moyen": "Mean difference",
    "IC 95 % bas": "Lower 95% CI",
    "IC 95 % haut": "Upper 95% CI",
    "p Holm": "Holm-adjusted p",
}
_LABELS = {
    "Period": {"Entraînement": "Training", "Ensemble": "Combined"},
    "Unit": {"t/j": "t/day", "t/j normalisé": "normalised t/day", "MWh/j": "MWh/day"},
    "Test": {"t apparié": "Paired t-test"},
}


def english_tables(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Localise only display labels. Keep every value, timestamp and row in source order."""
    return {
        _NAMES[name]: table.rename(columns=_COLUMNS).replace(_LABELS)
        for name, table in tables.items()
    }


def run(path: Path, directory: Path) -> None:
    write_tables(directory, english_tables(reference_tables(path)))
    print("Six tables saved. Keep them in private storage.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the local 2025 reference study.")
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    run(args.archive, args.destination)
