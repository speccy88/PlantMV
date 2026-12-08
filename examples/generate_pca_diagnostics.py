"""Génère les mesures et les scénarios connus de l'exercice de diagnostic ACP."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def diagnostic_observations(
    *, measures: int = 6, with_time: bool = True, constant: bool = False
) -> pd.DataFrame:
    """Return a repeatable training, calibration, validation and investigation series."""
    if measures < 4:
        raise ValueError("Utilisez au moins quatre mesures.")
    rng = np.random.default_rng(8132)
    blocks = (
        ("Apprentissage", "Référence", 160),
        ("Calibration", "Référence", 96),
        ("Validation", "Référence", 96),
        ("Analyse", "Déplacement positif", 16),
        ("Analyse", "Déplacement négatif", 16),
        ("Analyse", "Rupture des relations", 16),
        ("Analyse", "Déplacement et rupture", 16),
        ("Analyse", "Dérive progressive", 24),
        ("Analyse", "Régime représenté", 16),
        ("Analyse", "Perturbation temporaire", 16),
        ("Analyse", "Mesure biaisée", 16),
        ("Analyse", "Mesure bloquée", 16),
        ("Analyse", "Retour au centre", 16),
    )
    slope = np.resize([1.1, 0.9, -0.7, 1.8, 2.2, -1.6], measures)
    offset = np.resize([10, 25, 5, -30, 12, 17], measures)
    names = [f"X{j + 1:02}" for j in range(measures)]
    parts = []
    for scope, scenario, count in blocks:
        # Two ordinary conditions, both represented in the fitted population.
        latent = rng.choice([-1.0, 1.0], count) + rng.normal(0, 0.22, count)
        noise = rng.normal(0, 0.04, (count, measures))
        if scenario in {"Déplacement positif", "Déplacement et rupture"}:
            latent[:] = 5
            noise[:] = 0
        elif scenario == "Déplacement négatif":
            latent[:] = -5
            noise[:] = 0
        elif scenario in {"Rupture des relations", "Retour au centre"}:
            latent[:] = 0
            noise[:] = 0
        elif scenario == "Régime représenté":
            latent = 1 + rng.normal(0, 0.10, count)
        standardized_pattern = latent[:, None] + noise
        if scenario in {"Rupture des relations", "Déplacement et rupture"}:
            # Equal and opposite discrepancies leave the common direction nearly unchanged.
            standardized_pattern[:, 0] += 2.5
            standardized_pattern[:, 1] -= 2.5
        elif scenario == "Dérive progressive":
            standardized_pattern[:, 2] += np.linspace(0, 2, count)
        elif scenario == "Perturbation temporaire":
            standardized_pattern[5:10, 0] += 3
        elif scenario == "Mesure biaisée":
            standardized_pattern[:, 0] += 1.5
        elif scenario == "Mesure bloquée":
            standardized_pattern[:, 1] = 0.3
        values = pd.DataFrame(offset + slope * standardized_pattern, columns=names)
        values.insert(0, "Scénario", scenario)
        values.insert(0, "Ensemble", scope)
        parts.append(values)
    frame = pd.concat(parts, ignore_index=True)
    frame.insert(0, "Campagne", np.where(np.arange(len(frame)) < 400, "Lot A", "Lot B"))
    if with_time:
        minutes = np.cumsum(np.resize([5, 5, 4, 6], len(frame))) - 5
        minutes[412:] += 90
        frame.insert(0, "Horodatage", pd.Timestamp("2025-01-06") + pd.to_timedelta(minutes, "min"))
    # An invalid observation within an otherwise continuous drift must interrupt an episode.
    drift = frame.index[frame["Scénario"] == "Dérive progressive"]
    frame.loc[drift[len(drift) // 2], "X03"] = np.nan
    if constant:
        frame["Constante"] = 3.0
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sortie", type=Path, help="Chemin du fichier CSV à créer")
    parser.add_argument("--variables", type=int, default=6, help="Nombre de mesures")
    parser.add_argument("--sans-temps", action="store_true", help="Omettre l'horodatage")
    parser.add_argument("--constante", action="store_true", help="Ajouter une mesure constante")
    args = parser.parse_args()
    diagnostic_observations(
        measures=args.variables, with_time=not args.sans_temps, constant=args.constante
    ).to_csv(args.sortie, index=False, float_format="%.9f")
