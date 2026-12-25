"""Générer des campagnes fictives et des événements étiquetés toutes les 15 minutes."""

from pathlib import Path

import numpy as np
import pandas as pd


def example_frame() -> pd.DataFrame:
    """Generate 64 independent campaigns of 24 samples, with no plant source data."""
    rng = np.random.default_rng(5241)
    i = np.repeat(np.arange(64), 24)
    n = len(i)
    trial = i % 2
    grade = (i // 2) % 2
    load = 50 + (i // 4) % 8
    energy = (
        1550
        + 30 * grade
        - 3 * (load - 50)
        + trial * (25 * grade - 20)
        + np.repeat(rng.normal(0, 4, 64), 24)
        + rng.normal(0, 2, n)
    )
    vibration = rng.normal(2, 0.5, n)
    alarm = (vibration > 2.6).astype(int)
    event = np.zeros(n, dtype=int)
    event[1:] = rng.random(n - 1) < 1 / (1 + np.exp(3.8 - 2.8 * (vibration[:-1] - 2)))
    event[::24] = 0
    return pd.DataFrame(
        {
            "period_start_utc": pd.date_range("2025-01-01", periods=n, freq="15min", tz="UTC"),
            "campagne": i + 1,
            "configuration": trial,
            "grade": grade,
            "charge": load,
            "kwh_t": energy,
            "vibration": vibration,
            "alarme": alarm,
            "panne": event,
        }
    )


if __name__ == "__main__":
    example_frame().to_csv(Path("essais_procede.csv"), index=False)
