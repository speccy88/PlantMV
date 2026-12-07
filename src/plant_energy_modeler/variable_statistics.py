"""Descriptive statistics for the individual measurements in a process analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd

from plant_energy_modeler.distribution import descriptive_statistics

STATISTIC_COLUMNS = (
    "Minimum",
    "Maximum",
    "Moyenne",
    "Écart-type",
    "Médiane",
    "Écart médian absolu",
    "Variance",
    "Mode",
    "Compte",
    "Asymétrie",
    "Aplatissement",
    "Minimum statistique",
    "Premier quartile",
    "Troisième quartile",
    "Maximum statistique",
)


def variable_statistics(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per numeric column. Exclude non-finite measurements independently."""
    records: list[dict[str, object]] = []
    for name, series in frame.select_dtypes(include="number").items():
        array = series.to_numpy(dtype=float, na_value=np.nan)
        values = pd.Series(array[np.isfinite(array)])
        row: dict[str, object] = {"Nom": name, "Compte": len(values)}
        if not values.empty:
            common = descriptive_statistics(values)
            row.update(common)
            q1, q3 = values.quantile([0.25, 0.75]).tolist()
            iqr = q3 - q1
            frequencies = values.value_counts()
            top = frequencies.iloc[0]
            unique_mode = top > 1 and (len(frequencies) == 1 or top > frequencies.iloc[1])
            sd = common["Écart-type"]
            row.update(
                {
                    "Mode": frequencies.index[0] if unique_mode else np.nan,
                    "Asymétrie": 3 * (common["Moyenne"] - common["Médiane"]) / sd
                    if sd > 0
                    else np.nan,
                    "Aplatissement": values.kurt() if len(values) >= 4 and sd > 0 else np.nan,
                    "Minimum statistique": q1 - 1.5 * iqr,
                    "Premier quartile": q1,
                    "Troisième quartile": q3,
                    "Maximum statistique": q3 + 1.5 * iqr,
                }
            )
        records.append(row)
    return pd.DataFrame.from_records(records, columns=["Nom", *STATISTIC_COLUMNS])
