"""Raw observation series for time-based exploration."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.timebase import display_timestamps


@dataclass(frozen=True)
class ObservedSeries:
    data: pd.DataFrame
    rows: pd.Index
    numeric_columns: tuple[str, ...]
    invalid_timestamps: int
    utc: bool

    def between(self, start: datetime, end: datetime) -> tuple[pd.DataFrame, pd.Index]:
        """Select an inclusive time window without changing the measurements."""

        in_window = (self.data.index >= start) & (self.data.index <= end)
        return self.data.loc[in_window], self.rows[in_window]

    def availability(self) -> pd.DataFrame:
        numeric = self.data.loc[:, list(self.numeric_columns)]
        return pd.DataFrame(
            {
                "Observations": numeric.count(),
                "Premier relevé": numeric.apply(lambda column: column.first_valid_index()),
                "Dernier relevé": numeric.apply(lambda column: column.last_valid_index()),
            }
        ).rename_axis("Variable")


def prepare_observed_series(frame: pd.DataFrame, time_column: str) -> ObservedSeries:
    """Sort measurements chronologically and keep each variable's missing cells."""

    times, utc = display_timestamps(frame[time_column])
    valid = ~times.isna()
    if not valid.any():
        raise ConfigurationError(f"Aucun horodatage lisible dans la colonne {time_column!r}.")

    order = times[valid].argsort(kind="stable")
    row_positions = np.flatnonzero(valid)[order]
    observed = frame.iloc[row_positions].drop(columns=time_column)
    observed.index = times[valid][order]
    columns = observed.select_dtypes(include="number").columns.tolist()
    observed[columns] = observed[columns].replace([np.inf, -np.inf], np.nan)
    return ObservedSeries(
        observed, pd.Index(row_positions), tuple(columns), int((~valid).sum()), utc
    )
