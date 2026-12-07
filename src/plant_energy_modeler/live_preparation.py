"""Replay exploration transforms on a refreshed SQLite extraction."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import pandas as pd

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.preprocessing import PreprocessingStep, SelectionTrim, prepare_exploration


def live_preparation_reader(
    read: Callable[[], pd.DataFrame], source: pd.DataFrame, steps: Sequence[PreprocessingStep]
) -> Callable[[], pd.DataFrame]:
    """Bind manual exclusions to snapshot timestamps rather than positions in a moving window."""

    def refresh() -> pd.DataFrame:
        fresh = read()
        replay: list[PreprocessingStep] = []
        for step in steps:
            if isinstance(step, SelectionTrim) and step.active:
                positions = [row for row in step.rows if row < len(source)]
                if not positions:
                    continue
                if "Time" not in source or "Time" not in fresh:
                    raise ConfigurationError(
                        "Le rognage en surveillance nécessite la colonne Time."
                    )
                if source["Time"].duplicated().any() or fresh["Time"].duplicated().any():
                    raise ConfigurationError("Le rognage en surveillance exige des dates uniques.")
                excluded = source["Time"].iloc[positions]
                if excluded.isna().any():
                    raise ConfigurationError(
                        "Une observation rognée doit avoir une date pour la surveillance."
                    )
                rows = fresh["Time"].isin(excluded).to_numpy().nonzero()[0].tolist()
                if rows:
                    replay.append(step.model_copy(update={"rows": rows}))
            else:
                replay.append(step)
        result = prepare_exploration(fresh, replay)
        return result.frame.iloc[result.rows].reset_index(drop=True)

    return refresh
