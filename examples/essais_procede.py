"""Generate the original French edition of the process trials CSV."""

from pathlib import Path

import pandas as pd

if __package__:
    from .process_trials import example_frame as training_frame
else:
    from process_trials import example_frame as training_frame


def example_frame() -> pd.DataFrame:
    """Retain the names used by existing French projects and saved analyses."""
    return training_frame().rename(
        columns={
            "campaign": "campagne",
            "load": "charge",
            "alarm": "alarme",
            "event_onset": "panne",
        }
    )


if __name__ == "__main__":
    example_frame().to_csv(Path("essais_procede.csv"), index=False)
