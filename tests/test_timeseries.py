from datetime import datetime

import pandas as pd
import pytest

from plant_energy_modeler.errors import TimeNormalizationError
from plant_energy_modeler.timeseries import prepare_observed_series


def test_time_series_keeps_each_measurement_and_orders_duplicate_timestamps() -> None:
    frame = pd.DataFrame(
        {
            "Time": ["2015-06-01 00:20", "invalide", "2015-06-01 00:10", "2015-06-01 00:10"],
            "vapeur": [4, 100, None, 2],
            "air": [None, 200, 7, 8],
            "équipe": ["A", "B", "A", "B"],
        }
    )
    series = prepare_observed_series(frame, "Time")
    assert series.invalid_timestamps == 1
    assert not series.utc
    assert series.numeric_columns == ("vapeur", "air")
    window, rows = series.between(datetime(2015, 6, 1, 0, 10), datetime(2015, 6, 1, 0, 10))
    assert rows.tolist() == [2, 3]
    assert window["air"].tolist() == [7, 8]
    assert pd.isna(window["vapeur"].iloc[0])
    assert window["vapeur"].iloc[1] == 2
    assert window["équipe"].tolist() == ["A", "B"]
    assert series.availability().loc["vapeur", "Observations"] == 2
    assert series.availability().loc["air", "Dernier relevé"] == pd.Timestamp("2015-06-01 00:10")


def test_time_series_displays_dates_with_offsets_in_utc() -> None:
    frame = pd.DataFrame(
        {"date": ["2026-07-01T09:00:00-04:00", "2026-07-01T13:30:00Z"], "x": [2, 3]}
    )
    series = prepare_observed_series(frame, "date")
    assert series.utc
    assert series.data.index.tolist() == [
        pd.Timestamp("2026-07-01 13:00"),
        pd.Timestamp("2026-07-01 13:30"),
    ]

    frame.loc[1, "date"] = "2026-07-01T13:30:00"
    with pytest.raises(TimeNormalizationError, match="mixes aware and naive"):
        prepare_observed_series(frame, "date")
