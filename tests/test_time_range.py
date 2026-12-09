"""Precision, endpoint and reduction checks for the interactive time overview."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from worksheet_navigation import open_view

from plant_energy_modeler.time_range import brush_window, overview_bins
from plant_energy_modeler.timeseries import prepare_observed_series


def test_time_buckets_preserve_short_peaks_and_gaps_without_changing_the_source() -> None:
    times = pd.date_range("2025-02-01", periods=1001, freq="s")
    values = pd.Series(0.0, index=times)
    values.iloc[199] = 400
    values.iloc[195] = -250
    values.iloc[300:500] = np.nan
    before = values.copy()
    buckets = overview_bins(values, times[0], times[-1], limit=10)
    assert len(buckets) == 10
    assert buckets[1][1:] == [-250, 400, 1.5]
    assert all(item[1:] == [None, None, None] for item in buckets[3:5])
    assert all(0 <= item[0] <= 1 for item in buckets)
    pd.testing.assert_series_equal(values, before)
    with pytest.raises(ValueError):
        overview_bins(values, times[0], times[-1], limit=0)


def test_subsecond_intervals_duplicate_rows_and_aware_source_dates() -> None:
    raw = pd.DataFrame(
        {
            "Time": [
                "2025-05-01T16:12:00.125-04:00",
                "2025-05-01T16:12:00.125-04:00",
                "2025-05-01T16:12:00.625-04:00",
            ],
            "X": [3, 4, 8],
        }
    )
    series = prepare_observed_series(raw, "Time")
    assert series.utc
    first, last = series.data.index.min(), series.data.index.max()
    assert first.hour == 20 and first.microsecond == 125000
    assert brush_window({"scope": "X", "start": 0, "end": 1}, "X", first, last) == (first, last)
    bounds = brush_window({"scope": "X", "start": 0.0, "end": 0.5}, "X", first, last)
    assert bounds is not None and bounds[1] == first + timedelta(milliseconds=250)
    assert series.between(*bounds)[1].tolist() == [0, 1]
    same = series.data["X"].iloc[:2]
    assert overview_bins(same, first, first) == [[0.0, 3.0, 3.0, 3.0], [0.0, 4.0, 4.0, 4.0]]
    assert brush_window({"scope": "X", "start": 0.2, "end": 0.9}, "X", first, first) == (
        first,
        first,
    )


@pytest.mark.parametrize(
    "event",
    [
        None,
        {},
        {"scope": "old", "start": 0, "end": 1},
        {"scope": "X", "start": 1, "end": 0.5},
        {"scope": "X", "start": 0, "end": float("nan")},
        {"scope": "X", "start": 0, "end": True},
        {"scope": "X", "start": -1, "end": 1},
        {"scope": "X", "start": 0, "end": 2},
    ],
)
def test_stale_or_invalid_brush_events_are_ignored(event) -> None:
    first = datetime(2020, 5, 1)
    assert brush_window(event, "X", first, first + timedelta(days=1)) is None


def test_temporary_empty_calendar_preserves_selected_window(tmp_path, monkeypatch) -> None:
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    from plant_energy_modeler.workbench import save_source_snapshot

    frame = pd.DataFrame({"Time": pd.date_range("2026-01-01", periods=5, freq="h"), "A": range(5)})
    save_source_snapshot(tmp_path, "mesures.csv", frame.to_csv(index=False).encode())
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=30).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    open_view(app, "Séries temporelles")

    def date(label):
        return next(widget for widget in app.datetime_input if widget.label == label)

    start, end = datetime(2026, 1, 1, 1), datetime(2026, 1, 1, 3)
    date("Début").set_value(start).run()
    date("Fin").set_value(end).run()
    date("Début").set_value(None).run()
    date("Fin").set_value(None).run()
    assert date("Début").value == start and date("Fin").value == end
    assert app.get("plotly_chart") and not app.exception and not app.error
