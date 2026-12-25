"""Numerical parity and local storage checks for the English examples."""

from pathlib import Path

import pandas as pd
import pytest

from examples import essais_procede, local_reference, process_trials, reference_locale


def test_training_data_changes_only_display_names() -> None:
    legacy = essais_procede.example_frame()
    current = process_trials.example_frame()
    assert current.columns.tolist() == [
        "period_start_utc",
        "campaign",
        "configuration",
        "grade",
        "load",
        "kwh_t",
        "vibration",
        "alarm",
        "event_onset",
    ]
    assert current.shape == (1536, 9)
    assert current["campaign"].nunique() == 64
    pd.testing.assert_frame_equal(
        current.set_axis(legacy.columns, axis=1), legacy, check_exact=True
    )


def test_local_example_preserves_raw_values_and_missing_data(tmp_path: Path) -> None:
    source = pd.DataFrame({"campagne": [2, 3], "phase": [0, 1], "site_mw": [1.25, None]})
    expected = source.copy()
    tables = local_reference.english_tables({"phases_grade": source})
    translated = tables["grade_phases"]
    assert translated.columns.tolist() == ["campaign", "phase", "site_mw"]
    pd.testing.assert_frame_equal(source, expected, check_exact=True)
    pd.testing.assert_frame_equal(translated.set_axis(source.columns, axis=1), source)
    destination = tmp_path / "study"
    reference_locale.write_tables(destination, tables)
    pd.testing.assert_frame_equal(pd.read_csv(destination / "grade_phases.csv"), translated)
    with pytest.raises(FileExistsError):
        reference_locale.write_tables(destination, tables)
    with pytest.raises(ValueError, match="outside the repository"):
        reference_locale.write_tables(Path(__file__).parent / "study", tables)
