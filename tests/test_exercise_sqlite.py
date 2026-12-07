import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.errors import IngestionError
from plant_energy_modeler.exercise_sqlite import (
    HistorianMapping,
    HistorianQuery,
    historian_catalog,
    historian_live_loader,
    historian_tables,
    read_historian,
    save_historian_extract,
)


@pytest.fixture
def query(tmp_path: Path) -> HistorianQuery:
    path = tmp_path / "simulation #1.db"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE VAR_Description (ID, VariableName, Description, Tag, Units)")
        db.executemany(
            "INSERT INTO VAR_Description VALUES (?, ?, ?, ?, ?)",
            [(1, "Débit", "Entrée", "FI", "m³/h"), (2, "Oxygène", None, None, "%")],
        )
        db.execute("CREATE TABLE Data (VariableID, DateTimeValue, ValueData, BC_DateTime)")
        db.executemany(
            "INSERT INTO Data VALUES (?,?,?,?)",
            [
                (k, f"2026-11-25 11:{t}", v, f"2026-11-25 09:{t}")
                for k, t, v in [
                    (1, "00:00", 0),
                    (1, "00:10", 10),
                    (1, "00:20", 20),
                    (2, "00:30", 0.7),
                    (1, "01:55", None),
                    (2, "03:00", 1.1),
                ]
            ],
        )
    return HistorianQuery(
        database=path,
        variables=["Oxygène", "Débit"],
        start=datetime(2026, 11, 25, 11),
        end=datetime(2026, 11, 25, 11, 3),
    )


def test_metadata_and_native_alignment(query: HistorianQuery) -> None:
    assert list(historian_tables(query.database)) == ["Data", "VAR_Description"]
    c = historian_catalog(query.database, query.mapping)
    assert c.first == query.start
    assert c.last == query.end
    assert c.variables.loc["Débit", "Tag"] == "FI"
    frame = read_historian(query.model_copy(update={"method": "native"}))
    assert frame.columns.to_list() == ["Time", "Oxygène", "Débit"]
    assert frame.Time.is_unique and frame.Time.is_monotonic_increasing
    assert len(frame) == 6 and frame["Oxygène"].count() == 2
    assert frame.attrs["plantmv_units"] == {"Oxygène": "%", "Débit": "m³/h"}


def test_nearest_and_mean_do_not_bridge_gaps(query: HistorianQuery) -> None:
    before = read_historian(query)
    assert before["Débit"].iloc[:2].to_list() == [0.0, 20.0]
    assert before["Débit"].iloc[2:].isna().all()
    assert pd.isna(before["Oxygène"].iloc[0])
    assert before["Oxygène"].iloc[1] == 0.7
    after = read_historian(query.model_copy(update={"position": "after"}))
    assert after["Débit"].iloc[0] == 0.0
    assert after["Oxygène"].iloc[0] == 0.7
    means = read_historian(query.model_copy(update={"method": "mean"}))
    assert means["Débit"].iloc[1] == 15
    assert means["Oxygène"].iloc[3] == 1.1


def test_configurable_tables_timestamp_and_validation(query: HistorianQuery) -> None:
    with closing(sqlite3.connect(query.database)) as db, db:
        db.execute('ALTER TABLE "Data" RENAME TO "Mesures du site"')
    mapping = query.mapping.model_copy(
        update={"data_table": "Mesures du site", "timestamp": "BC_DateTime"}
    )
    catalog = historian_catalog(query.database, mapping)
    assert catalog.first.hour == 9 and catalog.last.hour == 9
    with pytest.raises(IngestionError, match="période"):
        read_historian(query.model_copy(update={"mapping": mapping}))
    with pytest.raises(IngestionError, match="champs"):
        historian_catalog(query.database, HistorianMapping(value="Absent"))
    missing = query.database.parent / "absente.db"
    with pytest.raises(IngestionError):
        historian_tables(missing)
    assert not missing.exists()


def test_snapshot_and_rolling_database_updates(query: HistorianQuery, tmp_path: Path) -> None:
    source, original = save_historian_extract(tmp_path, query)
    assert save_historian_extract(tmp_path, query)[0] == source
    pd.testing.assert_frame_equal(original, pd.read_parquet(source))
    assert pd.read_parquet(source).attrs == original.attrs
    load = historian_live_loader(tmp_path, source)
    assert load is not None
    pd.testing.assert_frame_equal(load(), original)
    with closing(sqlite3.connect(query.database)) as db, db:
        db.execute("INSERT INTO Data VALUES (1,'2026-11-25 11:03:03',42,NULL)")
    pd.testing.assert_frame_equal(load(), original)
    with closing(sqlite3.connect(query.database)) as db, db:
        db.execute("INSERT INTO Data VALUES (1,'2026-11-25 11:05:00',60,NULL)")
    refreshed = load()
    assert refreshed.Time.iloc[0].minute == 2
    assert refreshed.iloc[-1]["Débit"] == 60
    pd.testing.assert_frame_equal(original, pd.read_parquet(source))
    assert historian_live_loader(tmp_path, tmp_path / "autre.parquet") is None


def test_streamlit_can_test_and_import(
    query: HistorianQuery, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    app = AppTest.from_string(
        f"from pathlib import Path\nfrom sqlite_view import render_sqlite_import\n"
        f"import streamlit as st\np=render_sqlite_import(Path({str(tmp_path)!r}), expanded=True)\n"
        "if p: st.success(str(p))"
    ).run()
    app.text_input[0].set_value(str(query.database))
    next(b for b in app.button if b.label == "Tester la connexion SQLite").click().run()
    assert not app.exception and not app.error
    assert app.multiselect[0].value == ["Débit", "Oxygène"]
    next(b for b in app.button if b.label == "Importer les mesures SQLite").click().run()
    assert not app.exception and not app.error
    assert len(list((tmp_path / "source").glob("*.parquet"))) == 1
