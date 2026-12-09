"""A view of events is read from a copy (local_events.py): an empty parquet file among a view's files once made DuckDB
estimate the whole view at zero rows and build every join from all of its events (2026-12-08: the ped health ran for
hours).  The checks now read a table, whatever the files hold, with the same answers."""
import os
import tempfile

import duckdb
import pandas as pd
import pytest
import synth
from pandas.testing import assert_frame_equal

from atspm_detector import findings as F
from atspm_detector.local_events import is_table, local_events

START, END = pd.Timestamp("2026-10-05"), pd.Timestamp("2026-10-07")


@pytest.fixture
def con(tmp_path):
    c = duckdb.connect()
    c.execute(f"SET temp_directory = '{(tmp_path / 'tmp').as_posix()}'")
    yield c
    c.close()


def _files(tmp_path, ev):
    """the events as parquet files, the first of them empty (hours the download held nothing for)."""
    paths = [tmp_path / f"part_{i}.parquet" for i in range(3)]
    half = len(ev) // 2
    with duckdb.connect() as c:
        c.register("ev_df", ev)
        for p, rows in zip(paths, ("LIMIT 0", f"LIMIT {half}", f"OFFSET {half}")):
            c.execute(f"COPY (SELECT * FROM ev_df {rows}) TO '{p.as_posix()}' (FORMAT parquet)")
    return ", ".join(f"'{p.as_posix()}'" for p in paths)


def _events():
    ev, det = synth.make(3, 2, seed=1)
    flash = pd.DataFrame({"DeviceId": ["S01", "S01"], "Timestamp": [START + pd.Timedelta(hours=2), START + pd.Timedelta(hours=3)],
                          "EventId": [173, 173], "Parameter": [3, 2]}).astype(ev.dtypes.to_dict())
    return pd.concat([ev, flash], ignore_index=True), det


def test_a_table_is_used_as_is(con):
    con.execute("CREATE TABLE ev AS SELECT 'S' AS DeviceId, TIMESTAMP '2026-10-05' AS Timestamp, 1 AS EventId, 2 AS Parameter")
    con.execute("CREATE TEMP TABLE tev AS SELECT * FROM ev")
    con.execute("CREATE VIEW vev AS SELECT * FROM ev")
    assert is_table(con, "ev") and is_table(con, "tev") and is_table(con, "main.ev") and is_table(con, '"ev"')
    assert not is_table(con, "vev") and not is_table(con, "(SELECT * FROM ev)") and not is_table(con, "nothing")
    with local_events(con, "ev") as t:
        assert t == "ev"


def test_a_view_is_copied_once_and_the_copy_removed(con, tmp_path):
    ev, _ = _events()
    con.execute(f"CREATE VIEW events AS SELECT * FROM read_parquet([{_files(tmp_path, ev)}])")
    with local_events(con, "events") as t:
        assert t != "events" and is_table(con, t)
        with local_events(con, t) as inner:      # the checks inside health() take the copy as it is
            assert inner == t
        assert con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] == len(ev)
        assert os.listdir(tmp_path / "tmp")
    assert not os.listdir(tmp_path / "tmp")
    assert not con.execute("SELECT count(*) FROM duckdb_databases() WHERE database_name LIKE 'lc_%'").fetchone()[0]


@pytest.mark.parametrize("workers", [1, 2])
def test_the_same_answers_from_a_view_of_files_with_an_empty_one(con, tmp_path, workers, monkeypatch):
    ev, det = _events()
    con.register("ev_df", ev)
    con.register("det_df", det)
    con.execute("CREATE TABLE ev_table AS SELECT * FROM ev_df")
    con.execute("CREATE TABLE detectors AS SELECT * FROM det_df")
    con.execute(f"CREATE VIEW ev_files AS SELECT * FROM read_parquet([{_files(tmp_path, ev)}])")
    want = F.health(con, "ev_table", "detectors", START, END, summary=True, workers=workers)
    copies, mkdtemp = [], tempfile.mkdtemp
    monkeypatch.setattr(tempfile, "mkdtemp", lambda *a, **k: copies.append(k.get("prefix")) or mkdtemp(*a, **k))
    got = F.health(con, "ev_files", "detectors", START, END, summary=True, workers=workers)
    assert copies.count("atspm_events_") == 1             # one copy for the ped and vehicle sides together
    assert len(want[0]) and len(want[1])
    for w, g in zip(want, got):
        assert_frame_equal(w, g)
