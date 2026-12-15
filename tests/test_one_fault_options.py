"""Note 164 options (spiky_not_held, rise_not_held, night_periods): the same answers from a batch run, the one-query text and
an incremental store; rise_not_held needs drop_not_held; off renders today's SQL (test_snapshots)."""
import duckdb
import pandas as pd
import pytest

import synth
from test_incremental import DAY, connect, grid, same_outputs
from atspm_detector import health_duckdb as H
from atspm_detector import incremental as I

ON = {"spiky_not_held": True, "rise_not_held": True, "night_periods": True}


def test_options_on_batch_query_and_store_agree():
    ev, det = synth.make(3, 3, seed=7)
    T = ev.Timestamp.min().normalize() + 3 * DAY
    S = T - 3 * DAY
    con = connect(ev, det)
    b = H.health(con, "events", "detectors", start=S, end=T, periods=True, bin_origin="clock", options=ON)
    if duckdb.__version__ != "2.0.0":   # 2.0.0 plans the one-query text badly (minutes, GBs of spill); 2.0.1: 4 s, same rows
        q1, q2 = H.health_sql("events", "detectors", start=S, end=T, periods=True, bin_origin="clock", options=ON)
        same_outputs(b, (con.execute(q1).df(), con.execute(q2).df()))
    I.attach_store(con, options=ON)
    for c in grid(S, T, "360min"):
        con.execute("CREATE OR REPLACE TEMP TABLE chunk AS SELECT * FROM events WHERE Timestamp >= ? AND Timestamp < ?",
                    [c - pd.Timedelta(minutes=360), c])
        I.update(con, "chunk", "detectors", options=ON)
    same_outputs(I.judge_rows(con, "detectors", end=T, horizon_days=3, options=ON), b)


def test_rise_not_held_needs_drop_not_held():
    with pytest.raises(ValueError, match="drop_not_held"):
        H._options({"rise_not_held": True, "drop_not_held": False})
