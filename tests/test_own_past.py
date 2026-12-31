"""The rules of 2026-12-29: a detector against its own past (own_usual, holiday_usual, replaced, flat_nights), flash is no timing plan (flash_not_plan),
an ON from before the window (open_before, stop_open_on).  For each: the false alert goes, a real fault stays, off or without the past it is as before.
The scenes together, a signal each, go through one health() of the window, a store and live runs cut at awkward times: the same findings."""
import os
import sys

import duckdb
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from atspm_detector import health, holidays
from atspm_detector import health_duckdb as H
from atspm_detector import incremental as I
from atspm_detector import live as L

DAY, HOUR, SEC = pd.Timedelta(days=1), pd.Timedelta(hours=1), pd.Timedelta(seconds=1)
T0 = pd.Timestamp("2026-10-06")         # the window's first midnight, a Tuesday
END = T0 + 3 * DAY
DEV = "S1"
DET = pd.DataFrame({"DeviceId": DEV, "Detector": [1, 2, 3, 4, 5, 6], "phase": [2., 2., 2., 6., 6., 6.], "function": "Advance", "lanes": 1.0})
ALL_OFF = {k: False for k in ("own_usual", "holiday_usual", "replaced", "flat_nights", "flash_not_plan", "open_before")}


def per_hour(det, t, scale=1.0):
    """the vehicles of an hour: 240 by day, 60 in the evening, 24 at night"""
    return scale * (240 if 7 <= t.hour < 19 else 24 if t.hour < 5 else 60)


def ons(det, a, b, rate=per_hour):
    """evenly spread ONs of a detector, on the tenth of a second"""
    out = []
    for t in pd.date_range(a, b, freq="h", inclusive="left"):
        n = int(round(rate(det, t)))
        out += [t + pd.Timedelta(milliseconds=100 * int((k + 0.5) * 36000 / n + 3 * det)) for k in range(n)]
    return out


def log(rates=None, dets=range(1, 7), a=T0, b=END, more=()):
    """phases 2 and 6 green every minute, each detector at its rate (det, hour) -> an hour's vehicles; more: rows (time, event, parameter)"""
    rows = []
    for g in pd.date_range(a, b, freq="60s", inclusive="left"):
        rows += [(g, 1, 2), (g, 1, 6), (g + 40 * SEC, 8, 2), (g + 40 * SEC, 8, 6), (g + 44 * SEC, 10, 2), (g + 44 * SEC, 10, 6)]
    for d in dets:
        for t in ons(d, a, b, (rates or {}).get(d, per_hour)):
            rows += [(t, 82, d), (t + 0.3 * SEC, 81, d)]
    f = pd.DataFrame(rows + list(more), columns=["Timestamp", "EventId", "Parameter"]).assign(DeviceId=DEV).sort_values("Timestamp", kind="stable")
    return f[["DeviceId", "Timestamp", "EventId", "Parameter"]].astype({"EventId": "int32", "Parameter": "int32"}).reset_index(drop=True)


def past(rates=None, dets=range(1, 7), before=T0, days=28):
    """(counts, logged) of the days before the window, as a caller keeps them"""
    hours = pd.date_range(before - days * DAY, before, freq="h", inclusive="left")
    c = pd.DataFrame([(DEV, d, t, int(round((rates or {}).get(d, per_hour)(d, t)))) for d in dets for t in hours], columns=["DeviceId", "Detector", "TimeStamp", "Total"])
    return c, pd.DataFrame({"DeviceId": DEV, "TimeStamp": pd.date_range(before - days * DAY, before, freq="15min", inclusive="left")})


def connect(ev, history=None, open_ons=None, det=DET):
    con = duckdb.connect()
    con.execute("SET threads=2")
    kw = {}
    for name, f in (("events", ev), ("detectors", det), *((("counts", history[0]), ("logged", history[1])) if history else ()), *((("open_ons", open_ons),) if open_ons is not None else ())):
        con.register("x", f)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM x")
        con.unregister("x")
    if history:
        kw["history"] = ("counts", "logged")
    if open_ons is not None:
        kw["open_ons"] = "open_ons"
    return con, kw


def batch(ev, history=None, open_ons=None, end=END, det=DET, **kw):
    con, given = connect(ev, history, open_ons, det)
    return health(con, "events", "detectors", end - 3 * DAY, end, bin_origin="clock", **given, **kw)


def told(f, label, det=None):
    f = f[(f.Label == label) & (f.Confidence.isna() | (f.Confidence >= 0.5))]
    return f if det is None else f[f.Detector == det]


COLS = ["DeviceId", "DetectorType", "Detector", "Start", "End", "Label", "Confidence", "Detail"]


def same(a, b, what):
    a, b = (x[COLS].astype({"Detector": "float64", "Confidence": "float64"}).sort_values(COLS).reset_index(drop=True) for x in (a, b))
    pd.testing.assert_frame_equal(a, b, check_dtype=False, obj=what)


def live_findings(ev, det_history=None, ped_history=None, end=END, cuts=(), state="", det=DET, folder=None, keep_det=True, **kw):
    """the findings of the check at end from live runs cut at these times, each on its own connection, carrying only what a caller saves"""
    rows, dets, peds = [], [] if det_history is None else [det_history], [] if ped_history is None else [ped_history]
    edges = [ev.Timestamp.min().floor("D")] + list(cuts) + [end]
    out = None
    for a, b in zip(edges, edges[1:]):
        con = duckdb.connect()
        con.execute("SET threads=2")
        con.register("e", ev[(ev.Timestamp >= a) & (ev.Timestamp < b)])
        con.execute("CREATE TABLE raw_data AS SELECT DeviceId, Timestamp AS TimeStamp, EventId, Parameter FROM e")
        con.register("d", det)
        con.execute("CREATE TEMP TABLE dets AS SELECT * FROM d")
        r = L.live_run(con, "raw_data", "dets", state=state, history=pd.concat(rows) if rows else None, det_history=pd.concat(dets) if dets else "" if keep_det else None,
                       ped_history=pd.concat(peds) if peds else None, **({"complete_through": end} if b == end else {}), temp_dir=folder, **kw)
        state = con.execute("SELECT * FROM hl_state").df()
        for keep, t in ((rows, "hl_rows"), (peds, "hl_ped"), *([(dets, "hl_det")] if keep_det else [])):
            f = con.execute(f"SELECT * FROM {t}").df()
            if len(f):
                keep.append(f)
        assert keep_det or not con.execute("SELECT 1 FROM duckdb_tables() WHERE table_name = 'hl_det'").fetchall()
        if r.findings is not None:
            out = r.findings
        con.close()
    out = out[out.TimeStamp == end].drop(columns="TimeStamp")
    return (out, state, pd.concat(dets) if dets else None)


def as_det_history(history):
    """the past in the form of hl_det: hourly counts, and how many quarter-hours of the hour the signal logged (no Detector)"""
    c, q = history
    h = q.assign(TimeStamp=q.TimeStamp.dt.floor("h")).groupby(["TimeStamp", "DeviceId"], as_index=False).size().rename(columns={"size": "Total"}).assign(Detector=None)
    f = pd.concat([c[["TimeStamp", "DeviceId", "Detector", "Total"]], h[["TimeStamp", "DeviceId", "Detector", "Total"]]], ignore_index=True)
    return f.astype({"Detector": "Int32", "Total": "Int32"})


AWKWARD = [T0 + x for x in (pd.Timedelta(hours=9, minutes=47, seconds=12), DAY - 1 * SEC, DAY + pd.Timedelta(minutes=7), DAY + 13 * HOUR + 1 * SEC, 2 * DAY + pd.Timedelta(hours=11, minutes=2, seconds=30))]


# ---- own_usual

def quiet(a, b, level=0.0, days=None):
    """a rate at level x the usual between hours a and b (days: only on these dates)"""
    return lambda det, t: per_hour(det, t, level if a <= t.hour < b and (days is None or t.normalize() in days) else 1.0)


def test_a_silence_that_is_usual_goes_and_one_that_is_not_stays():
    """detector 1 counts nothing 10-14 h; with a past that did the same it is no fault, with a past that counted then it is one"""
    ev = log({1: quiet(10, 14)})
    assert len(told(batch(ev), "silent", 1)) == 3
    f = batch(ev, past({1: quiet(10, 14)}))
    assert f[(f.Detector == 1) & (f.Confidence >= 0.5)].empty
    assert len(told(batch(ev, past()), "silent", 1)) == 3
    assert len(told(batch(ev, past({1: quiet(10, 14)}), options={"own_usual": False}), "silent", 1)) == 3


def test_a_count_drop_against_its_own_usual():
    """detector 1 falls to 25 % of its mates' share on the window's last day from 9 h on; its usual is that low, or not"""
    low = quiet(9, 24, 0.25, [T0 + 2 * DAY])
    ev = log({1: low})
    drop = ["counts dropped", "silent"]
    before = batch(ev)
    assert before[(before.Detector == 1) & before.Label.isin(drop) & (before.Confidence >= 0.5)].shape[0] > 0
    f = batch(ev, past({1: quiet(9, 24, 0.25)}))
    assert f[(f.Detector == 1) & (f.Confidence >= 0.5)].empty
    f = batch(ev, past())
    assert f[(f.Detector == 1) & f.Label.isin(drop) & (f.Confidence >= 0.5)].shape[0] > 0


def test_a_detector_dead_through_its_past_is_judged_as_before():
    """nothing for weeks, then a day of counts and silent again: its past says 0 there, which is no usual"""
    ev = log({1: quiet(0, 24, 0.0, [T0 + DAY, T0 + 2 * DAY])})
    want = told(batch(ev), "silent", 1)
    assert len(want)
    dead = past({1: lambda d, t: 0})
    assert len(told(batch(ev, dead), "silent", 1)) == len(want)


def test_nights_missed_for_weeks_are_no_usual():
    """detector 1 misses its nights (21-05), in the window and through the past: still told"""
    night = lambda d, t: 0 if t.hour >= 21 or t.hour < 5 else per_hour(d, t)
    ev = log({1: night})
    label = lambda f: f[(f.Detector == 1) & (f.Confidence >= 0.5)].Label.unique().tolist()
    assert label(batch(ev))
    assert label(batch(ev, past({1: night}))) == label(batch(ev))


def test_days_it_was_broken_do_not_make_its_usual():
    """broken on every other past day: the days it worked are its usual, so a silence in the window is one"""
    ev = log({1: quiet(9, 24, 0.0, [T0 + 2 * DAY])})
    broken = lambda d, t: 0 if t.dayofyear % 5 < 2 else per_hour(d, t)
    assert len(told(batch(ev, past({1: broken})), "silent", 1))


# ---- holiday_usual

def test_holidays_are_the_us_list_or_the_callers():
    day = lambda s: (pd.Timestamp(s) - holidays.EPOCH).days
    got = holidays.holiday_days(day("2026-01-01"), day("2027-01-03"))
    want = ["2026-01-01", "2026-01-19", "2026-02-16", "2026-05-25", "2026-06-19", "2026-07-03", "2026-07-04", "2026-09-07", "2026-10-12", "2026-11-11", "2026-11-26", "2026-11-27",
            "2026-12-24", "2026-12-25", "2026-12-26", "2026-12-27", "2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31", "2027-01-01"]
    assert got == [day(d) for d in want]
    assert holidays.holiday_days(day("2026-01-01"), day("2027-01-03"), ["2026-07-24"]) == [day("2026-07-24")]
    assert holidays.holiday_days(day("2026-01-01"), day("2027-01-03"), []) == []


def office(d, t):
    return 0 if t.dayofweek >= 5 and 10 <= t.hour < 14 else per_hour(d, t)


def shut(d, t):
    return 0 if t >= T0 + DAY and 10 <= t.hour < 14 else per_hour(d, t)


def test_a_holiday_and_its_eve_take_the_lower_usual():
    """detector 1 serves an office shut at weekends, the same on the holiday (the window's last day, a Thursday) and its eve"""
    last = T0 + 2 * DAY
    ev, h = log({1: shut}), past({1: office})
    assert len(told(batch(ev, h), "silent", 1)) == 2                      # a usual Wednesday and Thursday
    assert told(batch(ev, h, holidays=[last]), "silent", 1).empty
    assert len(told(batch(ev, h, holidays=[last], options={"holiday_usual": False}), "silent", 1)) == 2
    # shut at weekends too, but not as quiet then: a silence on a holiday stays one
    assert len(told(batch(ev, past(), holidays=[last]), "silent", 1)) == 2


# ---- flat_nights

def flat(d, t):
    return 14 + t.hour * 7 % 3


def test_no_daily_pattern_needs_two_nights_counts_and_an_unusual_night_share():
    ev = log({1: flat})
    label = "no daily pattern"
    assert len(told(batch(ev), label, 1))                                                      # three nights, no past
    assert len(told(batch(ev, past()), label, 1))                               # its past follows the day
    f = batch(ev, past({1: flat}))
    assert told(f, label, 1).empty and told(f, "busy at night", 1).empty                       # it always counted like this
    assert len(told(batch(ev, past({1: flat}), options={"flat_nights": False}), label, 1))
    lately = past({1: lambda d, t: flat(d, t) if t >= T0 - 6 * DAY else per_hour(d, t)})
    assert len(told(batch(ev, lately), label, 1))                                              # a fault of the last 6 days is not its usual
    one_night = ev[(ev.Timestamp < T0 + DAY) | (ev.Timestamp.dt.hour >= 5)]                    # the feed was down on the other nights
    assert len(told(batch(one_night, options=ALL_OFF), label, 1))
    assert told(batch(one_night, None), label, 1).empty
    few = log({1: lambda d, t: 1 if t.hour < 5 else 1 + t.hour % 2 * 2})                                        # under 10 counts in the nights... of two
    two = few[(few.Timestamp < T0 + 2 * DAY) | (few.Timestamp.dt.hour >= 5)]
    assert told(batch(two), label, 1).empty


# ---- replaced

SWAP = T0 + DAY + pd.Timedelta(hours=9, minutes=34)
NEW = range(11, 17)


def replaced_log(more=(), rates=None):
    a = log(b=SWAP)
    b = log(rates, dets=NEW, a=SWAP.floor("h"), b=END)
    a = a[a.EventId.isin([81, 82])]
    signal = log(dets=[])
    more = [pd.DataFrame(list(more), columns=["Timestamp", "EventId", "Parameter"]).assign(DeviceId=DEV)] if more else []
    return pd.concat([signal, a, b[(b.Timestamp >= SWAP) & b.EventId.isin([81, 82])], *more]).astype({"EventId": "int32", "Parameter": "int32"}).sort_values("Timestamp", kind="stable").reset_index(drop=True)


BOTH = pd.concat([DET, DET.assign(Detector=DET.Detector + 10)], ignore_index=True)


def test_replaced_detection_is_one_finding_a_signal():
    ev = replaced_log([(SWAP - 20 * SEC, 82, 3)])       # detector 3 is left ON with no OFF
    before = batch(ev, det=BOTH)
    assert len(told(before, "silent").Detector.unique()) >= 6
    f = batch(ev, past(), det=BOTH)
    r = f[f.Label == "detection replaced"]
    assert len(r) == 1 and r.Detector.isna().all() and r.Confidence.isna().all()
    assert abs(r.Start.iloc[0] - SWAP) <= pd.Timedelta(minutes=5) and "6 detector numbers" in r.Detail.iloc[0]
    assert f[f.Confidence >= 0.5].empty
    off = batch(ev, past(), det=BOTH, options={"replaced": False})
    assert "detection replaced" not in set(off.Label)


def test_a_new_detector_that_fails_after_the_replacement_is_told():
    ev = replaced_log(rates={11: quiet(9, 21, 0.0, [T0 + 2 * DAY])})
    f = batch(ev, past(), det=BOTH)
    assert (f.Label == "detection replaced").sum() == 1
    assert told(f, "silent").Detector.tolist() == [11]


def test_new_detectors_need_four_numbers_and_a_past():
    ev = replaced_log()
    four, three = (ev[~ev.Parameter.isin(gone) | ~ev.EventId.isin([81, 82])] for gone in ([15, 16], [14, 15, 16]))
    assert "detection replaced" in set(batch(four, past(), det=BOTH).Label)
    assert "detection replaced" not in set(batch(three, past(), det=BOTH).Label)
    assert "detection replaced" not in set(batch(ev, past(days=10), det=BOTH).Label)      # a signal not seen for long: nothing is known to be unused
    assert "detection replaced" not in set(batch(ev, det=BOTH).Label)


def test_after_the_replacement_left_the_window_the_old_numbers_stay_quiet():
    """the replacement in the past: its earlier days are another detection's, and an ON left open on an old number is no held call"""
    old, new = past(before=T0), past(dets=NEW, before=T0)
    day = T0 - 9 * DAY
    counts = pd.concat([old[0][old[0].TimeStamp < day], new[0][new[0].TimeStamp >= day]])
    ev = log(dets=NEW)
    left = pd.DataFrame({"DeviceId": [DEV], "DetectorType": "Vehicle", "Detector": [3], "TimeStamp": [day - HOUR]})
    f = batch(ev, (counts, old[1]), left, det=BOTH)
    assert f[f.Confidence >= 0.5].empty and "detection replaced" not in set(f.Label)


# ---- flash_not_plan

def test_flash_is_no_timing_plan():
    """detector 1 quiet on the window's second day from 10 to 14 h, exactly while a pattern runs"""
    day = T0 + DAY
    for pat, n in ((23, 1), (255, 0), (254, 0)):
        ev = log({1: quiet(10, 14, 0.0, [day])}, more=[(T0 + HOUR, 131, 5), (day + 10 * HOUR, 131, pat), (day + 14 * HOUR, 131, 5)])
        f = batch(ev)
        assert (f.Label == "timing plan").sum() == n
        assert len(told(f, "silent", 1)) + len(told(f, "counts dropped", 1)) == 1 - n
    assert (batch(ev, options={"flash_not_plan": False}).Label == "timing plan").sum() == 1


# ---- open_before, stop_open_on

ON_AT = T0 - pd.Timedelta(hours=10, minutes=47)
OPEN = pd.DataFrame({"DeviceId": [DEV], "DetectorType": "Vehicle", "Detector": [1], "TimeStamp": [ON_AT]})


def test_an_on_from_before_the_window_is_stuck_on():
    ev = log(dets=range(2, 7))
    f = batch(ev, past(), OPEN)
    assert f[(f.Detector == 1)].Label.unique().tolist() == ["stuck on"]
    assert batch(ev, past()).query("Detector == 1").empty
    assert batch(ev, past(), OPEN, options={"open_before": False}).query("Detector == 1").empty


def test_an_on_that_ends_in_the_window_and_one_that_lost_its_off():
    ev = log(more=[(T0 + 5 * SEC, 81, 1)])
    f = batch(ev, None, OPEN)
    assert told(f, "stuck on", 1).Start.min() == ON_AT
    assert told(batch(log(), None, OPEN), "stuck on").empty         # its next event is an ON: how long the first one lasted is not known


def button_log(days, end, silent=None):
    """phase 2 green each minute; button 2 pressed every 30 minutes and walked, until it stays ON from silent on (its phase then walks no more); button 4 all along"""
    m = pd.date_range(end - days * DAY, end, freq="60s", inclusive="left")
    parts = [pd.DataFrame({"Timestamp": m + k * SEC, "EventId": e, "Parameter": p}) for k, e, p in ((0, 1, 2), (20, 8, 2), (24, 10, 2), (30, 1, 4), (50, 8, 4), (54, 10, 4))]
    half = m[m.minute % 30 == 0]
    for ch, off, g in ((2, 5, 60), (4, 15, 75)):
        t = half if silent is None or ch == 4 else half[half < silent]
        parts += [pd.DataFrame({"Timestamp": t + k * SEC, "EventId": e, "Parameter": ch}) for k, e in ((off, 90), (off + 0.1, 45), (off + 0.3, 89), (g + 1, 21), (g + 8, 22), (g + 15, 23))]
    if silent is not None:
        parts.append(pd.DataFrame({"Timestamp": [silent], "EventId": 90, "Parameter": 2}))
    f = pd.concat(parts, ignore_index=True).assign(DeviceId=DEV).sort_values("Timestamp", kind="stable")
    return f[["DeviceId", "Timestamp", "EventId", "Parameter"]].astype({"EventId": "int32", "Parameter": "int32"}).reset_index(drop=True)


def presses(ev, before):
    e = ev[ev.Timestamp < before]
    b = e.Timestamp.dt.floor("15min")
    p = e[e.EventId == 90].assign(TimeStamp=b).groupby(["DeviceId", "Parameter", "TimeStamp"], as_index=False).size().rename(columns={"Parameter": "Input", "size": "presses"})
    return p, e.assign(TimeStamp=b)[["DeviceId", "TimeStamp"]].drop_duplicates()


@pytest.mark.parametrize("since", [T0 - 20 * HOUR, T0 + 8 * HOUR])
def test_a_button_left_on_is_stuck_on_and_not_a_stop(since):
    ev = button_log(21, END, since)
    con, kw = connect(ev[ev.Timestamp >= T0], None, pd.DataFrame({"DeviceId": [DEV], "DetectorType": "Ped", "Detector": [2], "TimeStamp": [since]}) if since < T0 else None)
    for name, f in zip(("pc", "pl"), presses(ev, T0)):
        con.register(name, f)

    def run(**k):
        f = health(con, "events", "detectors", T0, END, bin_origin="clock", ped_history=("pc", "pl"), **{**kw, **k})
        return f[(f.DetectorType == "Ped") & (f.Detector == 2) & (f.Confidence >= 0.5)]
    f = run()
    assert f.Label.tolist() == ["stuck on"] and f.Start.iloc[0] == since
    assert run(ped_options={"stop_open_on": False}).Label.tolist() == ["sudden stop"]
    if since < T0:
        assert run(open_ons=None).Label.tolist() == ["sudden stop"]


# ---- what a live run keeps

def test_live_runs_with_no_past_table_are_as_a_window_without_one(tmp_path):
    """and the hourly counts they write are the log's"""
    ev = log({1: quiet(10, 14)})
    f, _, got = live_findings(ev, cuts=AWKWARD[2:4], folder=tmp_path)
    same(f, batch(ev), "a past of no days before the window")
    same(live_findings(ev, folder=tmp_path, keep_det=False)[0], batch(ev), "no past")
    e = ev[ev.EventId == 82]
    want = e.assign(TimeStamp=e.Timestamp.dt.floor("h")).groupby(["TimeStamp", "Parameter"], as_index=False).size()
    mine = got[got.Detector.notna()].sort_values(["TimeStamp", "Detector"]).reset_index(drop=True)
    assert mine.TimeStamp.tolist() == want.TimeStamp.tolist() and mine.Detector.tolist() == want.Parameter.tolist() and mine.Total.tolist() == want["size"].tolist()
    logged = got[got.Detector.isna()]
    assert len(logged) == 72 and (logged.Total == 4).all()


def test_workers_read_the_past_and_the_open_ons():
    parts, dets, pasts, logs, opens = [], [], [], [], []
    h = past({1: quiet(10, 14)})
    for d in ("S1", "S2", "S3"):
        parts.append(log({1: quiet(10, 14)}, dets=range(1, 6)).assign(DeviceId=d))
        dets.append(DET.assign(DeviceId=d))
        pasts.append(h[0].assign(DeviceId=d))
        logs.append(h[1].assign(DeviceId=d))
        opens.append(OPEN.assign(DeviceId=d, Detector=6))
    con, kw = connect(pd.concat(parts), (pd.concat(pasts), pd.concat(logs)), pd.concat(opens), pd.concat(dets))
    a = health(con, "events", "detectors", T0, END, max_events=50_000, **kw)
    b = health(con, "events", "detectors", T0, END, max_events=50_000, workers=2, **kw)
    assert len(a[(a.Label == "stuck on") & (a.Detector == 6)]) and told(a, "silent", 1).empty
    k = COLS
    pd.testing.assert_frame_equal(a[k].sort_values(k).reset_index(drop=True), b[k].sort_values(k).reset_index(drop=True))
    left = {r[0] for r in con.execute("SELECT table_name FROM duckdb_tables()").fetchall()}
    assert not {f"hq_{t}" for t in H.PAST_TABLES + ("oons", "pcnt", "prep")} & left


def test_no_past_no_open_ons_is_as_before():
    ev = log({1: quiet(10, 14), 2: flat})
    same(batch(ev, options={**ALL_OFF}), batch(ev), "the new options act only on what they are given")


# ---- one health() of the window == a store == live runs

def test_the_scenes_together_batch_store_and_live_runs(tmp_path):
    """every rule at once, a signal each: health() of the window given the past and the open ONs, a store fed in chunks, one live run, and live runs cut at awkward times"""
    last = T0 + 2 * DAY
    before = log(a=T0 - DAY, b=T0)
    held = before[~((before.Parameter == 1) & before.EventId.isin([81, 82]) & (before.Timestamp >= ON_AT))]
    held = pd.concat([held, held.iloc[:1].assign(Timestamp=ON_AT, EventId=82, Parameter=1), log(dets=range(2, 7))])
    scenes = {      # events, the past of the detectors, their configuration
        "usual silence": (log({1: quiet(10, 14)}), past({1: quiet(10, 14)}), DET),
        "silence": (log({1: quiet(10, 14)}), past(), DET),
        "usual drop": (log({1: quiet(9, 24, 0.25, [last])}), past({1: quiet(9, 24, 0.25)}), DET),
        "drop": (log({1: quiet(9, 24, 0.25, [last])}), past(), DET),
        "holiday": (log({1: shut}), past({1: office}), DET),
        "usual flat": (log({1: flat}), past({1: flat}), DET),
        "flat": (log({1: flat}), past(), DET),
        "replaced": (replaced_log([(SWAP - 20 * SEC, 82, 3)]), past(), BOTH),
        "flash": (log({1: quiet(10, 14, 0.0, [T0 + DAY])}, more=[(T0 + HOUR, 131, 5), (T0 + DAY + 10 * HOUR, 131, 254), (T0 + DAY + 14 * HOUR, 131, 5)]), past(), DET),
        "open": (held, past(before=T0 - DAY), DET)}
    ev, count, logged, det = (pd.concat([f.assign(DeviceId=n) for n, f in x], ignore_index=True) for x in (
        [(n, e) for n, (e, _, _) in scenes.items()], [(n, h[0]) for n, (_, h, _) in scenes.items()], [(n, h[1]) for n, (_, h, _) in scenes.items()],
        [(n, d) for n, (_, _, d) in scenes.items()]))
    button = {f"button {k}": button_log(21, END, since) for k, since in (("before", T0 - 20 * HOUR), ("in", T0 + 8 * HOUR))}
    peds = pd.concat([f.assign(DeviceId=n) for n, f in button.items()], ignore_index=True)
    ev = pd.concat([ev, peds[peds.Timestamp >= T0 - DAY]], ignore_index=True).astype({"EventId": "int32", "Parameter": "int32"})
    kw = {"holidays": [last]}

    con, given = connect(ev, (count, logged), pd.DataFrame({"DeviceId": ["open", "button before"], "DetectorType": ["Vehicle", "Ped"], "Detector": [1, 2], "TimeStamp": [ON_AT, T0 - 20 * HOUR]}), det)
    for name, f in zip(("pc", "pl"), presses(peds, T0)):
        con.register(name, f)
    want = health(con, "events", "detectors", T0, END, bin_origin="clock", ped_history=("pc", "pl"), **given, **kw)
    got = {n: sorted(set(f[f.Confidence.isna() | (f.Confidence >= 0.5)].Label) - {"machine-regular presses"}) for n, f in want.groupby("DeviceId")}
    assert {n: got.get(n, []) for n in [*scenes, *button]} == {
        "usual silence": [], "silence": ["silent"], "usual drop": [], "drop": got["drop"], "holiday": [], "usual flat": [], "flat": got["flat"],
        "replaced": ["detection replaced"], "flash": ["counts dropped"], "open": ["stuck on"], "button before": ["stuck on"], "button in": ["stuck on"]}
    assert {"counts dropped", "silent"} & set(got["drop"]) and "no daily pattern" in got["flat"]

    I.attach_store(con, None)
    edges = [T0 - DAY, T0 - 13 * HOUR, T0 + 7 * HOUR, T0 + 31.4 * HOUR, T0 + 55 * HOUR, END]
    for a, b in zip(edges, edges[1:]):
        con.execute(f"CREATE OR REPLACE TEMP VIEW chunk AS SELECT * FROM events WHERE Timestamp >= '{a}' AND Timestamp < '{b}'")
        I.update(con, "chunk", "detectors")
    same(I.judge(con, "detectors", end=END, ped_history=("pc", "pl"), history=given["history"], **kw).findings, want, "store")

    pc, pl = presses(peds, T0 - DAY)
    ped_history = pd.concat([pc.rename(columns={"presses": "Presses"}), pl.assign(Input=None, Presses=None)])[["TimeStamp", "DeviceId", "Input", "Presses"]].astype({"Input": "Int32", "Presses": "Int32"})
    for cuts in ((), [T0 - 13 * HOUR, ON_AT + SEC] + AWKWARD):
        got = live_findings(ev, as_det_history((count, logged)), ped_history, cuts=cuts, folder=tmp_path, det=det, **kw)[0]
        same(got, want, f"{len(cuts) + 1} live runs")


# ---- closure_own_usual, unused_inputs, bike_groups: one health() of the window == one live run == live runs cut anywhere

def everywhere(ev, history, folder, det=DET, cuts=AWKWARD[2:4]):
    want = batch(ev, history, det=det)
    for c in ((), cuts):
        same(live_findings(ev, as_det_history(history), cuts=c, folder=folder, det=det)[0], want, f"{len(c) + 1} live runs")
    return want


def test_a_closure_is_measured_against_the_detectors_own_usual(tmp_path):
    """detector 1 at a tenth of the window's other days 10-15 h on the last day, its traffic on detector 2, or on none"""
    day = [T0 + 2 * DAY]
    ev = log({1: quiet(10, 15, 0.1, day), 2: quiet(10, 15, 1.9, day)})
    fault = ["silent", "counts dropped"]
    seen = lambda f: sorted(set(f[(f.Detector == 1) & (f.Confidence.isna() | (f.Confidence >= 0.5))].Label))
    assert seen(batch(ev)) == seen(batch(ev, past(days=2))) == ["lane closure"]             # no past, or too few days of it
    assert seen(everywhere(ev, past(), tmp_path)) == ["lane closure"]
    low = past({1: quiet(10, 15, 0.2)})                                                     # half of what it counts there on other days
    assert seen(everywhere(ev, low, tmp_path)) == []
    assert seen(batch(ev, low, options={"closure_own_usual": False})) == ["lane closure"]
    often = past({1: lambda d, t: per_hour(d, t, 0.1 if 10 <= t.hour < 15 and t.dayofweek < 4 else 1.0)})       # closed Monday to Thursday for weeks
    assert seen(batch(ev, often)) == ["lane closure"]
    f = seen(batch(log({1: quiet(10, 15, 0.1, day)}), past()))
    assert f and set(f) <= set(fault)


def test_an_unused_input_is_not_judged(tmp_path):
    """four inputs held ON for hours: 7 not in the detectors table, 8 there with no phase, 9 with no phase that once counted 30 in a day, 10 with a phase"""
    ev = log(more=[(T0 + d * DAY + 9 * HOUR + k * SEC, e, i) for d in range(3) for i in range(7, 11) for k, e in ((i, 82), (4 * 3600 + 60 * i, 81))])
    det = pd.concat([DET, pd.DataFrame({"DeviceId": DEV, "Detector": [8, 9, 10], "phase": [None, None, 2.], "function": "Presence", "lanes": 1.0})], ignore_index=True)
    counts, logged = past()
    few = pd.DataFrame([(DEV, i, T0 - 9 * DAY + 8 * HOUR, n) for i, n in ((7, 29), (8, 29), (9, 30))], columns=counts.columns)
    history = (pd.concat([counts, few]), logged)
    stuck = lambda f: sorted(told(f, "stuck on").Detector.unique())
    assert stuck(batch(ev, det=det)) == stuck(batch(ev, history, det=det, options={"unused_inputs": False})) == [7, 8, 9, 10]
    f = everywhere(ev, history, tmp_path, det)
    assert stuck(f) == [9, 10] and not f.Detector.isin([7, 8]).any()


def test_a_bike_is_one_crossing_of_up_to_four_ons(tmp_path):
    """every 20 minutes a group of ONs 0.3 s apart: 4 on bike detector 1, 6 on bike detector 2 (one over each midnight), 4 on vehicle detector 3"""
    size = {1: 4, 2: 6, 3: 4}
    groups = pd.date_range(T0 + pd.Timedelta(minutes=20), END, freq="20min", inclusive="left") - pd.Timedelta(milliseconds=700)
    more = [(t + pd.Timedelta(milliseconds=300 * k + off), e, d) for t in groups for d, n in size.items() for k in range(n) for off, e in ((0, 82), (100, 81))]
    ev = log(dets=range(4, 7), more=more)
    det = DET.assign(function=["Bike", "Bike", *["Advance"] * 4])
    cuts = [groups[100] + pd.Timedelta(milliseconds=m) for m in (350, 650, 1300)] + [groups[150] + pd.Timedelta(milliseconds=1250)]     # inside groups
    f = everywhere(ev, past(), tmp_path, det, cuts)
    fast = told(f, "too-fast actuations")
    assert sorted(fast.Detector.unique()) == [2, 3]
    n = len(groups)
    assert f"{5 * n:,} of {6 * n:,} ONs" in fast[fast.Detector == 2].Detail.iloc[0]
    assert sorted(told(batch(ev, det=det, options={"bike_groups": False}), "too-fast actuations").Detector.unique()) == [1, 2, 3]
