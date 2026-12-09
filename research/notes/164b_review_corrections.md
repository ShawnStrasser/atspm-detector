# 164b - Note 164: review corrections and a night_periods fix

2026-12-08, after an outside review of note 164 (164 itself stays as written).

## Fix
- night_periods drew busy at night from d0 + 1 h. For a window that does not start at midnight and holds no
  whole calendar day, tod.sql scores its first 24 h as one day with d0 = the window start, so the rows
  could land in the afternoon. They now run from the first clock 01:00 at or after d0 to 05:00, clipped to
  the window (bnights). Midnight-aligned windows (the report) are unchanged. The old path (option off) has
  the same d0 + 1 h placement for its single busy-at-night row; it is left as it is.

## Corrections to 164
- Coverage: the Dec 5-7 network data starts around 15:10 on Dec 5, so the run covers about 2.4 days and
  two full nights, not three.
- "New findings 0" was counted per detector and label. Per period, 14 spiky periods on 6 detectors that
  stay spiky, and 1 counts-too-high period (556312dd d24, same start, shorter run), changed shape or
  moved (one by 70 min). No detector gains a finding.
- Night severity is unchanged: busy at night and misses vehicles at night keep the same confidence per
  detector (min, median, number >= 0.8 identical, off vs night_periods).
- "pytest 292 passed" was measured before the last three template edits; after them, the snapshot,
  option and SQL tests were re-run (see below), not the full suite.
- bins.py was not read: the Downstream line in 164 states the expected effect, not a checked one.
- 164 names two device-id prefixes (63d8ff5c, e30e8317), as earlier notes name signal ids.

## Checks after the fix
Options off: SQL snapshots unchanged. Options on, real signals (0317350e, 0a8c6ade, 53576864, d1152939, report
config): batch == incremental store over Dec 5-8 (6-h store chunks; 79 detectors, rows of spiky counts, busy at
night and misses vehicles at night present); batch == health_sql one query on one signal-day (the one-query path
takes ~45 s a signal-day with options off too, so it was not run on all four). A Dec 6 12:00 to Dec 7 18:00
window puts busy at night on Dec 7 01-05 h and misses vehicles at night on Dec 6 21:00 to Dec 7 05:00.
