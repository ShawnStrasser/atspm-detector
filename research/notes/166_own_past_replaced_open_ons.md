# 166 - Health judged against the detector's own past; replaced detection; ONs from before the window

2026-12-29. Asked by the owner after reviewing false alerts in the reports of 12/22 to 12/28 (items approved the same day).

## Options (all on; health_duckdb.OPTIONS, ped_health_duckdb.OPT)
- `own_usual` (judge/own_usual.sql): no low-count finding on a detector at 60 % or more of its own usual counts for the same hours and
  day type, or whose usual there is under 10. Usual = median of its past days (28 days, 3 or more of the type) without the days it was
  broken itself. Not used for a detector dead all through its past, or short of its phase mates at night all through it.
- `holiday_usual` (holidays.py): on a holiday and the day before it, the lower of the weekday and the weekend usual.
- `flat_nights`: no daily pattern needs two whole nights, 10 counts in them and a night share above the 95th percentile of its own past days.
- `replaced`: 5 or more numbers unused for 14 days start on one day = the detection was replaced: one information row, no silences from it.
- `flash_not_plan`: patterns 254 and 255 are no timing plan.
- `open_before`, `stop_open_on`: an ON from before the window with no OFF since is stuck on, not silent.

## Results (193 signals; findings of confidence 0.5 or more plus information rows; before -> after)
| report day | before | after | gone | new |
|---|---|---|---|---|
| 12/24 | 1962 | 1744 | 223 | 5 |
| 12/25 | 2806 | 2505 | 305 | 4 |
| 12/26 | 2666 | 2470 | 217 | 21 |
| 12/28 | 2579 | 2440 | 156 | 17 |
- Gone by rule on the four days: own usual and holiday 74, 114, 121, 81; nights 54, 100, 91, 73; replaced 88, 88, 0, 0; flash 6, 3, 5, 2.
- New: 25 stuck on from before the window, 4 replaced detections, 14 smaller findings, mostly shown where a larger one was excused.

## Costs
- A detector that counts day and night through all 28 days is no longer told for its nights (`flat_nights`), some with no other finding.
- Two detectors with almost no counts on 12/25 fell to 0.4; both counted again on 12/26.
- An outage at the same hours all through the past reads as usual.
- Night removals were read one by one less than the silences and drops.

## Checks
- pytest: 21 new (test_own_past.py), 250 and 44 passed. atspm-detector-check passed without a freeze. Five SQL snapshots regenerated.
- Batch == incremental store == live runs in the tests, and on 5 real signals (50 of 50 vehicle findings).
- Run time on the 193 signals 87.3 -> 93.0 s.

## Downstream
`live_run` keeps the past only for a caller that gives `det_history`. atspm does not yet: until it does, the rules that need a past are off
in its incremental runs. atspm main (88e92b2) passes its 51 detector tests with this version.
