# 164 - Overlapping health flags: one fault, one finding; night findings on their nights

2026-12-08. CPU. Package options added, all OFF (pending the user's review); OFF renders today's SQL byte for byte.

## Question (user)
A detector shows "stuck on" and "spiky counts" (or low and too-high counts) over the same time; are the
rules firing as side effects, and are the night-only findings limited to the night?

## Investigation (Dec 5-7 network, 3 days, report config, package 2.2.0 + unreleased)
- Findings combine by design (score = product; >= 2 families lift suspect to bad).
- Spiky counts: 307 of 642 spiky periods (40 of 66 detectors) within 10 min of a stuck / held / too-fast row;
  95 spiky x stuck overlaps, 87 of them a hold starting or ending inside the 10-min burst bin.
  Two causes: chatter at the hold's ends, and the hold's ~0 counts in the 2-h level (33 of 67 hold-adjacent
  bursts were <= 1.5 x the detector's typical day bin). Note 158 kept holds out of silence and count drops,
  never out of spiky (no decision recorded, notes 147-158): an oversight.
- Counts too high: mate_hours `lo` skipped held hours (drop_not_held), `hi` did not.
- Counts dropped x counts too high: 0 overlaps. Most low/high overlaps came from the night findings, which
  are drawn as 24-h rows each day (WHOLE in health_duckdb + findings/vehicle.sql), although periods.sql
  had 01-05 h of one night for busy at night. Clipped to their hours, busy at night x counts dropped 11 -> 4.

## Options (health_duckdb.OPTIONS, judge/spiky.sql, mate_hours.sql, periods.sql, final.sql, _lib.nights)
- `spiky_not_held`: a 10-min bin touched by a hold of at least the shortest stuck-on suspect limit of the
  detector's function (physical span; Count 342 s, Yellow_Red / Bike 328 s, Advance / Presence / Mid
  607 s, Other 882 s), a Count zone held-ON bin or a mostly-ON run is not covered: not judged, not in
  the 2-h level; its count stays the mates' yardstick. A first cut with every hold >= 5 min cleared 3
  spiky-only suspects whose only hold was a 5.1-5.7 min queue (63d8ff5c d23 / d51, e30e8317 d23):
  not a fault, so the floor is the stuck-on limit.
- `rise_not_held` (needs drop_not_held): a held hour is no high hour and ends a rise run.
- `night_periods`: busy at night on 01-05 h of each flagged night (tdl lvl > 0; with busy_long_zone
  a long-zone night only when every flagged night is one), with no daily pattern + busier at night
  every night 01-05; misses vehicles at night 21-05 h of every night (the hours it judges), also for
  detectors with no function (pbasic); no daily pattern still spans the window. Period order code 11
  for the night-drop rows (not 3: the long-silence severity rule must not apply).

## Results (Dec 5-7, report config; dc_work/tmp/flags164, run.py / compare.py)
| | off | spiky | rise | night | all on |
|---|---|---|---|---|---|
| status changes vs off | - | 0 | 0 | 0 | 0 |
| spiky x stuck-on detectors | 19 | 0 | 19 | 19 | 0 |
| too high x stuck-on detectors | 3 | 3 | 0 | 3 | 0 |
| detectors losing the finding | - | 11 spiky | 3 too high | 0 | 14 |
| new findings | - | 0 | 0 | 0 | 0 |
- The 11 spiky and 3 too-high detectors are all bad through stuck on already: cleaner findings, no
  status change. Busy at night drawn 5,732 -> 616 h; misses vehicles at night 3,405 -> 1,140 h.
- Spiky x too-fast stays on 15 of 49 spiky detectors. A chatter rule (spiky bin mostly too-fast ONs)
  was planned but NOT built: too-fast ticks are per quarter-hour, its limits come after spiky, and the
  evidence (64 % vs 44 % sub-second gaps) is weak. Open.
- The user's 147m spiky verdicts were not re-scored: their captures are gone (Nov data no longer local).

## Checks
Options off: atspm-detector-check passes (no freeze), pytest 292 passed, SQL snapshots unchanged.
Options on: batch == health_sql one query == incremental store (tests/test_one_fault_options.py).

## Downstream
The report's atspm_detector_minutes and bins.py read period lengths: with night_periods the night
findings count 4 h (busy) / 8 h (misses) a night instead of 24 h a day. The report imports this repo's
src directly, so turning an option on changes the next report.
