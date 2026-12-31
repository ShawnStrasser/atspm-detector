# Changelog

## Unreleased

- `replaced`: 4 new detector numbers starting on one day are a replaced detection (was 5). The old numbers no longer read as silent.

## 2.4.0 - each detector judged against its own past, detection replaced, stricter lane closures, bike groups

**Health: a detector is also judged against its own past**

- New input `history=(counts, logged)` of `health()`, `health_duckdb.health()`, `incremental.judge()`: the detectors' 15-minute or hourly
  counts and the bins the signal logged, from the 28 days before the window. `live_run` keeps them itself: a caller that gives `det_history=` ('' on
  the first run) gets a new output table `hl_det` (about 500 rows a signal-day) to give back in the next runs. Without a past nothing changes but
  the rules marked (*).
- `own_usual`: no "silent", "counts dropped" or "misses vehicles at night" on a detector that has 60 % or more of its own usual counts
  for the same hours and day type (weekday / weekend), or whose usual there is under 10 counts. The usual is the median of its past
  days without those it was itself broken. A detector dead for weeks, or short of its phase mates at night for weeks, is told as before.
- `holiday_usual`: on a holiday and the day before it the usual is the lower of the weekday and the weekend one. Holidays: US federal
  holidays with their observed days, the day after Thanksgiving, 12/24 to 1/1 (`holidays.py`), or the caller's (`holidays=`).
- `flat_nights` (*): "no daily pattern" needs two whole nights and 10 counts in them; with a past also a night share above
  the detector's own past days', days it was itself broken left out. A detector that counted all night for most of the past weeks is no longer told.
- `replaced`: when 5 or more detector numbers not used before start counting on one day, the detection was replaced. The signal gets one row,
  label `detection replaced` (no `Detector`, no `Confidence`: information, like a lane closure), and no silences or count drops from it.

**Health: flash is no timing plan (*)**

- `flash_not_plan`: patterns 254 and 255 no longer explain a silence as a timing plan.

**Health: an ON from before the window is stuck on (*)**

- New input `open_ons=` of `health()`: the ONs from before the window with no OFF since. A detector held ON since before the window, with no event in it, had
  no finding or was called silent; it is now stuck on, from the time of its ON (`open_before`). A store and `live` carry these ONs themselves, now also
  after the ON's own rows are trimmed.
- New ped option `stop_open_on`: a button whose last event is an ON with no OFF is stuck on, never a sudden stop.

**Health: lane closures against the detector's own usual, unused inputs, bike detectors**

- `closure_own_usual` (needs a past): a lane closure is told only when the detector is at 15 % or less of its own usual for the same hours and day
  type (mostly silent days left out, adjusted for the other phases' traffic) and the lane beside it gained. Above 15 % nothing is told for
  those hours: no closure, no silence and no count drop. At 15 % or less with no gain beside it, it is a fault as before. With fewer than 3
  usable past days: as without a past.
- `unused_inputs` (needs a past): an input with no phase in the detectors table that never reached 30 counts in a day of the past 28 days is not
  judged and has no row. A detector with a phase always is.
- `bike_groups` (*): on a Bike detector, ONs that each come within 1 s of the last are one group; a group of up to 4 is one crossing, and only
  groups of 5 or more count as too fast. A store or `live` state from before this version has no such groups for the hours it already holds:
  a bike detector's too-fast actuations are counted from the update on.

All these options are on; `options={"own_usual": False}` and so on turn each off. States of 2.2 and later load unchanged.

## 2.3.0 - long radar zones are no longer Presence, one health finding per fault, night findings on their nights

The function model is retrained, with the phase, lanes and setback models refitted to go with it. 2.2.0 was not published
on PyPI, so an upgrade from 2.1.0 brings the 2.2.0 changes below as well.

**Function: Presence means a 20 ft zone at the stop bar**

- Presence is now only a zone about 20 ft long at the stop bar. A long radar zone is Other, also when it reaches the stop
  bar and when the cabinet print or the controller calls it presence. Loops and video are unchanged.
- Why: many long radar zones were labelled Presence in the training data, so the model learned to call them Presence. A
  long zone holds the call for cars well back from the stop bar, so it does not measure what a stop-bar presence zone does.
- Six-fold cross-validation against the corrected labels, 30 minutes or more of log, 639 signals:

| | 2.2.0 | 2.3.0 |
|---|---|---|
| Function, all detectors | 89.2 % | 93.1 % |
| Long radar zones called Presence (497) | 94.0 % | 3.2 % |
| Advance | 94.7 % | 94.5 % |
| Presence | 96.2 % | 94.7 % |
| Count | 93.9 % | 93.8 % |
| Yellow_Red | 87.6 % | 87.5 % |
| Not an ATSPM detector (Mid, Bike, Other) | 69.0 % | 89.8 % |

- The cost: a little more often than before, a real 20 ft Presence zone is called something else, mostly radar and video
  zones. When the model does say Presence, it is right about 94 % of the time instead of 81 %.
- Phase (98.5 %), lanes and setback are as accurate as before. Single answers can differ slightly from 2.2.0.
- Accuracy is now reported from cross-validation. The 98.0 % / 91.7 % of earlier versions came from 115 held-out signals
  scored under the earlier meaning of Presence; this model has not been scored on them.
- The input and output columns are the same. If you rely on Presence for long radar zones, set those detectors yourself.

**Health: a view of events is read from a copy, so an empty file can no longer stall the checks**

- `health()`, `ped_health()` and the vehicle `health_duckdb.health()` given a view (or a query) of events now copy its
  rows once into a DuckDB file under the connection's `temp_directory`, removed when the run ends; a table is used as
  it is. `findings.health()` makes one copy for the ped and vehicle sides together. Same answers.
- Why: DuckDB plans each join from its inputs' row estimates, and a view over parquet files with an empty one among them
  (hours a download held nothing for) was estimated at zero rows. The flash filter and each signal group's join then
  built their hash tables from every event of the window: on 12/8 (3 days, 412M events, 5 empty files) the ped check
  ran for hours instead of minutes. The files are now also read once, not once per step and signal group.

**Health: `health_sql` wants DuckDB 2.0.1 or newer**

- DuckDB 2.0.0 plans the single query of `health_sql` badly: minutes and gigabytes of spill for a day of one signal, against
  4 s on 2.0.1, with the same rows. `health()` is not affected. Documented; nothing changed in the query.

**Health: the signal note no longer gives advice**

- Detectors held ON with the same start and end now read "(same start and end): one common failure", without
  "check the cabinet first".

**Health: one fault, one finding; night findings on their nights**

Three new options, on (approved 2026-12-09, note 164):

- `spiky_not_held`: a 10-minute bin a hold touches (ON at least as long as the shortest stuck-on limit of its function,
  a Count zone held ON, a mostly-ON run) is neither judged for a burst nor part of the level a burst is measured against. A detector stuck on was often also
  "spiky": the hold's zero counts pulled the level down and the chatter at its ends read as a burst.
- `rise_not_held`: an hour the detector is held ON is no "counts too high" hour, as it was already no low hour.
- `night_periods`: "busy at night" is drawn on 01-05 h of the nights it was flagged and "misses vehicles at night" on
  21-05 h of each night, not over whole days. "No daily pattern" still spans the window.

**Health: a count drop can run from the last count to the next (option, off)**

- New option `drop_to_last_count` (off until reviewed): a "counts dropped" period of the hour-by-hour checks starts at the
  detector's last actuation before it and ends at its next one, or at the window's edge, when nothing came in between; a
  hold or a stretch with no signal data stops it. Only the period's times move. 05046 det 4 and 5 sent nothing from
  12/1 22:55, but the drop was reported only for the busy hours of 12/2.

## 2.2.0 - live health tracked per signal, ped history for the sudden stop

Phase, function, lanes, setback and night speed are unchanged, and so is every health rule but six (below). `atspm_detector.live` now tracks every signal on its own.

**Health: no "counts too high" when the phase mates died with the detector**

- A detector is no longer called "counts too high" on a day when, on the window's other days, it nearly stopped counting
  (10 % or less of that day's 06-22 h count) and its phase mates nearly stopped with it (25 % or less of theirs): the
  time-of-day yardstick was then two dead detectors, so a normal day read as a rise. New option `rise_dead_mates` (on),
  with `rise_dead_days`.

**Health: no "stuck on" for a queue behind a train**

- Time a detector is held ON while the signal is in preemption no longer counts toward stuck on: a queue waiting for a
  train is traffic, not a fault. A preemption runs from its call (102) or entry (105) to the first input off (104), max
  presence (110) or exit (111) of that preempt number, at most 6 h, plus 2 minutes of recovery; the same rule as the ped
  health. Only the held time outside every preemption is judged, so a detector stuck for hours is still flagged when a
  short preemption falls inside its hold; a hold cleared this way is not reported as a silence instead. New option
  `preempt_holds` (on). Batch runs, `predict`, incremental stores and `live` all apply it; a store reads the preempt events
  from its ped log, so a store attached with `ped=False` judges as before. The preempt events are used by the health only,
  never by the phase or function model. On one network day (194 signals with preemptions) 7 detectors went from suspect
  to ok and 11 stuck-on periods were removed; nothing was added.

**Health: a quiet detector on the same phase as a proven lane closure is part of that closure**

- A detector that goes quiet on the same phase, at the same time as a proven lane closure (a partner took its
  traffic), is now reported as part of that closure, not as silent: a stop bar detector behind a closed advance
  detector no longer needs a partner of its own class. Its text names the closure it belongs to. New option
  `closure_mates` (on).

**Health: a timing-plan switch needs a real pattern change**

- A detector quiet while a timing plan ran is explained by that plan only when the pattern really changed (to a
  different pattern) at both the start and the end of the quiet time, and did not change inside it. Controllers re-log
  the running pattern around midnight, and the end of the window is not a change: neither counts any more. New option
  `plan_real_change` (on).

**Ped health: a button is judged by its saved movement only**

- New ped option `saved_only` (on). With a saved configuration (`config=`), a button's phase or ped overlap comes
  from it only, never from the window's presses, so it is the same every day until the configuration is updated. A
  button with no saved movement is not judged on its walks (no "never calls a walk") and gets the config note
  "no saved setting"; its other checks (stuck on, machine-regular presses, sudden stop) run as before, and a stuck-on
  or long hold of a button with no saved phase says its walks are not counted instead of giving a walk count. The
  configuration's optional column `no_call` (the saved answer is that the button calls nothing) keeps such a button
  judged as before. Without a saved configuration nothing changes.

**Ped movement: an overlap that walks nearly every cycle can still be found**

- New option `overlap_by_walks` (on). The movement model scores how much more often a walk follows a press than a
  random moment; for a ped overlap that walks after half of all moments that score has a low ceiling, so a phase whose
  walk followed by chance could win and the button got no movement (2B419 input 9: overlap 17 walks within 120 s of 52 %
  of random moments). A button the model leaves with no movement (10+ presses, not in ped recall) now calls the ped
  overlap whose walk follows its presses made while that overlap is idle far more surely than random moments (they go
  without a walk within 120 s at most 0.1 times as often, and random moments at least 20 % of the time). Its status
  says so and it is flagged for review. On the 7 days to 2026-11-29 it changed 1 button in the network.

**Breaking (`live`)**

- Each signal's bins are written by the run its own events reach them, and its whole-day check runs at the first run its own events pass
  midnight. The shared marker and the rules that used other signals are gone: no "1 in 10 of the run's signals past it", no "9 in 10 of the
  signals heard from". A signal that reports late gets, when its events arrive, the rows it would have had on time; in 2.1 its bins already
  written for the others were never judged for it.
- The state has per-signal rows only (markers 9602 / 9603 / 9604, run list 9605 and version 9606 with a `DeviceId`), so a run over some
  signals reads and replaces only theirs. History rows count for a signal when the state lists their run for that signal.
- New `now` and `complete_through`. `now`: events at or after `now + clock_ahead_minutes` are left out and counted (`held_back`); a
  midnight is over for every signal once `now` is `clock_ahead_minutes` past it. `complete_through` (a time, or `DeviceId, Through`): the
  caller knows a signal's events are all in up to then, so its bins and midnights up to then close without waiting for its next event.
  Without them, nothing but a signal's own events moves it on.
- `live_run` returns `LiveResult(findings, checked, held_back)`, which still unpacks as `(findings, checked)`. `findings` holds every
  whole-day check of the run, each with its midnight as `TimeStamp`; a run can check signals at different midnights.
- A whole-day check skips a signal with none of its data in the check's window (a signal silent the whole horizon), keeping its limits.
- Each signal's rows are trimmed at its own watermark less the horizon (incremental stores with the meta `per_device`, as live's).
- Migration: a 2.1 state is converted on reading (each signal takes the shared markers; its run list is listed for each signal and checked
  by run). Nothing to do.

**Ped history for the sudden stop**

- `live_run(ped_history=, ped_history_days=28)` and the new table `hl_ped`: per signal and 15 minutes, the presses of each ped input and the
  15 minutes it logged anything, the only rows the sudden stop against the button's own weeks (option `stop_history`) reads. Kept for
  `ped_history_days` before the check window, it lets that check work with a 3-day horizon. Rows are read as the largest count per key, so a
  retried run's rows count once.
- `incremental.judge(ped_history=)` and `judge_rows(ped_history=)` pass `(counts, logged)` to the ped rules, as `health(ped_history=)` does.

**Fixes**

- `findings/held.sql` no longer calls `epoch_ms` on a nanosecond timestamp, which DuckDB 2.0.1 refuses ("Unimplemented type for cast
  (INT64 -> INT64)"): a judge giving bins failed on it.

## 2.1.0 - travel time and red departures for atspm's queue model, no data from flash, mostly ON, busy at night, one fault reported once, ped recall

Phase, function, lanes, setback distance and night speed are unchanged, except that time a signal spends in flash is no
longer used. New outputs `travel_time_s` and `red_departure_share`; the atspm config carries lanes; health reworked.

**Travel time to the stop bar, and the atspm config carries lanes**

- New output `travel_time_s`: seconds a free-flowing car takes from an Advance or Mid detector to the stop line. It is the
  advance-to-stop-bar time the setback step already measured against a same-lane stop-bar zone (median of isolated green
  vehicles), plus the zone's upstream edge at the vehicle's speed. Empty where no same-lane stop-bar zone was found.
- New output `red_departure_share`: of the OFFs of every same-lane stop-bar count zone (Count / Yellow_Red), pooled, the
  share 2 s or more after the phase's red started (cars leaving on red: a right turn on red, a permissive left). A
  detector over two lanes pools both lanes' zones. 50 OFFs or more. Stop-bar presence zones are not used. atspm turns its
  Queue Model off for an advance detector over 0.25.
- `to_atspm_config` always returns `Lanes` (the lane answer, "1,2"), the new `TravelTime` (travel_time_s on Advance
  rows) and `RedDepartures` (red_departure_share on Advance rows), for the queue model of atspm 3.0.1's
  arrival_on_green. `extra_columns=True` no longer adds `Lanes`.

**No data from a signal in flash, saved ped configuration**

- No data from a signal in flash is used, by any check or model (new `flash.py`): from a unit flash status change (173)
  other than 2 to the next 173 = 2, and from a coordination pattern change to 255 to the next pattern change; a log that
  opens mid-flash counts as in flash up to its first 173 = 2 when no begin green came before it. `health()`, the ped
  rules, `ped_assignments` / `ped_detectors` and `predict()` drop every event of the signal in those periods, so the
  time reads as a signal that logged nothing. Found at two signals in ped recall whose night-flash presses made their
  buttons read as calling no phase.
- `health(ped_config=...)` / `ped_health(config=...)`: a saved ped configuration (DeviceId, Detector = the ped input,
  phase, function 'Ped' / 'Ped_Overlap', in_recall), e.g. the movement model's answers kept with the vehicle
  detectors. A button with a saved row takes its phases / ped overlap from it instead of the window; a saved in-recall
  button never reads as calling no phase. Buttons without a row are judged from the window, as before.

**One fault, reported once**

- A detector held ON (stuck on, held ON together, a Count zone held ON, mostly ON) sends no new actuations, so its silence
  no longer runs over the hold: a silence (a whole phase dropped, every input lost, a quiet run) keeps only its longest
  stretch outside the detector's holds, with its expected count cut to match; silence at other times is still reported.
  Option `silent_not_held`.
- The same for a count drop: an hour a hold of 15 minutes or more touches is no low hour and ends a run (counts dropped
  against the yardstick and against the phase mates, and the night check's hours), and for a detector with no known
  function the 15-minute bins it touches leave its share-of-traffic test. A drop at other times is still reported.
  Option `drop_not_held`.
- Ped: a sudden stop leaves out the time the button is stuck on or on a long hold (option `stop_not_held`), and a stop of a
  button with a stuck-on finding whose last event is an ON reads as that stuck ON, not "lost data, not stuck".

**Ped: a sudden stop against the button's own weeks.** Option `stop_history` (on): a button is reported
only while it is still silent, after at least 24 logged hours without a press, at least twice its longest quiet spell of
the 28 days before, where a usual day brings 10 presses or more and the signal's other buttons carried on (at least half
their usual presses). A silence that ended is not reported: the button came back by itself. Rated bad, and the reason
says why ("its longest quiet spell in the 28 days before was 14 h"). It needs 14 logged days before the silence, and
without them no sudden stop is reported: a longer
window, or `ped_health(history=)` / `health(ped_history=)` with 15-minute press counts and logged bins from before the
window. On six weeks of ODOT counts the window test flagged 241 stops, 192 of them already over when reported; this test
flagged 14 in a month: 7 stayed silent two more days or longer, 3 were still silent when the data ended, 4 came back
within two days. A signal whose buttons were all silent through the window is still judged when a history is given.
`ped_stop.history_stops` gives the test alone. With the option off the test is the earlier one, on the window alone.

Option `stop_simple_cap` (off): the window test's backup rule (no presses for 24 logged hours from a button of 30 presses
a day) reads the level with bursts capped, so one burst of a quiet button sets no 30-a-day level. It drops about four in
ten flags, but most of what it keeps had also ended by itself; `stop_history` replaces it.

**Ped recall never alerts.** Walks at every cycle with no presses are a fault only with a sign of a failed button: its
last ON / OFF up to the run's end is an ON with no OFF. Otherwise it is recall (newly turned on, or a plan), inferred from
the log only, never from settings: the config note "P2 walks every cycle with no presses: recall (inferred)" (label
`recall (inferred)`, Confidence 0), no status. Option `walks_need_on`.

**New check: mostly ON.** A detector ON at least half the time for 30 minutes or more while its phase mates are not
(flickering, so no single hold reaches the stuck-on limit) is reported as `stuck on`, e.g. "held ON 85 % of the time for
2 h 10 min from Sun 20:20 while its phase mates were ON 1 % (flickering OFF and ON)". Mates that are themselves held ON
do not count as traffic; when the mates are ON half as much or more it is congestion, not a finding; with no phase mates
it is suspect at most. Limits in `health_limits.json` (`mostly_on`).

**Busy at night**

- Long zones and stop-bar queue zones (ON a quarter or more of their busiest hours) are no longer called busy at night
  for a busy evening or a queue: the finding is kept only when the night occupancy share beats the phase mates', the
  night / evening count ratio is 3.5 x the median mate's, or the detector alone brought up its phase's night greens.
  Never excused on a detector that is stuck on or has no daily pattern.
- A detector busy at night is no longer also reported as missing vehicles at night.

**No daily pattern**

- Phase mates that keep their day level at night no longer serve as the yardstick (two flat detectors on a phase hid
  each other).
- A busy zone (30 an hour or more) needs two night hours at its day level: one burst is not a whole night.
- A detector busier at night than by day is now named busy at night ("busier at night than by day: ~240 an hour at
  night, ~143 by day, ..."); same score and status.

New options (all on; `OPTIONS_OFF` keeps 1.2.0): `busy_long_zone`, `night_drop_not_busy`, `flat_clean_mates`,
`flat_two_hours`, `flat_busier_busy`, `mostly_on`, `silent_not_held`, `drop_not_held`; ped (`ped_health_duckdb.OPT`): `stop_not_held`,
`walks_need_on`.

## 2.0.0 - one findings table, ped health, health kept up to date from chunks, time bins

Phase, function, lanes, setback and night speed are unchanged.

**Breaking**

- `health()` returns one findings table for vehicle detectors and ped buttons together, one row per finding; no row means no finding:
  `DeviceId`, `DetectorType` (`Vehicle` or `Ped`), `Detector`, `Start`, `End`, `Label`, `Confidence` (0.5 at a check's suspect limit, 0.8 at its bad limit), `Detail`. A finding with no time of its own gets
  one row per calendar day of the window. Config notes, signal notes, borderline (watch) findings and `not_enough_data` are rows too.
- `health(..., summary=True)` returns `(findings, status)`: `DeviceId`, `DetectorType`, `Detector`, `Date`, `Status`, exactly one row per detector or button and calendar day, enforced.
- Ped runs when the log holds ped input events; `vehicle=False` or `ped=False` runs one side. `ped_health()` is a thin helper for `vehicle=False`.
- `health_sql()` gives the vehicle findings as one query (`summary=True`: two queries). Ped has no one-query form.
- `predict()`: the only health column left is `health_status`; `health_score`, `health_reason`, `health_watch`, `health_categories`, `health_config`, `health_signal_note` and `health_bad_periods` are gone,
  their content is in the findings table. New: `return_findings=True`, `--out-findings`, `health_chart(findings=)`.
- Needs DuckDB 2.0 or newer. Python 3.11 to 3.14 (3.10 dropped: DuckDB 2.0 has no wheel for it; 3.15 waits for an onnxruntime wheel); numpy 2, pandas 2.2 or 3, onnxruntime 1.31, matplotlib 3.11 for the charts. New dependency `jinja2`. With atspm: 3.0 or newer, as older ones cannot load on DuckDB 2.

**`to_atspm_config`**: every row now has `DistanceFromStopBar` where one was found (empty where not), and count zones are named `Count`, which `left_turn_gaps` reads. `Stopbar Count` was not read there.

**Incremental health** (`atspm_detector.incremental`)

- `attach_store`, `update` (a chunk of events into small stored rows, any cutting of the events, one transaction, late rows counted), `judge`, `rebuild` (a signal again from raw events), `trim`,
  `export_store` / `import_store` (across DuckDB versions), `judge_rows` (the per-detector rows underneath).
- `judge()` returns `HealthResult(findings, status, q15, active, bins)`. Judged at T with horizon H on events from T - H on, it equals `health(start=T - H, end=T, bin_origin="clock", summary=True)`, for any cutting of the events.
- `outputs=("tables", "15min")` adds `q15`; `"active"` adds `active`, not yet reviewed. A store written by an incompatible version of the package is refused.
- New `bin_origin` of `health()` / `health_sql()`: `"window"` (default) or `"clock"` (the window starts on the quarter-hour at or before its start).
- New `atspm_detector.live`: a run every 15 minutes writes its own bins, the first run past a midnight also runs the whole check and adds what it finds in the previous day, and state is two tables, not a store file. Midnight comes from event stamps only. `judge_rows(limits=True)` adds `r.limits`, which the per-run rules read.

**Health in time bins**

- `judge(outputs=("tables", "bins"), bin_minutes=15)` and `health_bins()`: one row per bin per problem, `TimeStamp`, `DeviceId`, `DetectorType`, `Detector`, `Label`, `Score`; no row = no problem found.
  `Score` is `Confidence` scaled per rule: a complete failure scores about 1. A bin partly covered is averaged; problems at one moment share its worst value. Borderline findings and notes have
  no rows; not enough data has one row a day with an empty `Score`.
- Past rows never change. A later judge releases any problem it is the first to find in a bin of its window as a new row with its past `TimeStamp`, unless that bin, detector and label has a row.
  New rows of a bin share what its existing rows leave, so a bin adds up to at most 1; a bin already full gets the row with `Score` 0. Not enough data is not a late find.
- A button or detector rated stuck ON past the window keeps its bins until its next event, through an OFF with an ON at most 60 s after it for a button. `health()` on a window is unchanged.
- Dashboard ranges of the plain average of `Score` (its sum over the period / the bins of the period): vehicle 3 days Good under 0.2 %, Bad from 2 %; 7 days Good under 0.1 %, Bad from 1 %; ped 3 days Good under 0.05 %, Bad from 0.5 %;
  7 days Good under 0.02 %, Bad from 0.2 %; Suspect between. An average dilutes a short failure.

**Vehicle health**

- Windows from 30 minutes to 92 days, so a report can give it 2-3 days instead of a history baseline. Silences name the day, merge a quiet run broken by one near-empty bin and need an hour of data outside them; a silence under 15 min is
  suspect at most; its expected count is capped by the detector's own count at those clock times on the other days. Count drops get an end (back to 60 % of the pre-drop share). A detector without phase mates can be rated on a count drop;
  a long zone whose counts fall while its occupancy holds is not a count drop.
- New findings: all inputs of a signal silent for an hour or more of daytime while it serves greens, also across a stretch with no log; a whole phase dropping together; detectors of a phase logging identical counts; **No daily pattern**; **Counts too high**.
  Hour-by-hour drops and rises against each phase mate, by the detector's share of it at that time of day on the window's days. Busy at night is bad only at 1.5 x its limit.
- **Lane closures and timing plans** (statuses `lane_closure`, `timing_plan`): a lane near zero for an hour or more while a detector of the same kind on its phase or NEMA-paired phase takes its vehicles is a closure, not a failure,
  unless the detector has faults of its own before and after it that day; a silence that starts and ends with a coordination pattern change follows the timing plan.
- **Pulse mode**: a presence detector whose calls nearly all last 0.2 s or less is suspect, never bad from this alone. An optional `configured_function` column: a zone configured as Count, Advance or Yellow_Red is never flagged.
- Time ON is no longer imputed: an ON then an ON is still ON unless the whole signal stopped logging between them, a second OFF is ignored, a leading OFF dropped. Detectors that do not look like traffic are nobody's yardstick for
  the night and count checks. No "counts too high" on a day when the detector nearly stopped counting on the window's other days.
- Plain words for a rise against almost-silent phase mates: from 100 x the Detail says the counts rose far above its phase mates. Health text no longer depends on how DuckDB splits the work.
- Every rule is an option of `health(..., options={...})` (`health_duckdb.OPTIONS`; `OPTIONS_OFF` = 1.2.0's health without its imputed time ON).
- The health SQL moved into Jinja templates. `health()` first turns each signal's events into small 5-minute rows and judges those; a value exactly on a limit now counts as exactly on it, where rounding noise used to put it on either side.

**Ped health** (new)

- `ped_health(con, "events")`, and the ped side of `health()`: DuckDB SQL on the ped events. Checks: stuck on, long hold, machine-regular presses, never calls a walk, walks without presses, sustained pressing, sudden stop. Statuses ok, config_issue, suspect, bad, not_enough_data.
  Rules in the README; `options=` (`ped_options=` in `health()`) switches them (`ped_health_duckdb.OPT`).
- **Walks without presses**: walks jump while presses stop for an hour of log or more; finds a stuck ON whose ON was lost. Suspect, bad from 2.5 logged hours of walks at nearly every green. It counts unique presses, made inside the judge from the
  window's own presses; all other checks stay on raw presses.
- **Sustained pressing**: suspect; a day with 1,000 or more presses, at least 5 times the median of the window's other logged days (itself at least 20), and 5 or more 15-minute periods with 30 or more presses and at least 10 per walk.
- **Sudden stop**: the button's longest silence against its own level at those times of day, allowing for clumps; suspect at a chance of 1 in 1,000 or at 24 logged hours from 30 presses a day, bad at 1 in 1,000 with bursts capped. A quiet button cannot flag.
- Stuck-on periods of a button at most 60 s apart are one period (`hold_join`); a brief press between them stays in every count. A very long ON of a presence input with a log hole inside it is stuck on when its longest stretch between holes reaches 600 s.
- A call that waited is a note, never a fault; a wait with any preemption reads "omitted during preemption". Lost data never makes a finding. A button on ped recall is never a `config_issue`; recall is read from the log alone.
- `ped_assignments(con, "events")`: the phases and ped overlaps each ped input calls (a 23-feature LightGBM model in onnxruntime, `weights/ped_assign`). The model knows no input, phase or overlap number; a test renumbers the raw log and every answer must
  follow. `in_recall`: no answer, no guess. Right for 99.7 % of 5,055 inputs, signal-grouped cross-validation (88 recall inputs not scored).
- `ped_detectors(con, "events")`: the same answers in `predict()`'s columns and types, to stack under the vehicle detectors. `ped_health(..., assign=True)` turns an input with 10 presses or more that calls nothing into a `config_issue`.

**Speed and other**

- `health(..., workers=N)` runs the signal groups in N worker processes, same tables as `workers=1`: a network of 889 signals over 3 days, 7.3 min in one process, 1.8 min with `workers=12` (about 9 GB of memory at peak).
- `health()` reads the events once per group of signals: store them sorted by `DeviceId`, then `Timestamp`.
- The bundled 30-minute demo log is re-stamped to 2026-10-06, the same weekday and clock times.

## 1.2.0 - batched prediction, detector health in DuckDB SQL

- Detector health is now DuckDB SQL (`health_duckdb.py`), run for all signals of a batch in one pass straight
  from the loaded events; the numpy health modules (`health_core`, `health_v4`, `health_v4_stats`, `health_counts`)
  are removed. Same checks, limits and order of decisions: on the bundled sample, 100 24-hour signals (batched and alone)
  and 4-5 day logs every status, category, reason, bad period and note equals 1.1.0's; scores within 1e-6. Health time
  per signal-day (4 threads): 1 signal 0.41 s (was 0.12), 10 signals 75 ms (58), 100-250 signals 68-70 ms (79-83),
  2-day windows of 100-250 signals 58-59 ms (70-72); a fixed ~0.3 s of query planning per batch.
- New: `health(con, events_table, detectors_table, start=None, end=None)` and `health_sql(...)`: the same health on
  the caller's own DuckDB connection where the events already are (nothing copied out), or as one SQL query to run
  yourself. `detectors_table`: `DeviceId`, `Detector`, `phase`, `function`, `lanes` (+ optional class probabilities
  `p_advance` ... `p_bike`). See docs/embedding.md.
- `predict()` now processes many signals together (`batch_signals`; CLI `--batch-signals`): one set of DuckDB queries, one tree-model call per stage and one setback call for the whole batch, every signal still on its own window. On 24-hour samples a 100-signal call takes 81 s instead of 129 s (1.6x; 0.81 s per signal-day); one signal alone is unchanged. Peak memory for 100 signals 2.1 GB (was 1.7 GB); `batch_signals=1` restores one signal at a time.
- Answers are bit for bit the same as 1.1.0 and the same alone or in any batch (checked on the bundled sample, 100 24-hour signals alone and batched, and 4-5 day logs). The tree models are scored per signal block, because onnxruntime sums trees in a different order for calls of more than 50 rows.
- `batch_signals=None` (the default) now follows the free physical memory: half of it at about 260 MB per million loaded events of an average signal (about 45 MB per typical signal-day), between 1 and 25 signals; 10 when the free memory cannot be read. Above 10-25 signals a batch gains no speed and only costs memory (100 signals in one call: peak 2.1 GB at 10, 2.7 GB at 25, 3.9 GB at 50). An explicit `batch_signals` still wins.

## 1.1.0 - reviewed health checks, bike lanes

Includes the fixes prepared as 1.0.1 (never released).

- Fixed a crash on samples that span more than 24.8 days (`ValueError: 'list' argument must have no negative elements`): the network's time offsets were stored as 32-bit milliseconds and overflowed. They are now 64-bit. Answers on shorter samples are unchanged.
- A detector whose final function is Bike now covers exactly one lane and never adds a lane to its phase. Before, its phase's `phase_n_lanes` could be one too many (21 of 4,083 phases on 755 signals). Phase, function, setback and night speed are unchanged.
- Health is six checks, with limits reviewed by a traffic engineer: stuck on, counts fall, misses vehicles at night, busy at night, too-fast actuations / too many for the traffic, and the new spiky counts. Removed: erratic counts, chattering, erratic time ON, ON longer than its kind, unusual daily pattern and the "undercounts vs partner" note.
- Limits are `[suspect, bad]` pairs per check and detector type in `weights/health/health_limits.json`: a single finding is bad from the second number on (no hidden rule). Samples under about 8 hours keep the 1.0 limits for stuck on, goes silent and too many.
- Stuck on, 24 hours: bad from 10 minutes (bike), 20 (Count, Yellow_Red), 30 (Advance), 35 (Mid), 60 (Presence, Other). Detectors held ON together that start and end within 5 seconds (not two inputs of the same zone) are one common failure: bad, with a `health_signal_note`. A hold the queue test excused for 1 hour or more is not excused when the same traffic did not hold it elsewhere in the sample.
- Counts fall: goes silent, or the hourly count drops against the phase mates (GEH 10 suspect, 13 bad) while its own occupancy drops too. Misses vehicles at night: GEH of the average night hour (8 suspect, 10.5 bad); a night silence with fewer than 100 vehicles expected is suspect at most. Bike zones get neither. Both need 3 hours of data.
- Busy at night needs the detector to be busier at night than its phase mates for any finding.
- Too fast: every ON-to-ON gap under 0.8 s per lane (Count, Presence, Yellow_Red) or 0.6 s per lane (others), per 1,000 ONs; zones over 2+ lanes keep the 1-lane limit; bad from 1.17 x the limit; "counts each vehicle twice" when the short gaps come in pairs. Too many on 24 hours: busiest 5 minutes over 2,100 vehicles per hour per lane (bad 2,360).
- Spiky counts (new): bursts in 10-minute counts at least 3 x the detector's own level of the surrounding 2 hours and GEH 5, beyond its phase mates' own rise; 2 a day suspect, 3 bad; not checked under 200 vehicles a day, suspect at most under 500 unless a burst reaches GEH 10. Needs 3 hours of data.
- `health_bad_periods` `what` is one of `stuck on`, `count zone held ON`, `silent`, `silent at night`, `counts dropped`, `too-fast actuations`, `too many for the traffic`, `busy at night`, `spiky counts`.
- On 24-hour samples of 755 training signals 4.4 % of detectors are flagged (2.3 % suspect, 2.1 % bad; 1.0: 4.5 %). Health takes about 40 % less time than 1.0 (median 113 ms per signal-day, was 191 ms).

## 1.0.0 - first public release

- `predict()` returns one row per detector from the controller's high-resolution event log alone: phase, function (Advance, Presence, Count, Yellow_Red, Mid, Bike, Other), lanes, setback distance, night speed and detector health. `return_phases=True` adds a per-phase lane table. No cabinet print needed.
- `to_atspm_config()` turns the output into the `detector_config` of the [atspm](https://pypi.org/project/atspm/) package (Advance, Presence, Yellow_Red, and Count as "Stopbar Count"; detectors with health "bad" left out by default; at most one detector per phase, function and lane). `atspm_coverage()` lists which atspm measures each phase gets. Command line: `--out-atspm config.csv`.
- Command line tools `atspm-detector` (predict to CSV) and `atspm-detector-check` (checks the install on the bundled sample).
- CPU only. Dependencies: numpy, pandas, duckdb, onnxruntime (1.21 or newer). Optional: matplotlib for health charts (`[charts]`); atspm is installed separately (`pip install atspm`).
