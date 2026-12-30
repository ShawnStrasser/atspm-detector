# atspm-detector

Input signal controller hi-res events; for every vehicle detector it returns the **phase**, **function**,
**lanes**, **setback** from the stop bar and **health**. For pedestrian detectors it outputs the phase/overlaps and health. No cabinet print needed, it uses a small AI model trained on controller data and hand labels from Oregon DOT.

Use it to **build** a signal's ATSPM detector configuration, to **validate** what already have, or for vehicle and pedestrain detector health monitoring.

* Cross-validated, every signal scored by a model that never trained on it: phase right for 98.5 % of detectors (761 signals),
  function 93.1 % (639 signals), with 30 minutes or more of log.
* Fast and light: one second per signal on CPU.

Functions: Stopbar Presence (a zone about 20 ft long at the stop bar), Advance Count, Stopbar Count, Yellow Red Count, plus
non-ATSPM detector classification Mid, Bike and Other (long radar zones are Other).

## Install

```bash
pip install atspm-detector   # Python 3.11 or newer
```

## Usage

Input: `DeviceId`, `Timestamp` (local time), `EventId`, `Parameter`. Process signals one at a time or all at once.

```python
from importlib.resources import files
import pandas as pd
from atspm_detector import predict

# 30 minutes of one signal's events, bundled with the package; use your own log in the same columns
events = pd.read_parquet(files("atspm_detector") / "data" / "sample_events.parquet")
results = predict(events)
results[["Detector", "phase_pred", "phase_prob", "function_pred", "function_prob",
         "lanes", "distance_ft", "health_status"]].round(2).head()
```

| Detector | phase_pred | phase_prob | function_pred | function_prob | lanes | distance_ft | health_status |
|---|---|---|---|---|---|---|---|
| 2 | 2 | 1.00 | Advance | 0.97 | 2 | 167.0 | ok |
| 3 | 2 | 1.00 | Advance | 0.57 | 1,2 | 154.0 | ok |
| 4 | 2 | 0.99 | Presence | 0.35 | 1,2 | 0.0 | ok |
| 5 | 2 | 1.00 | Advance | 0.43 | 1 | 153.0 | ok |
| 6 | | | | | | | not_enough_data |

From the bundled 30-minute sample; detector 6 had one actuation, too few to judge.

One row per detector: phase and function (each with a probability), lanes, setback in ft, and `health_status`
(ok / watch / suspect / bad / not_enough_data / lane_closure / timing_plan). Under 5 actuations there is no answer.
`predict` also takes a parquet or CSV path or glob, and `start` / `end` times.

`travel_time_s` is the time a free-flowing car takes from an Advance or Mid detector to the stop line, measured against a
stop-bar zone in the same lane (empty without one). `red_departure_share` pools the OFFs of every stop-bar count zone (Count /
Yellow_Red) in the lanes the detector covers, and gives the share 2 s or more after the phase's red started: cars leaving
on red. A detector over a through-right and a through lane pools both lanes' zones. Stop-bar presence zones are not
used: their share ran higher than the count zones' and did not track them. `to_atspm_config(results)` turns the results into the `detector_config` of the
[atspm](https://pypi.org/project/atspm/) package: `DeviceId`, `Phase`, `Parameter`, `Function`, `DistanceFromStopBar`,
`Lanes`, `TravelTime` and `RedDepartures`; atspm's arrival-on-green Queue Model reads the last three.

## How it works

* The model sees detector on / off, signal phasing and calls. It scores each
  detector against every phase that turned green, from behavior alone. 
* Gradient-boosted trees and a small temporal convolutional neural network pick phase and function; a last step keeps at most one detector
  of each ATSPM function per lane.
* Health is checked last. In fact, the health check requires knowing the detector phase and functions to work optimally.

## Detector health

Each detector gets a status and findings in plain words, judged against what is normal for its type, on a window of
30 minutes to 92 days. Checks: stuck on (also mostly ON for half an hour while its phase mates are not), counts fall,
misses vehicles at night, busy at night, too fast / too many, spiky counts, no daily pattern, counts too high. Lane closures, timing plans and
replaced detection are reported, not counted as faults. On a bike detector up to 4 ONs within 1 s of each other are one crossing, not too fast.
Ped push buttons are judged the same way. Not field-verified.

Nothing a signal logs while it is in flash is used, by any check or model: those hours read as a signal that logged
nothing. Time a detector is held ON during a preemption (a queue behind a train) does not count as stuck on. To judge ped buttons against a saved configuration instead of the phase their presses show in the window, pass
`health(..., ped_config="table")` (DeviceId, Detector = the ped input, phase, function `Ped` / `Ped_Overlap`,
in_recall), for example the answers of `ped_detectors` kept from an earlier run.

Optional inputs of `health` from before the window, each a table in your connection. With them a detector is also judged against itself:

| Input | Columns | Used for |
|---|---|---|
| `history=("counts", "logged")` | counts: DeviceId, Detector, TimeStamp, Total (ON counts per 15 minutes or hour); logged: DeviceId, TimeStamp (the 15-minute bins the signal logged anything). 28 days | A detector near its own usual is not called silent or dropped; "no daily pattern" is told only when its nights are unusual for it; replaced detection; a lane closure needs 15 % or less of the detector's own usual; an input with no phase that never reached 30 counts in a day is not judged |
| `open_ons="table"` | DeviceId, DetectorType (`Vehicle` / `Ped`), Detector, TimeStamp of an ON that had no OFF when the window starts | Stuck on, when the ON came before the window |
| `ped_history=("counts", "logged")` | counts: DeviceId, Input, TimeStamp, presses; logged as above. 28 days | A push button's sudden stop |
| `holidays=[dates]` | | The days compared with the lower of the weekday and weekend usual, and the day before each. Default: US federal holidays, the day after Thanksgiving, 12/24 to 1/1 |

`predict` already runs health on its own answers. To run it yourself, give `health` each detector's phase,
function and number of lanes. Use `predict`'s output as below, or your own detector configuration with the same
columns. It runs in DuckDB, on tables in your connection:

```python
import duckdb
from atspm_detector import health

detectors = results.assign(phase=results.phase_pred, function=results.function_pred,
                           lanes=results.lanes.str.count(",") + 1)   # lanes: how many lanes the detector covers
con = duckdb.connect()
con.register("events", events)
con.register("detectors", detectors)
findings, status = health(con, "events", "detectors", summary=True)
```

`findings`:

| DeviceId | DetectorType | Detector | Start | End | Label | Confidence | Detail |
|---|---|---|---|---|---|---|---|
| d2d0de72-... | Vehicle | 6 | 2026-10-06 12:00:00 | 2026-10-06 12:30:00.9 | not_enough_data | 0.0 | only 1 actuations in 0.5 h - too few to judge |
| d2d0de72-... | Vehicle | 8 | 2026-10-06 12:00:00 | 2026-10-06 12:30:00.9 | not_enough_data | 0.0 | too few actuations to judge |

`status`, one row per detector and day:

| DeviceId | DetectorType | Detector | Date | Status |
|---|---|---|---|---|
| d2d0de72-... | Vehicle | 2 | 2026-10-06 | ok |
| d2d0de72-... | Vehicle | 3 | 2026-10-06 | ok |

`predict(events, return_findings=True)` returns the same findings in one step. One row per finding. On a real log a fault reads, for example, `Label` stuck on with `Detail` "held ON 3 times, 5 h in
total". Give a day or more of log for the full set of checks.

![Stuck on: a Presence detector held ON three times in one day](https://raw.githubusercontent.com/ShawnStrasser/atspm-detector/main/docs/images/health_stuck_on.png)

![Busy at night: a detector ON 62 % of the time from 1 to 5 am](https://raw.githubusercontent.com/ShawnStrasser/atspm-detector/main/docs/images/health_busy_at_night.png)

## Outputs

* **Findings**: one row per finding (`DeviceId`, `DetectorType`, `Detector`, `Start`, `End`, `Label`, `Confidence`,
  `Detail`). `summary=True` also gives a status per detector and day.
* **Time bins** (`incremental`, `live`, `health_bins`): one row per bin per problem with `Score`, how much of the
  bin was failing (about 1 for a complete failure). No row means no problem. Rows already released never change.
* **Dashboard ranges**: the plain average of `Score` over a period (sum of `Score` divided by the bins of the period).

| Average of `Score` | Good | Suspect | Bad |
|---|---|---|---|
| Vehicle detector, 3 days | under 0.2 % | to under 2 % | from 2 % |
| Vehicle detector, 7 days | under 0.1 % | to under 1 % | from 1 % |
| Ped button, 3 days | under 0.05 % | to under 0.5 % | from 0.5 % |
| Ped button, 7 days | under 0.02 % | to under 0.2 % | from 0.2 % |

## More

Embedding, incremental and every-run health (each signal on its own), and the limits: [docs/embedding.md](https://github.com/ShawnStrasser/atspm-detector/blob/main/docs/embedding.md).
Changes: [CHANGELOG.md](https://github.com/ShawnStrasser/atspm-detector/blob/main/CHANGELOG.md).

## License

MIT
