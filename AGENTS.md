# Rules for AI agents working on this repository

[README.md](README.md) is the single user document: what the package does, how to use it and how well it does.
It is not a substitute for the rules below.

## Git

Commit and push to `main` unless the owner says otherwise. Commits and pull requests carry no attribution lines.

## Production package

`src/atspm_detector/` and `pyproject.toml` are the pip package `atspm-detector`; `research/` is kept for posterity
and is not needed to run anything.

* The package must not import from `research/`, contain an absolute path, need a GPU, or need torch, lightgbm,
  scipy, sklearn or pyarrow, because it is installed into the SignalTimer app as a light dependency.
* A change there means re-running `atspm-detector-check`, and re-freezing the reference answers
  (`python -m atspm_detector.check --freeze`) if the numbers move, so the bundled sample keeps proving the release.
* Research builds in `%DC_WORK%` carry the working name `detector_classifier`;
  `%DC_WORK%/ship_stage/sync_from_prod.py` renames one into the staged layout and `apply_ship.py` copies it here.
* Publishing a GitHub release tagged `v<version>` (equal to `__version__`) builds the package and uploads it to
  PyPI, so bump `__version__` first.
* Every number in README.md must trace to a note in `research/notes/` (one short note per stage, never edited
  afterwards), so the accuracy claims stay checkable. The early notes use old `src/...` paths; the map is in
  `research/code/README.md`.

Check the production model before anything ships:

```
pip install -e ".[dev]"
atspm-detector-check
pytest
```

The check reproduces the stored answers on the bundled sample, proves phase-number and channel-number invariance,
proves the package runs with torch, lightgbm, scipy, sklearn and pyarrow blocked, and smoke-tests the health output.

## Data

* Everything heavy lives in the work directory `%DC_WORK%` (default `~/dc_work`, a fast local disk): raw pulls,
  splits, caches, features, predictions, models, tmp, and DuckDB's `temp_directory`.
* `data/`, `archive/`, `review/` and `research/code/download/` are git-ignored and stay that way. Download
  scripts, review spreadsheets and every label or event file are agency-specific and are never committed; before
  finishing, grep the tracked tree for server names, table names, user names and credentials. The Indiana
  event-code PDF in `research/notes/` is git-ignored because it is a third-party document.

## Binding rules

* **Phase-anonymous.** The model never sees a phase number or a detector channel number. It scores a (detector,
  candidate phase) pair from behaviour only; candidates are every phase with a Begin Green in the sample; the
  prediction is a normalisation over those candidates. A channel-to-phase wiring table is for evaluation or
  post-processing only. No feature may use channel numbers in any form, including "nearby channel" adjacency
  (user, 2026-10-07). `atspm-detector-check` enforces this by permuting detector and phase numbers: the answers
  must not change.
* **Allowed event codes:** 81, 82 (detector), 1, 7, 8, 9, 10, 11 (color state), 43, 44 (phase call), 131 / 150
  (coordination), 83–88 (detector faults), 173 (flash). Not allowed: gap-out / max-out / force-off (4, 5, 6, 13),
  overlaps (61–66), FYA (32, 33), pedestrian events (21–23, 45, 89, 90), preemption. `Parameter > 64` on 81/82
  are dummy detectors: drop them. De-duplicate first, because about 2 % of detector rows are exact duplicates.
* **Locked hold-outs** (from 2026-09-24): `%DC_WORK%/official/locked_v2.csv`, 115 signals with a `set` column
  (the 43 TEST signals plus the 72 NEWTEST signals that stayed locked when a seed-fixed, region-stratified random
  half of NEWTEST, `%DC_WORK%/official/newtest_released.csv`, moved into training / dev; note 36). Do not train on
  them, tune on them or look at a metric on them unless asked, so they stay an honest exam. Their print labels
  (`research/labels/function_labels_locked_v1.parquet`) are labels only, with no model scoring of any kind. Model
  selection uses the six signal-grouped folds in `%DC_WORK%/folds.csv` (`folds_v3.csv` / `folds_v4.csv` add
  signals without moving any); fold 0 is the 2025 model's own hold-out, so old and new stay comparable there.
  Until 2026-09-24 the hold-out was 43 TEST (`%DC_WORK%/data/splits/test_config.csv`) plus 143 NEWTEST
  (`%DC_WORK%/official/newtest_signals.csv`); both files are kept unchanged because they still define which signals
  live in the separate locked label store `%DC_WORK%/cabinet_locked/`, and the earlier model's exam numbers (git
  tag `beta-final_v2`) were measured on the old 143. If a confirmation run on the locked signals is ever made, run
  it once, change nothing afterwards, and say in the note that the exam was opened again.
* **Label sources.** Phase truth is the official controller timing (`call_phase`, else `call_overlap`). Hand phase
  labels are retired and only used to report agreement. Function truth is
  `research/labels/function_labels_v2.parquet` (the config export plus the user's corrections). Function classes:
  Advance, Presence, Count, Yellow_Red, Other, plus Bike and Mid as reported classes (user, 2026-09-23). A detector
  with too few actuations may be left unclassified. One label per detector: one phase or one overlap. The model
  outputs a phase only, never an overlap, because overlaps are not identifiable from the hi-res log (no overlap
  call event); this is an accepted limitation.
* **Cabinet-print labels** (from 2026-09-23; how-to in `research/labels/cabinet_print_guide.md`). Print vs hand
  label (user, 2026-10-05), for both training and test labels: keep the hand label if the model agrees with it;
  overwrite it with the print reading only if the model agrees with the print; otherwise leave the row out. Rows
  decided this way carry `n1_model_decided`; report headline accuracy with and without them, because they flatter
  the model. On the locked key such rows stay "pending exam" until the exam. Every change is listed for the user's
  review.
* **Long radar zones** (user, 2026-12-14; replaces the earlier long-zone rulings for radar): stop-bar Presence means
  a 20 ft zone at the stop bar. A long radar zone is Other even when the print or controller codes it "P" /
  "Presence", and even when it reaches the stop bar. A radar zone whose timing shows it is about 20 ft long at the
  stop bar stays Presence however it is drawn; loops and video are unchanged. The model-agreement rule never decides
  these rows: run `research/code/cabinet/v4r_long_zones.py check <table>` on every new label table.
* **Lanes** are counted per phase, in total (a phase serving two approaches with 2 + 1 lanes has 3), because the
  model cannot tell approaches apart. At a signal whose print was read completely, every active channel that is not
  a labelled performance-measure detector is labelled Other, because the model sees every active channel in
  production and must learn that such channels exist.
* **Two layers** (user, 2026-09-24). Training-label cleansing may use anything (prints, detection technology,
  lanes, card/slot structure, technology-specific expectations such as radar occlusion). The model sees only the
  hi-res log, never the technology or any print fact. Features that need special conditions (free/night periods,
  isolated vehicles, peak vs off-peak) are computed only when the sample has them and left missing otherwise, so
  short samples still get an answer. Detector health is a separate, secondary output.
* **ATSPM classes and scoring** (user, 2026-09-30). The ATSPM classes are Count (stop-bar count), Presence (stop-bar
  presence), Advance (advance count) and Yellow_Red. The model outputs at most one detector of each ATSPM class per
  lane; other classes (Other, Mid, Bike, ETA …) may repeat. Stacked detectors on the same lane and role all carry
  the real class; the most probable gets it, the rest are called Other, and scoring counts that as correct. The
  function score counts only ATSPM errors (an ATSPM detector called non-ATSPM or the wrong ATSPM class, or a
  non-ATSPM detector called ATSPM). Mixing Other/Mid/Bike/ETA among themselves is trained on as an error and its
  accuracy reported, but it is not in the headline score and never optimised for. A Yellow_Red zone whose
  actuations match a Count zone is left out of training and scoring (and listed for staff). Extra lanes caused by
  stacked detectors are scored as errors but reported separately.
* **Unscorable** means zero actuations in the window, or the labelled phase never turns green in it. Excluded from
  headline accuracy, counted and reported separately.
* **Measurement discipline.** No gain is real until it beats the noise floor: re-fit with at least two more seeds,
  and run a shuffled-label or noise-column control for any new feature family. Seed spread is about ±0.07 pt for
  the trees and 0.1–0.45 pt for the network. Report every headline metric with its coverage, and report failures
  honestly.
* **Already measured and failed** (the notes say why), so do not retry them: Optuna on the trees, XGBoost / CatBoost
  / forests, peak-vs-off-peak contrast features for phase, detector-health masking, overlaps as a class, delay /
  extend settings, a transformer at this data size.
* **Operating rules.** Data pulls are one-time training downloads: no polling, no new pulls, no extra login prompts
  unless asked. Other agents may share the machine, so cap DuckDB at `memory_limit='10GB'` and `threads<=12`, and
  never load a whole day of events into pandas. Charts are drawn from saved sample data, never re-scored on the
  fly. Score with the fastest verified runtime. Each stage ends with a note of at most 60 lines in
  `research/notes/`; the current state is in `research/STATUS.md`.

## Talking to the user

The user is a traffic engineer and the decision-maker, and does not read study detail. Do not create a markdown (or
any) file for the user to read unless asked; stage notes in `research/notes/` are for agents. When a decision is
truly needed, the orchestrator (only) adds it to `review/USER_INPUT.md` (git-ignored, plain text, no markdown): one
short item, the context needed to decide, a recommendation, and each question once. If its first line reads
`EDITING`, the user is in the file: leave it alone until that line is gone. Review spreadsheets go in `review/`
only when the user asked for that review.

When an open question could change the outcome of a piece of work, pause that piece until the answer arrives, so no
results have to be redone; work on something independent meanwhile, and record what is paused, and on which
question, in `research/STATUS.md`.
