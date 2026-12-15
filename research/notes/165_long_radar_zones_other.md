# 165 - Long radar zones relabelled Other; function model retrained (released 2.3.0)

2026-12-14/15. GPU + CPU. Nothing in src changed. Candidate package: dc_work/new_model_165_labels_v4r.
## Ruling (user, 2026-12-14; evening addendum)
Stop-bar Presence = a 20 ft zone at the stop bar. A long radar zone is Other even when coded P / Presence
and even when it reaches the stop bar. Replaces the 2026-09-23/24 long-zone rulings for radar only.
AGENTS.md, cabinet_print_guide.md s.3, labels/README updated; fix_long_presence.py radar part retired,
fix_uncoded_zones.py RULE_A_ACTIVE = False; cabinet/v4r_long_zones.py check guards every new table.
## Labels
- v4r = v4q + 661-row change list (sf_study/model_check/long_zone_label_changes.csv): 497 Other, 164 left out.
  Check: all 661 match. Truth rows 10,774.
- v4r1 = v4r + corrections_user_v4r1.csv (20 rows: 14 D14 block zones 14016 x7 / 14034 x4 / 14035 d2,6,8
  -> Other, d8 from print sheet 5; 6 R2 zones printed 0-20 but timed 62-108 ft -> left out). Scored only:
  the candidate is trained on v4r. Sweep of the 947 kept radar Presence: none timed >= 60 ft; 37 drawn long
  without a distance all time 6-23 ft (stay Presence).
## Recipe (same data, folds, seeds as production 2.2.0 / commit 3424ba9)
README 2.3.0: phase .9848 = 761 signals, function .9308 = 639 signals (r2/score.json). Function trees -> lanes -> three w32 shared nets (6 folds x 3 seeds + 3 full members, local GPU) ->
mean3 stacker -> decode_v3 -> setback P50; health on top. Old side = saved v4q outputs.
Gate: v4q refits reproduce production (function .9304 / .9022, phase .9846 / .9634). Caveat: setback m30
rebuilt from fresh features differs by 1e-13 and flips one split; production numbers used for the old side.
Package: torch/ONNX parity <= 3.8e-6, ONNX vs LightGBM 1.8e-14; check 7/7 PASS after --freeze; pytest 294 pass.
## Results (six-fold OOF, full decode, >= 30 min, stacker seeds 0-2; relabel165/report.json)
- 497 relabelled: called Presence 94.0 -> 3.3 %, Other 4.4 -> 94.8. Region 2 (432) 96.1 -> 2.7,
  D14 (60) 77.8 -> 7.8, others (5) 100 -> 0; timing-false (195) 95.9 -> 3.8, unmeasured (302) 92.7 -> 3.0.
- Phases whose only Presence was a long zone (473 dets, 404 phases): 94.4 -> 3.3 % Presence.
- Good zones stay Presence: radar reaching stop bar R2 (23) 100 -> 91.3, elsewhere (751) 99.1 -> 97.6;
  unmeasured radar elsewhere (158) 93.0 -> 89.2 (D14 14: 100 -> 100; others 144: 92.4 -> 88.2, the
  5 lost all print-confirmed 0-20 = real losses); loops (1,574) 95.5 -> 94.9; video (496) 91.5 -> 88.2.
- Function accuracy on v4r .8916 -> .9295 (+3.78 [2.92, 4.76]); without n1_model_decided .8956 -> .9302;
  on v4r1 .8914 -> .9301 (+3.87 [3.01, 4.84]; seed range old .8912-.8918, new .9301-.9302); on v4q .9304 -> .8845 (expected). 24 h .8972 -> .9348, 10 min .8736 -> .9107,
  5 min .8687 -> .9027. By class (v4r): Advance -0.25, Presence .9602 -> .9442 (-1.60 [-2.19, -1.07]),
  Count -0.05, Yellow_Red +0.31, non-ATSPM .6913 -> .8941. Presence precision .8055 -> .9404.
- Phase (phase/score165.json): >= 30 min .9846 -> .9848 (+0.015 [-0.012, 0.041]); 5 min +0.05, 10 min -0.04 (noise).
- Lanes: lane count right 85.09 -> 85.08 %, lane right 84.07 -> 84.28 (noise). Setback Advance within 50 ft
  69.1 -> 68.9 % (-0.17 [-0.76, 0.41]).
- Health (h24_b, 14,943 dets, both sides distinct=False, no preempt table): 49 status changes;
  bad 317 -> 315, suspect 214 -> 201, watch 100 -> 92 (mostly long zones no longer flagged stuck on).
- 164 left out: Presence 82.9 -> 43.9 %, Other 10.4 -> 47.8. The 26 timing-false / not-drawn-long: prints
  (print_read_26_result.csv): 19 Presence (drawn 0-20 at the stop bar, timed 24-59 ft; 15 kept good radar
  zones also time 40-60 ft), 6 leave out (timed >= 55 ft with few held red arrivals, or not drawn),
  1 Other (13023 d32, box before a track, 140 ft; kept d31 the same kind).
## Lost good Presence (3-net seed majority, v4r1 rows excluded)
59 lost, 12 gained of 3,029. Prints: 26 label right (real losses: radar 13, video 10, loop 3), 1 label
wrong (01072 d10, loops under radar), 22 unclear, 10 not read. Radar losses are mostly 0-20 zones next to a
separate long zone in the same lane (R1, D10-12). 15 prints are not in cabinet/pdf (10 released-NEWTEST).
## Leave one district out (relabel165/lodo/score.json; trees + 3 nets refit without the district)
Function accuracy (v4r) old OOF / new OOF / new district-out: D01 89.1 / 92.4 / 91.7; D03 81.4 / 93.0 / 90.7;
D04 80.7 / 94.3 / 93.8; D05 84.0 / 91.3 / 91.8; D14 83.7 / 89.6 / 91.0. Relabelled Other still called
Presence with the district out: D01 13 %, D03 5.8, D04 3.7, D05 2.2, D14 5.0. Loops/video Presence with the
district out 88.8-100 %. D14 unmeasured radar Presence (28) 85.7 -> 50 %: the 14 not called Presence are 13 v4r1
block zones; 4 were already Other in the old model, so 10 changed: 9 v4r1 rows + 14035 d8 (now v4r1 Other).
## Locked key (labels only, nothing scored)
Same problem: 62 R2 + 7 D14 (14015 d2,4,6,8,10,12; 14075 d3) drawn-long radar Presence, plus 13 by
wording: 2B012 d2,8,16,22 (uncoded long, timed 63-111 ft); 2B416 d1,7,8,9,15,21,22,23 (long zone);
2B345 d18 (0-50 bike-lane zone). 2026-12-15, on the user's word: locked v4 = v3 + these 82 + 2B131 d10,11 -> Other
(52 had a truth, the rest stay unscored). Prints writing 0-20 (2B539 d7,8; 2C024 d5,6) stay Presence. No re-score.
165b (v4r2 = v4r1 + 19 print Presence + 13023 d31,32 Other): trees + stacker refit, networks kept (refit165.py, r2/score.json): on v4r2
production .8915, candidate .9301, refit .9308 (+0.07 [-0.01, 0.15]); Yellow_Red -0.45 [-0.89, -0.06], non-ATSPM +0.41 [0.15, 0.71].
## Status
165b released as 2.3.0 (2026-12-15). ODOT day 12-14, 16,968 detectors, old -> new: health status 66, phase 38, Presence -> Other 999. Old model: dc_work/previous_model_2.1.0_labels_v4q.
