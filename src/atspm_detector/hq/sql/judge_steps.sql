{# The steps from the store's rows to the outputs (design 3.1), a batch run and a judge on a store alike: the store's rows
   read back, finalize at the window end, the judge on the adapters -- 5-min bins, stage 1, the measures, the assembled
   table and its verdict, the outputs. #}
{% import "judge/verdict.sql" as vd with context %}
{% import "judge/signal_silent.sql" as ss with context %}
{% import "judge/phase_drop.sql" as pd with context %}
{% import "judge/silent_held.sql" as sh with context %}
{% import "adapters.sql" as ad with context %}
{% include "store_read.sql" %}
{% include "finalize.sql" %}
{{ ad.cov5() }}
{% if PAST %}
{% include "judge/past.sql" %}
{% endif %}
{{ ad.dets() }}
{% include "judge/bins.sql" %}
{% include "judge/stage1.sql" %}
{% include "judge/measures.sql" %}
{% include "judge/held_on.sql" %}
{% include "judge/hourly.sql" %}
{% if opt['drop_end'] %}
{% include "judge/low_runs.sql" %}
{% endif %}
{% include "judge/spiky.sql" %}
{% include "judge/holds.sql" %}
{% if opt['mate_drop'] or opt['count_rise'] %}
{% include "judge/mate_hours.sql" %}
{% endif %}
{% include "judge/assemble.sql" %}
{# the signal-wide checks rewrite the silence of xfa -> (xfs ->) xf; with a past, own_usual.sql then leaves out what is no
   fault; last, unused_inputs (2026-12-30, 2B024 det 33: dead for months, no phase): an input with no phase in the detectors table that never reached
   UNUSED counts in a day of the past is not judged (-> xf, the detectors the verdict and the outputs see).  One with a phase always is: a
   stuck detector has almost no counts either.  No past of the signal at all: judged #}
{% set snh = opt['silent_not_held'] %}
{% set last = 'xfu' if UN else 'xf' %}
{% set xe = 'xfo' if XC else last %}
{% if opt['signal_silent'] %}
{{ ss.signal_silent('xfa', 'xfs' if opt['phase_drop'] else 'xfh' if snh else xe) }}
{% endif %}
{% if opt['phase_drop'] %}
{{ pd.phase_drop('xfs' if opt['signal_silent'] else 'xfa', 'xfh' if snh else xe) }}
{% endif %}
{% if snh %}
{{ sh.silent_held('xfh' if opt['signal_silent'] or opt['phase_drop'] else 'xfa', xe) }}
{% endif %}
{% if XC %}
{% set src = xe if snh or opt['signal_silent'] or opt['phase_drop'] else 'xfa' %}
{% include "judge/own_usual.sql" %}
{% endif %}
{% if UN %}
-- @step unused mat
SELECT d.dev, d.det FROM dets d JOIN win w USING (dev) LEFT JOIN dcl c USING (dev, det)
WHERE c.ph IS NULL AND EXISTS (SELECT 1 FROM @PMAX@ p WHERE p.DeviceId = w.DeviceId)
  AND NOT EXISTS (SELECT 1 FROM @PMAX@ p WHERE p.DeviceId = w.DeviceId AND p.det = d.det AND p.n >= {{ UNUSED }})
-- @step xf mat
SELECT x.* FROM {{ last if XC or snh or opt['signal_silent'] or opt['phase_drop'] else 'xfa' }} x ANTI JOIN unused USING (dev, det)
{% endif %}
{% if opt['lane_closure'] %}
{% include "judge/closure.sql" %}
{{ vd.verdict('fin', 'xfc', true) }}
{% else %}
{{ vd.verdict('fin', 'xf') }}
{% endif %}
{% include "judge/outputs.sql" %}
{% if periods %}
{% include "judge/periods.sql" %}
{% endif %}
{% include "judge/final.sql" %}
