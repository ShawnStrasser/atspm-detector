{# 2026-12-29 (options own_usual, holiday_usual, replaced; only with a past: judge/past.sql): the low-count claims that are no
   fault leave the checks here, after every silence and count drop is known -> xf (src without them), silok / mhok / lvok
   (silall, mhrun, lvr without them), s1o (the stage-1 rows of the detectors without a known function).
   own_usual: a detector keeping >= OWN.share of its own usual, or whose usual there is under OWN.counts, is not failing.  Its
   usual: for each calendar day of the claim the median of its counts at those same hours over its past days of the same type
   (weekday / weekend; holiday_usual: on a holiday or the day before one the lower of the two), the days it was itself broken
   (under OWN.broken x their median) left out; >= OWN.days such days, logged there.  It only ever excuses, and never
     - a detector with no usual to speak of (a median day under OWN.dead counts and under a quarter of the window's day): dead
       for weeks, it is judged by its mates as before
     - a claim about the night on a detector whose past nights are short of its phase mates' by the suspect limit too (oblind)
   replaced: at a signal whose detection was replaced in the window, silences that start or end within an hour of it, those of a new
   number from before it counted, and every comparison across it (of nights with days too); its past says nothing of what follows it. #}
{% import "_lib.sql" as lib with context %}
{# the list l (values before hour 0 .. 24) at hour h, straight between the hours #}
{% macro at(l, h) %}({{ l }}[floor({{ h }})::INT + 1] + ({{ h }} - floor({{ h }})) * ({{ l }}[least(floor({{ h }})::INT + 2, 25)] - {{ l }}[floor({{ h }})::INT + 1])){% endmacro %}
{% macro bin(h) %}((h.hid0 + {{ h }}) * {{ NSH }} - w.s_ns) // {{ NS5 }}{% endmacro %}
{% set mhd = opt['mate_drop'] %}
{% set s1 = '(SELECT * REPLACE (status_u AS status, hs_u AS hs, s_dropout_u AS s_dropout, s_stuck_u AS s_stuck) FROM stage1)' if opt['no_recovery_cap'] else 'stage1' %}
{# the claims, in 5-min bins of the window: s every silence, x the worst one, e the count drop (from its hour to its end), l its low
   hours, m the runs against the phase mates, n the nights (one claim, a row for each night); k tells those of a kind apart #}
-- @step oc mat
SELECT c.dev, c.det, c.kd, c.k, greatest(c.a, 0)::BIGINT AS a, least(c.z, w.nb5)::BIGINT AS z FROM (
{% if opt['all_silences'] %}
  SELECT dev, det, 's' AS kd, a AS k, a, z FROM silall WHERE lam >= 30
  UNION ALL
{% endif %}
  SELECT dev, det, 'x' AS kd, 0 AS k, drop_b0 AS a, drop_b1 AS z FROM {{ src }} WHERE drop_b1 > drop_b0 AND drop_lam >= 30{{ ' AND NOT ph_lock' if opt['phase_drop'] else '' }}
  UNION ALL SELECT x.dev, x.det, 'e', 0, (epoch_ns(x.drop_t) - w.s_ns) // {{ NS5 }}, coalesce((epoch_ns(x.drop_t2) - w.s_ns) // {{ NS5 }}, w.nb5)
  FROM {{ src }} x JOIN win w USING (dev) JOIN limits l USING (dev, det) WHERE x.drop_t IS NOT NULL AND x.geh_drop >= l.lim_level
{% if opt['drop_end'] %}
  UNION ALL SELECT u.dev, u.det, 'l', u.ja, {{ bin('u.ja') }}, {{ bin('u.jz') }}
  FROM lvr u JOIN {{ src }} x USING (dev, det) JOIN limits l USING (dev, det) JOIN win w USING (dev)
  JOIN (SELECT dev, min(hid) AS hid0 FROM hix GROUP BY dev) h USING (dev) WHERE x.geh_drop >= l.lim_level
{% endif %}
{% if mhd %}
  UNION ALL SELECT u.dev, u.det, 'm', u.a, (u.a * {{ NSH }} - w.s_ns) // {{ NS5 }}, (u.z * {{ NSH }} - w.s_ns) // {{ NS5 }}
  FROM mhrun u JOIN win w USING (dev) WHERE u.kind = 'drop' AND u.rgeh >= {{ M['geh'][0]|dbl }}
{% endif %}
  UNION ALL SELECT x.dev, x.det, 'n', 0, (n.a - w.s_ns) // {{ NS5 }}, (n.z - w.s_ns) // {{ NS5 }}
  FROM (SELECT x.dev, x.det FROM {{ src }} x JOIN limits l USING (dev, det) WHERE x.geh_night >= l.lim_night_drop
        UNION ALL SELECT dev, det FROM {{ s1 }} s ANTI JOIN xbase USING (dev, det) WHERE s_night_drop > 0) x
  JOIN ({{ lib.nights(21, 29) }}) n USING (dev) JOIN win w USING (dev)
  UNION ALL SELECT dev, det, 'x', 0, drop_b0, drop_b1 FROM {{ s1 }} s ANTI JOIN xbase USING (dev, det) WHERE s_dropout > 0 AND drop_b1 > drop_b0
  UNION ALL SELECT s.dev, s.det, 'e', 0, s.level_b, w.nb5 FROM {{ s1 }} s ANTI JOIN xbase USING (dev, det) JOIN win w USING (dev) WHERE s.s_level > 0) c
JOIN win w USING (dev) WHERE least(c.z, w.nb5) > greatest(c.a, 0)
-- @step ocn mat
SELECT c.dev, c.det, c.kd, c.k, min(c.a) AS a, max(c.z) AS z, sum(kz.cn - ka.cn) AS m
FROM oc c JOIN k5 ka ON ka.dev = c.dev AND ka.det = c.det AND ka.k = c.a JOIN k5 kz ON kz.dev = c.dev AND kz.det = c.det AND kz.k = c.z
GROUP BY c.dev, c.det, c.kd, c.k
{% if opt['own_usual'] %}
{# each claim cut at midnight: its calendar days d, hours h0 to h1 #}
-- @step ocp mat
SELECT c.dev, c.det, c.kd, c.k, u.d, greatest(c.t0 - u.d * 24, 0) AS h0, least(c.t1 - u.d * 24, 24) AS h1,
       isodow(make_timestamp(u.d * 86400000000)) >= 6 AS wk, {{ 'u.d IN ' ~ (HOL|intlist) if HOL else 'false' }} AS hol
FROM (SELECT c.*, (w.s_ns + c.a * {{ NS5 }}) / {{ NSH }}::DOUBLE AS t0, (w.s_ns + c.z * {{ NS5 }}) / {{ NSH }}::DOUBLE AS t1 FROM oc c JOIN win w USING (dev)) c,
     unnest(range(floor(c.t0 / 24)::BIGINT, ceil(c.t1 / 24)::BIGINT)) AS u(d)
{# its counts in those hours on each past day of the type, their median, and the claim's usual (n: its days that have one) #}
-- @step ocu mat
SELECT * FROM (
WITH v AS (SELECT p.dev, p.det, p.kd, p.k, p.d, p.h0, y.wk, coalesce({{ at('q.c', 'p.h1') }} - {{ at('q.c', 'p.h0') }}, 0) AS v
           FROM ocp p JOIN opday y ON y.dev = p.dev AND (p.hol OR y.wk = p.wk)
                AND {{ at('y.g', 'p.h1') }} - {{ at('y.g', 'p.h0') }} >= {{ (4 * OWN['cover'])|dbl }} * (p.h1 - p.h0)
           LEFT JOIN opast q ON q.dev = p.dev AND q.det = p.det AND q.d = y.d),
u AS (SELECT dev, det, kd, k, d, h0, wk, median(v) FILTER (v >= {{ OWN['broken']|dbl }} * q) AS u
      FROM (SELECT *, median(v) OVER (PARTITION BY dev, det, kd, k, d, h0, wk) AS q FROM v)
      GROUP BY dev, det, kd, k, d, h0, wk HAVING count(*) >= {{ OWN['days'] }}),
m AS (SELECT dev, det, kd, k, d, h0, min(u) AS u FROM u GROUP BY dev, det, kd, k, d, h0)
SELECT dev, det, kd, k, sum(u) AS us, count(*) AS n FROM m GROUP BY dev, det, kd, k)
{# no usual to speak of: dead for most of the past, counting in the window #}
-- @step odead mat
SELECT s.dev, s.det FROM (SELECT DISTINCT dev, det FROM oc) c JOIN dstat s USING (dev, det) JOIN sig0 g USING (dev) JOIN opday y USING (dev)
LEFT JOIN opast q ON q.dev = s.dev AND q.det = s.det AND q.d = y.d WHERE y.g[25] >= 80
GROUP BY s.dev, s.det HAVING median(coalesce(q.c[25], 0)) < least({{ OWN['dead']|dbl }}, 0.25 * any_value(s.n_on) * 288 / greatest(any_value(g.n_cov), 1))
{# its past nights (21-05) against its phase mates' (none: the rest of the signal) at its own share of their days (07-19), as the night
   check does in the window: short by its suspect limit = it was missing them then too #}
-- @step oblind mat
SELECT * FROM (
WITH t AS (SELECT q.dev, q.det, sum(q.c[6] + q.c[25] - q.c[22]) AS nt, sum(q.c[20] - q.c[8]) AS dy, any_value(p.ph) AS ph
           FROM opast q JOIN opday y ON y.dev = q.dev AND y.d = q.d JOIN p1ph p ON p.dev = q.dev AND p.det = q.det
           WHERE y.g[25] >= 80 GROUP BY q.dev, q.det),
h AS (SELECT dev, 8 * count(*) AS h FROM opday WHERE g[25] >= 80 GROUP BY dev),
r AS (SELECT a.dev, a.det, any_value(a.nt) AS nt, any_value(a.dy) AS dy, coalesce(sum(b.dy) FILTER (b.ph = a.ph), 0) > 0 AS same,
             sum(b.nt) FILTER (b.ph = a.ph) AS pn, sum(b.dy) FILTER (b.ph = a.ph) AS pd, sum(b.nt) AS sn, sum(b.dy) AS sd
      FROM t a JOIN t b ON b.dev = a.dev AND b.det <> a.det GROUP BY a.dev, a.det)
SELECT r.dev, r.det FROM r JOIN h USING (dev)
WHERE {{ lib.sgeh('r.nt / h.h', 'r.dy * (CASE WHEN r.same THEN r.pn / r.pd ELSE r.sn / greatest(r.sd, 1) END) / h.h') }} >= {{ LJ['night_geh'][0]|dbl }})
{% endif %}
{# the claims that are no fault #}
-- @step ocx mat
SELECT c.dev, c.det, c.kd, c.k FROM ocn c
{% if opt['own_usual'] %}
LEFT JOIN ocu u USING (dev, det, kd, k)
LEFT JOIN (SELECT dev, det, kd, k, count(*) AS n,
                  sum(least(h1, 5) - least(h0, 5) + greatest(h1, 21) - greatest(h0, 21)) / sum(h1 - h0) AS nf FROM ocp GROUP BY dev, det, kd, k) p USING (dev, det, kd, k)
{% endif %}
{% if opt['replaced'] %}
LEFT JOIN rep r ON r.dev = c.dev LEFT JOIN rnew f ON f.dev = r.dev AND f.det = c.det
{% endif %}
WHERE {% if opt['own_usual'] %}(coalesce(u.n = p.n AND (u.us < {{ OWN['counts'] }} OR c.m >= {{ OWN['share']|dbl }} * u.us), false)
       AND NOT EXISTS (SELECT 1 FROM odead d WHERE d.dev = c.dev AND d.det = c.det)
       AND NOT (p.nf >= 0.8 AND EXISTS (SELECT 1 FROM oblind b WHERE b.dev = c.dev AND b.det = c.det)){{ ' AND NOT coalesce(c.z > r.b, false)' if opt['replaced'] else '' }}){% endif %}

{% if opt['replaced'] %}
   {{ 'OR ' if opt['own_usual'] else '' }}(r.dev IS NOT NULL AND (c.kd NOT IN ('s', 'x') OR abs(c.a - r.b) <= 12 OR abs(c.z - r.b) <= 12 OR coalesce(c.a < f.b, false)))
{% endif %}

{% set no = 'NOT EXISTS (SELECT 1 FROM ocx o WHERE o.dev = u.dev AND o.det = u.det AND o.kd = ' %}
{% if opt['all_silences'] %}
-- @step silok mat
SELECT u.* FROM silall u WHERE {{ no }}'s' AND o.k = u.a)
{% endif %}
{% if opt['drop_end'] %}
-- @step lvok mat
SELECT u.* FROM lvr u WHERE {{ no }}'l' AND o.k = u.ja)
{% endif %}
{% if mhd or opt['count_rise'] %}
-- @step mhok mat
SELECT u.* FROM mhrun u WHERE (u.kind <> 'drop' OR {{ no }}'m' AND o.k = u.a)){% if opt['replaced'] %} AND NOT EXISTS (SELECT 1 FROM rep r WHERE r.dev = u.dev){% endif %}

{% endif %}
{# the detectors with a claim taken away, each with the longest-expected silence left (none: no silence); e: no low hours left (none known: the
   drop as a whole is excused).  One whose worst silence lay in a hold is told no other in its place, as before.  A detector whose worst silence goes is not told busy at night in its place (tod_z: that check stood back for it) #}
-- @step ocd mat
SELECT d.dev, d.det, d.x, d.n, coalesce(l.gone, d.e) AS e, coalesce(s.lam, 0.0) AS lam, coalesce(s.a, -1) AS a, coalesce(s.z, -1) AS z
FROM (SELECT dev, det, bool_or(kd = 'x') AS x, bool_or(kd = 'n') AS n, bool_or(kd = 'e') AS e FROM ocx GROUP BY dev, det) d
LEFT JOIN {% if opt['drop_end'] %}(SELECT u.dev, u.det, count(v.ja) = 0 AS gone FROM lvr u LEFT JOIN lvok v USING (dev, det, ja) GROUP BY u.dev, u.det){% else %}(SELECT NULL::INT AS dev, NULL::INT AS det, false AS gone WHERE false){% endif %} l USING (dev, det)
LEFT JOIN {% if opt['all_silences'] %}(SELECT dev, det, a, z, lam FROM silok WHERE lam >= 30 QUALIFY row_number() OVER (PARTITION BY dev, det ORDER BY round(lam, 6) DESC, a) = 1){% else %}(SELECT NULL::INT AS dev, NULL::INT AS det, 0 AS a, 0 AS z, 0.0 AS lam WHERE false){% endif %} s USING (dev, det)
{% set sil %}CASE WHEN c.x THEN c.lam ELSE x.drop_lam END AS drop_lam, CASE WHEN c.x THEN c.a ELSE x.drop_b0 END AS drop_b0,
         CASE WHEN c.x THEN c.z ELSE x.drop_b1 END AS drop_b1,
         CASE WHEN c.x AND NOT x.drop_in_stuck THEN {{ lib.sc1('c.lam', '30.0', '100.0') }} ELSE x.s_dropout END AS s_dropout{% endset %}
-- @step xf mat
SELECT x.* REPLACE ({{ sil }},
         CASE WHEN c.n THEN 0.0 ELSE x.geh_night END AS geh_night, CASE WHEN c.e THEN 0.0 ELSE x.geh_drop END AS geh_drop
{% if opt['signal_silent'] %}         , x.sig_silent AND NOT coalesce(c.x, false) AS sig_silent
{% endif %}
{% if opt['phase_drop'] %}         , x.ph_drop AND NOT coalesce(c.x, false) AS ph_drop
{% endif %}
{% if mhd %}         , CASE WHEN k.m THEN b.hours ELSE x.md_h END AS md_h, CASE WHEN k.m THEN b.rgeh ELSE x.md_geh END AS md_geh,
         CASE WHEN k.m THEN b.M / greatest(b.E, 1e-9) ELSE x.md_r END AS md_r, CASE WHEN k.m THEN b.a ELSE x.md_a END AS md_a, CASE WHEN k.m THEN b.z ELSE x.md_z END AS md_z,
         CASE WHEN k.m THEN b.M / (b.z - b.a) ELSE x.md_own END AS md_own, CASE WHEN k.m THEN b.E / (b.z - b.a) ELSE x.md_exp END AS md_exp
{% endif %}
{% if opt['replaced'] and (mhd or opt['count_rise']) %}         , CASE WHEN r.dev IS NULL THEN x.mr_h END AS mr_h
{% endif %}
         , CASE WHEN {{ 'r.dev IS NULL AND ' if opt['replaced'] else '' }}NOT coalesce(c.x, false) THEN x.tod_z END AS tod_z
{% if opt['replaced'] %}         , x.flat AND r.dev IS NULL AS flat
{% if opt['no_daily_pattern'] and opt['flat_busier_busy'] %}         , x.flat_nb AND r.dev IS NULL AS flat_nb
{% endif %}
{% endif %})
FROM {{ src }} x LEFT JOIN ocd c USING (dev, det)
{% if mhd %}
LEFT JOIN (SELECT u.dev, u.det, true AS m FROM mhrun u ANTI JOIN mhok v USING (dev, det, kind, a) WHERE u.kind = 'drop' GROUP BY u.dev, u.det) k USING (dev, det)
LEFT JOIN ({{ lib.best_drop('mhok') }}) b USING (dev, det)
{% endif %}
{% if opt['replaced'] %}
LEFT JOIN rep r USING (dev)
{% endif %}
-- @step s1o mat
SELECT s.* REPLACE ({% if opt['no_recovery_cap'] %}CASE WHEN s.n_on < 20 AND s.s_stuck = 0 THEN 'not_enough_data' WHEN s.hs < 0.25 THEN 'bad' WHEN s.hs < 0.70 THEN 'suspect' ELSE 'ok' END{% else %}CASE WHEN s.hs < 0.25 THEN 'bad' WHEN s.hs < 0.70 THEN 'suspect' WHEN s.n_on < 20 THEN 'not_enough_data' ELSE 'ok' END{% endif %} AS status)
FROM (SELECT x.* REPLACE ((1 - coalesce(x.s_dropout, 0)) * (1 - x.s_stuck) * (1 - coalesce(x.s_night_drop, 0)) * (1 - coalesce(x.s_level, 0)) AS hs)
      FROM (SELECT x.* REPLACE ({{ sil }}, CASE WHEN c.n THEN 0.0 ELSE x.s_night_drop END AS s_night_drop, CASE WHEN c.e THEN 0.0 ELSE x.s_level END AS s_level)
            FROM {{ s1 }} x LEFT JOIN ocd c USING (dev, det)) x) s
