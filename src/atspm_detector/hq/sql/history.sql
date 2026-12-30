{# 2026-12-29: the vehicle detectors' own past for the judge (health(history=(counts, logged))), read once: the days before each
   signal's window (hq_wall), at most PAST_DAYS of them, without the days in hol (holidays) -> past (a detector's day with
   counts: c[k + 1] = its counts before hour k, 0-24), pday (a signal's day on which any detector counted: g the same of the
   15-minute bins it logged), pgone, pmax (a detector's most counts in one of the days, those in hol too).
   Context: counts, logged (tables or views), hol, days, replaced (None, or the limits health_duckdb.REPLACED). #}
{% macro cum(agg, x, h) %}[{% for k in range(24) %}coalesce({{ agg }}({{ x }}) FILTER ({{ h }} < {{ k }}), 0), {% endfor %}{{ agg }}({{ x }})]::FLOAT[]{% endmacro %}
-- @step pcall
SELECT w.DeviceId, p.Detector::INT AS det, epoch_us(p.TimeStamp::TIMESTAMP) // 86400000000 AS d,
       {{ cum('sum', 'p.Total', 'hour(p.TimeStamp::TIMESTAMP)') }} AS c
FROM {{ counts }} p JOIN hq_wall w ON CAST(w.DeviceId AS VARCHAR) = CAST(p.DeviceId AS VARCHAR)
WHERE p.Total > 0 AND p.TimeStamp::TIMESTAMP < make_timestamp(w.s_ns // 1000)
  AND p.TimeStamp::TIMESTAMP >= make_timestamp((w.s_ns // 86400000000000 - {{ days }}) * 86400000000)
GROUP BY w.DeviceId, det, d
-- @step pmax
SELECT DeviceId, det, max(c[25]) AS n FROM hq_pcall GROUP BY DeviceId, det
-- @step pcnt
SELECT * FROM hq_pcall{% if hol %} WHERE d NOT IN {{ hol|intlist }}{% endif %}

-- @step pday
SELECT l.DeviceId, l.d, isodow(make_timestamp(l.d * 86400000000)) >= 6 AS wk, {{ cum('count', 'l.q', 'l.h') }} AS g
FROM (SELECT DISTINCT w.DeviceId, epoch_us(p.TimeStamp::TIMESTAMP) // 86400000000 AS d, hour(p.TimeStamp::TIMESTAMP) AS h,
             epoch_us(p.TimeStamp::TIMESTAMP) // 900000000 AS q
      FROM {{ logged }} p JOIN hq_wall w ON CAST(w.DeviceId AS VARCHAR) = CAST(p.DeviceId AS VARCHAR)
      WHERE p.TimeStamp::TIMESTAMP < make_timestamp(w.s_ns // 1000)
        AND p.TimeStamp::TIMESTAMP >= make_timestamp((w.s_ns // 86400000000000 - {{ days }}) * 86400000000)) l
SEMI JOIN hq_pcnt c ON c.DeviceId = l.DeviceId AND c.d = l.d
GROUP BY l.DeviceId, l.d
{# a detection replacement inside the past: its days up to and with that day are another detection's -> prep (its last day) #}
-- @step prep
{% if replaced %}
SELECT f.DeviceId, max(f.d) AS d FROM (
  SELECT DeviceId, d FROM (SELECT DeviceId, det, min(d) AS d, arg_min(c[25], d) AS n FROM hq_pcnt GROUP BY DeviceId, det)
  WHERE n >= {{ replaced['counts'] }} GROUP BY DeviceId, d HAVING count(*) >= {{ replaced['numbers'] }}) f
WHERE (SELECT count(*) FROM hq_pday p WHERE p.DeviceId = f.DeviceId AND p.d < f.d AND p.g[25] >= 80) >= {{ replaced['days'] }}
GROUP BY f.DeviceId
{% else %}
SELECT DeviceId, 0::BIGINT AS d FROM hq_wall WHERE false
{% endif %}
{# the numbers that stopped with it; an ON of theirs from before the end of that day is no held call (upto, epoch ns) #}
-- @step pgone
SELECT c.DeviceId, c.det, (any_value(p.d) + 1) * 86400000000000 AS upto FROM hq_pcnt c JOIN hq_prep p ON p.DeviceId = c.DeviceId
GROUP BY c.DeviceId, c.det HAVING min(c.d) < any_value(p.d) AND max(c.d) <= any_value(p.d)
-- @step past
SELECT c.* FROM hq_pcnt c LEFT JOIN hq_prep p ON p.DeviceId = c.DeviceId WHERE p.d IS NULL OR c.d > p.d
