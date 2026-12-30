{# 2026-12-29: each detector's own past before the window (health(history=); hq/sql/history.sql makes the two tables) -> opday
   (a day d of a signal: wk weekend, g the quarter-hours it logged before each hour), opast (a detector's day with counts: c its
   counts before each hour).  Option replaced: >= REPL.numbers detector numbers with no count in the >= REPL.days days before
   that start counting on one day = the detection was replaced -> rep (one row per signal: its day, the new numbers n, the 5-min bin
   b they started in), rnew (the new numbers, each with its first bin), rgn (the numbers used before: an ON begun by s, ns
   from the window start, and still open is the old wiring's, not a held call; the replacements before the window are in @PGONE@). #}
-- @step opday mat
SELECT w.dev, p.d, p.wk, p.g FROM @PDAY@ p JOIN win w ON w.DeviceId = p.DeviceId
-- @step opast mat
SELECT w.dev, p.det, p.d, p.c FROM @PAST@ p JOIN win w ON w.DeviceId = p.DeviceId
{% if opt['replaced'] %}
-- @step rnew mat
SELECT dev, det, b, d, n FROM (
  SELECT f.dev, f.det, f.b, f.d, count(*) OVER (PARTITION BY f.dev, f.d) AS n
  FROM (SELECT x.dev, x.det, min(x.b) AS b, min(w.s_ns + x.b * {{ NS5 }}) // {{ DAYNS }} AS d
        FROM d5 x JOIN win w USING (dev) WHERE x.non > 0 GROUP BY x.dev, x.det HAVING sum(x.non) >= {{ REPL['counts'] }}) f
  JOIN (SELECT dev FROM opday WHERE g[25] >= 80 GROUP BY dev HAVING count(*) >= {{ REPL['days'] }}) p USING (dev)
  WHERE NOT EXISTS (SELECT 1 FROM opast o WHERE o.dev = f.dev AND o.det = f.det))
WHERE n >= {{ REPL['numbers'] }} QUALIFY rank() OVER (PARTITION BY dev ORDER BY n DESC, d) = 1
{# the time: the first number of the earliest {{ REPL['numbers'] }} that started within an hour; not at the window's very start (what ran
   before it is then not known) #}
-- @step rep mat
SELECT dev, any_value(d) AS d, any_value(n) AS n, coalesce(min(b) FILTER (k >= {{ REPL['numbers'] }}), min(b)) AS b FROM (
  SELECT dev, d, n, b, count(*) OVER (PARTITION BY dev ORDER BY b RANGE BETWEEN CURRENT ROW AND 12 FOLLOWING) AS k FROM rnew)
GROUP BY dev HAVING coalesce(min(b) FILTER (k >= {{ REPL['numbers'] }}), min(b)) >= 12
-- @step rgn mat
SELECT r.dev, o.det, (r.b + 12) * {{ NS5 }} AS s FROM rep r JOIN (SELECT DISTINCT dev, det FROM opast) o USING (dev)
UNION ALL SELECT w.dev, g.det, g.upto - w.s_ns FROM @PGONE@ g JOIN win w ON w.DeviceId = g.DeviceId
{% endif %}
