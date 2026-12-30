"""The days traffic is unlike a usual weekday (health option holiday_usual): the US federal holidays with their observed days, the day after
Thanksgiving, and 12/24 to 1/1.  A caller with other holidays passes its own dates (health(holidays=))."""
from __future__ import annotations

import pandas as pd

FIXED = ((1, 1), (6, 19), (7, 4), (11, 11), (12, 25))
# month, weekday (Monday 0), which of the month (-1: the last)
MOVING = ((1, 0, 3), (2, 0, 3), (5, 0, -1), (9, 0, 1), (10, 0, 2), (11, 3, 4))
EPOCH = pd.Timestamp("1970-01-01")
DAY = pd.Timedelta(days=1)


def _year(y: int) -> set:
    out = {pd.Timestamp(y, 12, d) for d in range(24, 32)} | {pd.Timestamp(y, 1, 1)}
    for m, d in FIXED:
        t = pd.Timestamp(y, m, d)
        out |= {t, t - DAY if t.weekday() == 5 else t + DAY if t.weekday() == 6 else t}    # observed: Friday, Monday
    for m, wd, n in MOVING:
        days = [t for t in pd.date_range(pd.Timestamp(y, m, 1), periods=31) if t.month == m and t.weekday() == wd]
        out.add(days[n if n < 0 else n - 1])
    thanksgiving = max(t for t in out if t.month == 11 and t.weekday() == 3 and t.day >= 22)
    return out | {thanksgiving + DAY}


def holiday_days(first: int, last: int, dates=None) -> list:
    """the holidays from day `first` to day `last` (days since 1970-01-01, both in), as such days.  dates: the caller's own list."""
    a, z = EPOCH + first * DAY, EPOCH + last * DAY
    days = {pd.Timestamp(d).normalize() for d in dates} if dates is not None else {t for y in range(a.year, z.year + 1) for t in _year(y)}
    return sorted((t - EPOCH).days for t in days if a <= t <= z)
