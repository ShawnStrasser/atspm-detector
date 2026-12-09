"""The window's events as a table: a view or file list is copied once before the checks join on it.

DuckDB plans each join from its inputs' row-count estimates.  A view over parquet files has no counts of its own; an
empty file among them (hours of a window the download held nothing for) made DuckDB estimate the whole view at zero rows,
so the flash filter and each group's join built their hash tables from every event of the window instead of the few
flash periods and signals: on 2026-12-08 (5 empty files, 412M events, 3 days) the ped health ran for hours instead of
minutes.  A table has true counts.  Copied with a plain scan (no join reads the view), the events then get the
same plans whatever the files hold, and the files are read once, not once per step and group.

    is_table(con, name)                 the name is a table (base or temporary) of the connection, not a view
    local_events(con, events_table)     context manager -> a table of the events (the table itself when it is one)
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

PREFIX = "lc_"
_NAME = re.compile(r'^(?:("[^"]+"|\w+)\.){0,2}("[^"]+"|\w+)$')


def is_table(con, name: str) -> bool:
    """True when `name` ([catalog.][schema.]table) is a table of `con`, not a view, a registered DataFrame or a query."""
    if not _NAME.match(name.strip()):
        return False
    parts = [p.strip('"') for p in re.findall(r'"[^"]+"|\w+', name)]
    where, args = ["table_name = ?"], [parts[-1]]
    if len(parts) == 2:         # schema.table or catalog.table
        where.append("(schema_name = ? OR database_name = ?)")
        args += [parts[0], parts[0]]
    if len(parts) == 3:
        where.append("database_name = ? AND schema_name = ?")
        args += [parts[0], parts[1]]
    return con.execute(f"SELECT count(*) FROM duckdb_tables() WHERE {' AND '.join(where)}", args).fetchall()[0][0] > 0


@contextmanager
def local_events(con, events_table: str):
    """A table of `events_table`'s rows for the length of the block: `events_table` itself when it is a table; else its
    rows copied once (every column and row, in its order) into a DuckDB file under the connection's temp_directory (the
    system temp folder when that is not an absolute path), removed when the block ends."""
    if is_table(con, events_table):
        yield events_table
        return
    tdir = con.execute("SELECT current_setting('temp_directory')").fetchall()[0][0] or ""
    base = tdir if os.path.isabs(tdir) else tempfile.gettempdir()
    os.makedirs(base, exist_ok=True)
    jd = tempfile.mkdtemp(prefix="atspm_events_", dir=base)
    db = f"{PREFIX}{Path(jd).name.rsplit('_', 1)[-1].lower()}"
    db = re.sub(r"\W", "_", db)
    attached = False
    try:
        con.execute(f"ATTACH '{Path(jd).as_posix()}/events.duckdb' AS {db}")
        attached = True
        con.execute(f"CREATE TABLE {db}.events AS SELECT * FROM {events_table}")
        yield f"{db}.events"
    finally:
        if attached:
            con.execute(f"DETACH {db}")
        shutil.rmtree(jd, ignore_errors=True)
