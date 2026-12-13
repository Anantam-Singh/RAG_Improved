"""SQLite access shared by workspaces, accounts, jobs, rate limits and the change log.

Every database is opened in WAL mode (readers never wait for a writer) with a busy timeout (two API processes writing
at once wait instead of failing), and every connection is closed after use. This lets several API worker processes
share one database file on one machine; beyond one machine, point these at a server database.
"""
from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_ready: set[str] = set()
_lock = threading.Lock()


def _open(path: Path) -> sqlite3.Connection:
    c = sqlite3.connect(path, timeout=15)
    c.execute("PRAGMA busy_timeout=15000")
    c.execute("PRAGMA synchronous=NORMAL")      # safe with WAL: a power cut can lose the last commit, never corrupt
    c.execute("PRAGMA foreign_keys=ON")
    return c


def init(path: str | Path, schema: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    c = _open(path)
    try:
        c.execute("PRAGMA journal_mode=WAL")
        c.executescript(schema)
        c.commit()
    finally:
        c.close()
    with _lock:
        _ready.add(str(path))


@contextmanager
def connect(path: str | Path, rows: bool = True) -> Iterator[sqlite3.Connection]:
    """A connection that commits on success, rolls back on error, and is always closed."""
    c = _open(Path(path))
    if rows:
        c.row_factory = sqlite3.Row
    try:
        with c:
            yield c
    finally:
        c.close()
