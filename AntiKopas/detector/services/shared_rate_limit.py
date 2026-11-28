"""Short SQLite transactions shared by workers on one host."""

import sqlite3
import time
from contextlib import closing

from .snapshot_path import private_snapshot_path


def update_slot(key, interval, *, cooldown=None):
    path = private_snapshot_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not path.exists():
        path.touch(mode=0o600, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=2)) as connection, connection:
        connection.execute("PRAGMA auto_vacuum = FULL")
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS semantic_scholar_slots "
            "(identity TEXT PRIMARY KEY, next_at REAL NOT NULL)"
        )
        now = time.time()
        connection.execute("DELETE FROM semantic_scholar_slots WHERE next_at <= ?", (now,))
        row = connection.execute(
            "SELECT next_at FROM semantic_scholar_slots WHERE identity = ?", (key,),
        ).fetchone()
        next_at = row[0] if row else now
        if cooldown is None and next_at > now:
            return next_at - now
        next_at = max(next_at, now + (interval if cooldown is None else cooldown))
        connection.execute(
            "INSERT INTO semantic_scholar_slots VALUES (?, ?) "
            "ON CONFLICT(identity) DO UPDATE SET next_at = excluded.next_at",
            (key, next_at),
        )
    return 0
