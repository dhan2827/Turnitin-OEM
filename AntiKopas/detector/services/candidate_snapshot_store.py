"""Private persistent storage for complete candidate lists (no document text or scores)."""

import json
import logging
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass

from django.conf import settings
from .snapshot_path import private_snapshot_path


logger = logging.getLogger("detector.academic_search")


@dataclass
class CandidateSnapshot:
    created_at: float
    sources: list
    stats: dict

    def is_fresh(self):
        ttl = settings.ACADEMIC_CANDIDATE_SNAPSHOT_TTL_SECONDS
        if not self.sources:
            ttl = min(ttl, settings.ACADEMIC_SEARCH_EMPTY_TTL_SECONDS)
        return 0 <= time.time() - self.created_at < ttl

    def can_fallback(self):
        max_age = settings.ACADEMIC_CANDIDATE_SNAPSHOT_STALE_MAX_AGE_SECONDS
        if not self.sources:
            # Empty searches are valid, but should not suppress useful retries for days.
            max_age = min(max_age, settings.ACADEMIC_SEARCH_EMPTY_TTL_SECONDS)
        return 0 <= time.time() - self.created_at < max_age


def read_candidate_snapshot(key):
    try:
        path = private_snapshot_path()
        if not path.is_file():
            return None
        with closing(sqlite3.connect(path, timeout=2)) as connection:
            if not connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'snapshots'"
            ).fetchone():
                return None
            row = connection.execute(
                "SELECT created_at, payload FROM snapshots WHERE key = ?", (key,),
            ).fetchone()
        if row is not None:
            created_at, payload = row
            sources, stats = json.loads(payload)
            if isinstance(sources, list) and isinstance(stats, dict) and stats.get("search_partial") is False:
                return CandidateSnapshot(created_at, sources, stats)
    except (OSError, sqlite3.Error, ValueError, TypeError) as error:
        logger.warning("candidate_snapshot_read_failed exception=%s", type(error).__name__)
    return None


def _prune(connection, *, incoming_bytes=0, incoming_entries=0):
    now = time.time()
    ttl = settings.ACADEMIC_CANDIDATE_SNAPSHOT_TTL_SECONDS
    stale = settings.ACADEMIC_CANDIDATE_SNAPSHOT_STALE_MAX_AGE_SECONDS
    complete_retention = max(ttl, stale) if ttl else 0
    empty_retention = min(max(ttl, stale), settings.ACADEMIC_SEARCH_EMPTY_TTL_SECONDS) if ttl else 0
    expired = connection.execute(
        "DELETE FROM snapshots WHERE (has_sources = 1 AND created_at <= ?) "
        "OR (has_sources = 0 AND created_at <= ?)",
        (now - complete_retention, now - empty_retention),
    ).rowcount
    rows = connection.execute(
        "SELECT key, length(payload) FROM snapshots ORDER BY created_at, key",
    ).fetchall()
    total_bytes = sum(size for _, size in rows) + incoming_bytes
    remaining = len(rows) + incoming_entries
    evicted = []
    for key, size in rows:
        if (remaining <= settings.ACADEMIC_CANDIDATE_SNAPSHOT_MAX_ENTRIES
                and total_bytes <= settings.ACADEMIC_CANDIDATE_SNAPSHOT_MAX_BYTES):
            break
        evicted.append((key,))
        remaining -= 1
        total_bytes -= size
    connection.executemany("DELETE FROM snapshots WHERE key = ?", evicted)
    if expired or evicted:
        logger.info("candidate_snapshot_cleanup expired=%d evicted=%d", expired, len(evicted))


def write_candidate_snapshot(key, sources, stats):
    if stats.get("search_partial") is not False or not settings.ACADEMIC_CANDIDATE_SNAPSHOT_TTL_SECONDS:
        return
    try:
        path = private_snapshot_path()
        payload = json.dumps((sources, stats), separators=(",", ":"), allow_nan=False).encode()
        if (not settings.ACADEMIC_CANDIDATE_SNAPSHOT_MAX_ENTRIES
                or len(payload) > settings.ACADEMIC_CANDIDATE_SNAPSHOT_MAX_BYTES):
            logger.info("candidate_snapshot_write_skipped reason=storage_limit size_bytes=%d", len(payload))
            return
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not path.exists():
            path.touch(mode=0o600, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=2)) as connection, connection:
            # Reclaim unused pages when old entries are removed.
            connection.execute("PRAGMA auto_vacuum = FULL")
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS snapshots (key TEXT PRIMARY KEY, created_at REAL NOT NULL, "
                "has_sources INTEGER NOT NULL, payload BLOB NOT NULL)",
            )
            connection.execute("DELETE FROM snapshots WHERE key = ?", (key,))
            _prune(connection, incoming_bytes=len(payload), incoming_entries=1)
            connection.execute(
                "INSERT INTO snapshots VALUES (?, ?, ?, ?)",
                (key, time.time(), bool(sources), payload),
            )
    except (OSError, sqlite3.Error, ValueError, TypeError) as error:
        logger.warning("candidate_snapshot_write_failed exception=%s", type(error).__name__)


def cleanup_candidate_snapshots():
    try:
        path = private_snapshot_path()
        if not path.is_file():
            return
        with closing(sqlite3.connect(path, timeout=2)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'snapshots'"
            ).fetchone():
                _prune(connection)
    except (OSError, sqlite3.Error, ValueError) as error:
        logger.warning("candidate_snapshot_cleanup_failed exception=%s", type(error).__name__)
