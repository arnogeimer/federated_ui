"""Per-round network log. One table, one function.

Both clients and the server call `write_round(...)` once per round with their
current bandwidth + (for clients) ping to the aggregator. The dashboard
frontend reads from this file.
"""

import sqlite3
import time

from .config import db_path

_conn: sqlite3.Connection | None = None


def _connection() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _conn = sqlite3.connect(db_path(), isolation_level=None)
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.execute("PRAGMA synchronous=NORMAL")
        _conn.execute("""
            CREATE TABLE IF NOT EXISTS rounds (
                round_id    INTEGER NOT NULL,
                entity_id   TEXT    NOT NULL,
                download_ms REAL    NOT NULL,
                upload_ms   REAL    NOT NULL,
                compute_ms  REAL    NOT NULL,
                accuracy    REAL    NOT NULL,
                loss        REAL    NOT NULL DEFAULT 0.0,
                samples     INTEGER NOT NULL DEFAULT 0,
                model_bytes INTEGER NOT NULL DEFAULT 0,
                written_at  REAL    NOT NULL,
                PRIMARY KEY (round_id, entity_id)
            )
        """)
    return _conn


def write_round(
    round_id: int,
    entity_id: str,
    download_ms: float,
    upload_ms: float,
    compute_ms: float,
    accuracy: float,
    loss: float = 0.0,
    samples: int = 0,
    model_bytes: int = 0,
) -> None:
    _connection().execute(
        """INSERT OR REPLACE INTO rounds
           (round_id, entity_id, download_ms, upload_ms, compute_ms,
            accuracy, loss, samples, model_bytes, written_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (round_id, entity_id, download_ms, upload_ms, compute_ms,
         accuracy, loss, samples, model_bytes, time.time()),
    )
