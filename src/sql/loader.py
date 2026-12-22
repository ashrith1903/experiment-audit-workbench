"""
Loads experiment data into an in-memory SQLite database.
Using SQLite (stdlib) for metric calculations so queries are auditable
and stakeholders familiar with SQL can inspect and reproduce any number.
"""
from __future__ import annotations
import sqlite3
import json
from typing import Any


def load_database(
    users: list[dict],
    assignments: list[dict],
    events: list[dict],
) -> sqlite3.Connection:
    """
    Creates an in-memory SQLite DB with three tables and covering indexes.
    Returns the connection (caller owns it).
    """
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row

    # Enable JSON functions (available in SQLite >= 3.38, bundled with Python 3.12+)
    conn.execute("PRAGMA journal_mode=WAL")

    _create_schema(conn)
    _insert(conn, "users", users)
    _insert(conn, "assignments", assignments)
    _insert(conn, "events", events)
    conn.commit()
    return conn


def _create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE users (
            user_id    INTEGER PRIMARY KEY,
            user_tier  TEXT NOT NULL,
            region     TEXT NOT NULL,
            days_since_signup INTEGER,
            pre_experiment_purchases INTEGER
        );

        CREATE TABLE assignments (
            user_id                   INTEGER PRIMARY KEY,
            variant                   TEXT NOT NULL,
            assignment_timestamp      TEXT NOT NULL,
            pre_experiment_purchases  INTEGER NOT NULL
        );

        CREATE TABLE events (
            event_id      INTEGER PRIMARY KEY,
            user_id       INTEGER NOT NULL,
            event_type    TEXT NOT NULL,
            timestamp     TEXT NOT NULL,
            metadata_json TEXT NOT NULL DEFAULT '{}'
        );

        CREATE INDEX idx_events_user   ON events(user_id);
        CREATE INDEX idx_events_type   ON events(event_type);
        CREATE INDEX idx_assign_variant ON assignments(variant);
        CREATE INDEX idx_users_tier    ON users(user_tier);
    """)


def _insert(conn: sqlite3.Connection, table: str, rows: list[dict]) -> None:
    if not rows:
        return
    cols = list(rows[0].keys())
    placeholders = ",".join("?" for _ in cols)
    sql = f"INSERT INTO {table} ({','.join(cols)}) VALUES ({placeholders})"
    conn.executemany(sql, [[row[c] for c in cols] for row in rows])


def query(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> list[dict]:
    """Execute a SQL query and return list of dicts."""
    cur = conn.execute(sql, params)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]
