"""Open the SQLite database and create its tables."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.resources import files
from pathlib import Path


def connect(path: str | Path = ":memory:") -> sqlite3.Connection:
    """Open a database. ':memory:' gives a throwaway one, used by the tests."""
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row             # rows behave like dicts: row["id"]
    conn.execute("PRAGMA foreign_keys = ON")   # SQLite leaves these off by default!
    return conn


def create_schema(conn: sqlite3.Connection) -> None:
    sql = files("frontdesk").joinpath("schema.sql").read_text()
    conn.executescript(sql)


@contextmanager
def write_transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Run a read-then-write step as one locked unit (decision D-31).

    BEGIN IMMEDIATE takes the write lock *before* we read, so between
    "is a room free?" and "book it" no other request can sneak in and take
    the same room. Everything inside is saved together, or not at all.
    """
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.rollback()
        raise
    conn.commit()
