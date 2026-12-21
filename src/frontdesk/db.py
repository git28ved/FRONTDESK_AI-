"""Open the SQLite database and create its tables."""

from __future__ import annotations

import sqlite3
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
