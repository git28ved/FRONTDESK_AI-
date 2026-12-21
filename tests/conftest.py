"""Shared test fixtures. pytest loads this file automatically."""

from datetime import date
from pathlib import Path

import pytest

from frontdesk.db import connect
from frontdesk.seed import seed
from frontdesk.settings import load_settings

HOTELS_DIR = Path(__file__).parent.parent / "hotels"
HOTEL_FILES = sorted(HOTELS_DIR.glob("*.toml"))
TODAY = date(2027, 1, 15)  # a fixed "today" so every test run sees the same data (D-26)


@pytest.fixture
def seaside():
    return load_settings(HOTELS_DIR / "seaside_inn.toml")


@pytest.fixture
def alpine():
    return load_settings(HOTELS_DIR / "alpine_lodge.toml")


@pytest.fixture(params=HOTEL_FILES, ids=lambda p: p.stem)
def any_hotel(request):
    """Runs the test once per hotel settings file."""
    return load_settings(request.param)


@pytest.fixture
def seeded_db(any_hotel):
    """A fresh in-memory database with sample data, once per hotel."""
    conn = connect()
    seed(conn, any_hotel, TODAY)
    yield conn, any_hotel
    conn.close()
