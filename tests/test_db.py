"""The database's own safety net: these inserts must fail even if a tool has a bug."""

import sqlite3

import pytest

from frontdesk.db import connect, create_schema


@pytest.fixture
def db():
    conn = connect()
    create_schema(conn)
    conn.execute("INSERT INTO room_types VALUES ('double', 'Double', 2, 1, 1000)")
    conn.execute("INSERT INTO guests VALUES (1, 'Test Guest', '+15550100099')")
    yield conn
    conn.close()


def add_booking(db, booking_id="T-1", check_in="2027-01-10", check_out="2027-01-12",
                total=2000, paid=2000, status="confirmed", cancelled_on=None, room="double", guest=1):
    db.execute(
        "INSERT INTO bookings (id, guest_id, room_type, check_in, check_out, num_guests, total,"
        " amount_paid, status, created_on, cancelled_on) VALUES (?, ?, ?, ?, ?, 2, ?, ?, ?, '2027-01-01', ?)",
        (booking_id, guest, room, check_in, check_out, total, paid, status, cancelled_on),
    )


def test_valid_booking_is_accepted(db):
    add_booking(db)
    assert db.execute("SELECT count(*) FROM bookings").fetchone()[0] == 1


@pytest.mark.parametrize(
    "bad",
    [
        {"check_out": "2027-01-10"},                     # zero nights
        {"check_out": "2027-01-09"},                     # leaves before arriving
        {"paid": 2500},                                  # paid more than the total
        {"paid": -1},
        {"status": "pending"},                           # unknown status
        {"status": "cancelled"},                         # cancelled with no date
        {"cancelled_on": "2027-01-05"},                  # date but not cancelled
        {"room": "penthouse"},                           # room type doesn't exist
        {"guest": 42},                                   # guest doesn't exist
    ],
    ids=["zero-nights", "backwards", "overpaid", "negative-paid", "bad-status",
         "cancelled-no-date", "date-not-cancelled", "unknown-room", "unknown-guest"],
)
def test_impossible_bookings_are_rejected(db, bad):
    with pytest.raises(sqlite3.IntegrityError):
        add_booking(db, **bad)


def test_a_booking_can_only_be_refunded_once(db):
    add_booking(db, status="cancelled", cancelled_on="2027-01-05")
    refund = "INSERT INTO refunds (booking_id, amount, charged, reason, created_on) VALUES ('T-1', 2000, 0, 'x', '2027-01-05')"
    db.execute(refund)
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(refund)
