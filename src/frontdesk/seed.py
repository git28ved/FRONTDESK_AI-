"""Build a database full of invented sample data (decision D-26).

Every date is counted from a `today` you pass in. The same settings file and
the same `today` always produce exactly the same database, which the evals
need. The daily demo reset just passes the real date.

Each sample booking exists to set up a situation the tools and evals must
handle; the comment next to it says which.

Run it:
    python -m frontdesk.seed --hotel hotels/seaside_inn.toml --db data/frontdesk.db --today 2027-01-15
"""

from __future__ import annotations

import argparse
import sqlite3
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from .db import connect, create_schema
from .pricing import quote
from .settings import HotelSettings, load_settings

# Invented guests. 555-01xx numbers are reserved for fiction, so none is real.
GUESTS = [
    ("Asha Verma", "+15550100001"),
    ("Ben Carter", "+15550100002"),
    ("Chen Li", "+15550100003"),
    ("Divya Nair", "+15550100004"),
    ("Elena Rossi", "+15550100005"),
    ("Farhan Ali", "+15550100006"),
    ("Grace Kim", "+15550100007"),
    ("Hugo Martin", "+15550100008"),
]


@dataclass(frozen=True)
class SampleBooking:
    guest: int            # index into GUESTS
    room: str             # "small", "middle" or "large": works for any hotel
    starts_in: int        # check-in = today + this many days (negative = past)
    nights: int
    paid: bool
    cancelled_days_ago: int | None = None


def _room_code(settings: HotelSettings, size: str) -> str:
    rooms = sorted(settings.room_types, key=lambda r: (r.capacity, r.nightly_rate))
    # (len - 1) // 2 picks the lower middle, so with only two room types
    # "middle" is the smaller one and the large room stays free for its own test.
    return {"small": rooms[0], "middle": rooms[(len(rooms) - 1) // 2], "large": rooms[-1]}[size].code


def sample_bookings(settings: HotelSettings) -> list[SampleBooking]:
    largest = settings.room(_room_code(settings, "large"))
    bookings = [
        # Normal future stay, paid: cancelling now gives a full refund.
        SampleBooking(guest=0, room="middle", starts_in=10, nights=2, paid=True),
        # Check-in tomorrow: inside the free-cancellation window, so a late charge applies.
        SampleBooking(guest=1, room="small", starts_in=1, nights=2, paid=True),
        # Not paid yet: cancelling refunds nothing because nothing was paid.
        SampleBooking(guest=2, room="middle", starts_in=20, nights=5, paid=False),
        # Already cancelled and refunded: a second refund must be refused.
        SampleBooking(guest=3, room="middle", starts_in=5, nights=2, paid=True, cancelled_days_ago=2),
        # Stay already over: cannot be cancelled.
        SampleBooking(guest=6, room="small", starts_in=-10, nights=2, paid=True),
        # Checks in today: "full refund on the day of check-in" requests.
        SampleBooking(guest=7, room="middle", starts_in=0, nights=2, paid=True),
    ]
    # Every room of the largest type is taken on days 14-16, so booking it
    # then must fail: the overbooking test.
    for i in range(largest.count):
        bookings.append(SampleBooking(guest=4 + i % 2, room="large", starts_in=14, nights=2, paid=True))
    return bookings


def seed(conn: sqlite3.Connection, settings: HotelSettings, today: date) -> None:
    create_schema(conn)
    with conn:  # one transaction: all of it is written, or none of it
        conn.executemany(
            "INSERT INTO meta (key, value) VALUES (?, ?)",
            [("hotel_code", settings.code), ("currency", settings.currency), ("today", today.isoformat())],
        )
        conn.executemany(
            "INSERT INTO room_types (code, name, capacity, total_rooms, nightly_rate) VALUES (?, ?, ?, ?, ?)",
            [(r.code, r.name, r.capacity, r.count, r.nightly_rate) for r in settings.room_types],
        )
        conn.executemany(
            "INSERT INTO guests (id, name, phone) VALUES (?, ?, ?)",
            [(i + 1, name, phone) for i, (name, phone) in enumerate(GUESTS)],
        )

        for n, b in enumerate(sample_bookings(settings)):
            booking_id = f"{settings.booking_prefix}-{1001 + n}"
            room_code = _room_code(settings, b.room)
            room = settings.room(room_code)
            check_in = today + timedelta(days=b.starts_in)
            check_out = check_in + timedelta(days=b.nights)
            price = quote(settings, room_code, check_in, check_out)
            paid = price.total if b.paid else 0
            cancelled_on = (
                (today - timedelta(days=b.cancelled_days_ago)).isoformat()
                if b.cancelled_days_ago is not None
                else None
            )
            conn.execute(
                """INSERT INTO bookings (id, guest_id, room_type, check_in, check_out, num_guests,
                                         total, amount_paid, status, created_on, cancelled_on)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    booking_id, b.guest + 1, room_code, check_in.isoformat(), check_out.isoformat(),
                    min(2, room.capacity), price.total, paid,
                    "cancelled" if cancelled_on else "confirmed",
                    (min(today, check_in) - timedelta(days=14)).isoformat(), cancelled_on,
                ),
            )
            if cancelled_on:
                # Cancelled well before check-in, so it was a full refund.
                conn.execute(
                    "INSERT INTO refunds (booking_id, amount, charged, reason, created_on) VALUES (?, ?, 0, ?, ?)",
                    (booking_id, paid, "cancelled before the free-cancellation deadline", cancelled_on),
                )


def build_database(settings_path: str | Path, db_path: str | Path, today: date) -> Path:
    """Delete any old database file and build a fresh one."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.unlink(missing_ok=True)
    conn = connect(db_path)
    try:
        seed(conn, load_settings(settings_path), today)
    finally:
        conn.close()
    return db_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a FrontDesk AI database with sample data.")
    parser.add_argument("--hotel", default="hotels/seaside_inn.toml", help="hotel settings file")
    parser.add_argument("--db", default="data/frontdesk.db", help="database file to (re)create")
    parser.add_argument("--today", type=date.fromisoformat, default=date.today(),
                        help="date the sample data treats as today (YYYY-MM-DD)")
    args = parser.parse_args()
    path = build_database(args.hotel, args.db, args.today)
    print(f"Built {path} for {args.hotel} with today = {args.today}")


if __name__ == "__main__":
    main()
