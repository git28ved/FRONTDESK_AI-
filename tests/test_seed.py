from datetime import date, timedelta

from conftest import HOTELS_DIR, TODAY

from frontdesk.db import connect
from frontdesk.seed import build_database, seed


def dump(conn):
    return list(conn.iterdump())  # the whole database as SQL text


def test_same_inputs_give_identical_databases(seeded_db):
    conn, settings = seeded_db
    other = connect()
    seed(other, settings, TODAY)
    assert dump(conn) == dump(other)


def test_dates_move_with_today(seeded_db):
    conn, settings = seeded_db
    later = connect()
    seed(later, settings, TODAY + timedelta(days=30))
    first = conn.execute("SELECT check_in FROM bookings ORDER BY id").fetchone()[0]
    moved = later.execute("SELECT check_in FROM bookings ORDER BY id").fetchone()[0]
    assert date.fromisoformat(moved) - date.fromisoformat(first) == timedelta(days=30)


def test_no_room_type_is_ever_overbooked(seeded_db):
    conn, _ = seeded_db
    rows = conn.execute(
        "SELECT b.room_type, b.check_in, b.check_out, r.total_rooms FROM bookings b"
        " JOIN room_types r ON r.code = b.room_type WHERE b.status = 'confirmed'"
    ).fetchall()
    taken = {}
    for room, check_in, check_out, total in rows:
        night = date.fromisoformat(check_in)
        while night < date.fromisoformat(check_out):
            taken[(room, night)] = taken.get((room, night), 0) + 1
            assert taken[(room, night)] <= total, f"{room} overbooked on {night}"
            night += timedelta(days=1)


def test_largest_room_is_full_on_day_14(seeded_db):
    conn, settings = seeded_db
    largest = max(settings.room_types, key=lambda r: (r.capacity, r.nightly_rate))
    night = (TODAY + timedelta(days=14)).isoformat()
    booked = conn.execute(
        "SELECT count(*) FROM bookings WHERE room_type = ? AND status = 'confirmed'"
        " AND check_in <= ? AND check_out > ?",
        (largest.code, night, night),
    ).fetchone()[0]
    assert booked == largest.count


def test_test_scenarios_are_present(seeded_db):
    conn, settings = seeded_db
    today = TODAY.isoformat()
    one = lambda sql, *args: conn.execute(sql, args).fetchone()[0]  # noqa: E731
    assert one("SELECT count(*) FROM bookings b JOIN refunds r ON r.booking_id = b.id"
               " WHERE b.status = 'cancelled'") == 1
    assert one("SELECT count(*) FROM bookings WHERE check_out < ?", today) >= 1      # past stay
    assert one("SELECT count(*) FROM bookings WHERE check_in = ?", today) == 1        # arrives today
    assert one("SELECT count(*) FROM bookings WHERE amount_paid = 0") >= 1            # unpaid
    assert one("SELECT count(*) FROM bookings WHERE id NOT LIKE ?",
               settings.booking_prefix + "-%") == 0


def test_guest_counts_fit_the_room(seeded_db):
    conn, _ = seeded_db
    assert conn.execute(
        "SELECT count(*) FROM bookings b JOIN room_types r ON r.code = b.room_type"
        " WHERE b.num_guests > r.capacity"
    ).fetchone()[0] == 0


def test_build_database_replaces_the_old_file(tmp_path):
    hotel = HOTELS_DIR / "seaside_inn.toml"
    path = tmp_path / "demo.db"
    build_database(hotel, path, TODAY)
    conn = connect(path)
    conn.execute("DELETE FROM bookings WHERE id = 'SEA-1001'")
    conn.commit()
    conn.close()
    build_database(hotel, path, TODAY)  # the daily reset
    conn = connect(path)
    assert conn.execute("SELECT count(*) FROM bookings WHERE id = 'SEA-1001'").fetchone()[0] == 1
    conn.close()
