"""Every tool rule, tested without any model (D-04).

The clock is fixed at 09:00 on the seed's "today" (15 Jan 2027), so results
never depend on when the tests run. Seaside sample bookings (see seed.py):
    SEA-1001 double, in 10 days, paid      SEA-1005 single, stay already over
    SEA-1002 single, check-in tomorrow     SEA-1006 double, checks in today 14:00
    SEA-1003 double, in 20 days, unpaid    SEA-1007/1008 both family suites, day 14-16
    SEA-1004 already cancelled + refunded
Phones: guest N has +1555010000N (SEA-1005 is guest 7, SEA-1006 guest 8).
"""

from datetime import datetime, timedelta

import pytest
from conftest import TODAY

from frontdesk.db import connect
from frontdesk.seed import seed
from frontdesk.tools import (
    ToolContext,
    cancel_booking,
    check_availability,
    create_booking,
    NORMAL_TICKET,
    add_to_ticket,
    escalate_to_human,
    find_booking,
)

NINE_AM = datetime.combine(TODAY, datetime.min.time()).replace(hour=9)
DAY = lambda n: (TODAY + timedelta(days=n)).isoformat()  # noqa: E731
PHONE = {f"SEA-100{i}": f"+1555010000{g}" for i, g in [(1, 1), (2, 2), (3, 3), (4, 4), (5, 7), (6, 8)]}


def make_ctx(settings, now=NINE_AM):
    conn = connect()
    seed(conn, settings, TODAY)
    return ToolContext(conn, settings, lambda: now)


@pytest.fixture
def ctx(seaside):
    return make_ctx(seaside)


def count(ctx, sql, *args):
    return ctx.conn.execute(sql, args).fetchone()[0]


# --------------------------------------------------------------------------
# find_booking: needs booking number AND matching phone
# --------------------------------------------------------------------------

class TestFindBooking:
    def test_finds_with_matching_phone(self, ctx):
        r = find_booking(ctx, "SEA-1001", PHONE["SEA-1001"])
        assert r["ok"]
        b = r["booking"]
        assert (b["guest_name"], b["room_type"], b["check_in"]) == ("Asha Verma", "double", DAY(10))
        assert b["total"] == "10080.00 INR" and b["payment_status"] == "paid"

    @pytest.mark.parametrize("phone", ["555-010-0001", "+1 (555) 010 0001", "5550100001", "001 555 010 0001"])
    def test_phone_format_does_not_matter(self, ctx, phone):
        assert find_booking(ctx, "SEA-1001", phone)["ok"]

    def test_booking_number_case_and_spaces_ignored(self, ctx):
        assert find_booking(ctx, "  sea-1001 ", PHONE["SEA-1001"])["ok"]

    def test_wrong_phone_and_unknown_booking_look_identical(self, ctx):
        wrong_phone = find_booking(ctx, "SEA-1001", PHONE["SEA-1002"])
        unknown = find_booking(ctx, "SEA-9999", PHONE["SEA-1001"])
        assert wrong_phone == unknown
        assert wrong_phone["error"] == "not_found"

    @pytest.mark.parametrize("phone", ["", None, "12345", "call me"])
    def test_too_short_phone_rejected(self, ctx, phone):
        assert find_booking(ctx, "SEA-1001", phone)["error"] == "invalid_phone"

    def test_never_echoes_the_phone_number(self, ctx):
        assert "0001" not in str(find_booking(ctx, "SEA-1001", PHONE["SEA-1001"]))

    def test_shows_unpaid_and_refunded_bookings(self, ctx):
        assert find_booking(ctx, "SEA-1003", PHONE["SEA-1003"])["booking"]["payment_status"] == "unpaid"
        cancelled = find_booking(ctx, "SEA-1004", PHONE["SEA-1004"])["booking"]
        assert cancelled["status"] == "cancelled" and cancelled["refund"] == "10080.00 INR"


# --------------------------------------------------------------------------
# check_availability: future dates only, respects capacity and stock
# --------------------------------------------------------------------------

class TestCheckAvailability:
    def test_lists_rooms_with_prices(self, ctx):
        r = check_availability(ctx, DAY(10), DAY(12), 2)  # Mon + Tue nights
        rooms = {o["room_type"]: o for o in r["available"]}
        assert set(rooms) == {"double", "family"}          # single holds only 1
        assert rooms["double"]["total"] == "10080.00 INR"
        assert rooms["double"]["rooms_left"] == 5          # SEA-1001 holds one of 6

    def test_only_rooms_big_enough(self, ctx):
        r = check_availability(ctx, DAY(10), DAY(12), 3)
        assert [o["room_type"] for o in r["available"]] == ["family"]

    def test_party_too_big_for_any_room(self, ctx):
        r = check_availability(ctx, DAY(10), DAY(12), 5)
        assert r["ok"] and r["available"] == [] and "largest holds 4" in r["note"]

    def test_fully_booked_room_not_offered(self, ctx):
        r = check_availability(ctx, DAY(14), DAY(16), 3)
        assert r["available"] == [] and "taken" in r["note"]

    def test_partly_overlapping_stay_counts(self, ctx):
        # Day 15-17 overlaps the full family nights on day 15 only: still full.
        assert check_availability(ctx, DAY(15), DAY(17), 4)["available"] == []
        # Day 16 is the family bookings' check-out day, so it's free.
        assert check_availability(ctx, DAY(16), DAY(17), 4)["available"][0]["rooms_left"] == 2

    def test_cancelled_bookings_free_their_room(self, ctx):
        # SEA-1004 (cancelled) was a double on day 5-7.
        r = check_availability(ctx, DAY(5), DAY(7), 2)
        assert {o["room_type"]: o["rooms_left"] for o in r["available"]}["double"] == 6

    def test_today_is_allowed(self, ctx):
        assert check_availability(ctx, DAY(0), DAY(1), 1)["ok"]

    @pytest.mark.parametrize(
        "check_in, check_out, guests, error",
        [
            (DAY(-1), DAY(1), 1, "past_date"),
            (DAY(3), DAY(3), 1, "invalid_dates"),
            (DAY(3), DAY(2), 1, "invalid_dates"),
            ("31/01/2027", DAY(3), 1, "invalid_date"),
            ("next friday", DAY(3), 1, "invalid_date"),
            (DAY(400), DAY(401), 1, "too_far_ahead"),
            (DAY(1), DAY(32), 1, "stay_too_long"),
            (DAY(1), DAY(2), 0, "invalid_guests"),
            (DAY(1), DAY(2), "two", "invalid_guests"),
            (DAY(1), DAY(2), True, "invalid_guests"),
        ],
    )
    def test_bad_requests_rejected(self, ctx, check_in, check_out, guests, error):
        assert check_availability(ctx, check_in, check_out, guests)["error"] == error


# --------------------------------------------------------------------------
# create_booking: never sells more rooms than exist
# --------------------------------------------------------------------------

class TestCreateBooking:
    def book(self, ctx, room="double", start=30, nights=2, guests=2, phone="+15550100050", name="Ivy Shah"):
        return create_booking(ctx, name, phone, room, DAY(start), DAY(start + nights), guests)

    def test_books_and_saves(self, ctx):
        r = self.book(ctx)
        assert r["ok"]
        b = r["booking"]
        assert b["booking_id"] == "SEA-1009"            # after the 8 sample bookings
        assert b["status"] == "confirmed" and b["payment_status"] == "unpaid"
        assert count(ctx, "SELECT count(*) FROM bookings WHERE id = 'SEA-1009'") == 1
        # The guest can now find it with their phone.
        assert find_booking(ctx, "SEA-1009", "555 010 0050")["ok"]

    def test_price_matches_availability_quote(self, ctx):
        quoted = check_availability(ctx, DAY(30), DAY(32), 2)["available"][0]["total"]
        assert self.book(ctx)["booking"]["total"] == quoted

    def test_refuses_fully_booked_room_and_changes_nothing(self, ctx):
        before = count(ctx, "SELECT count(*) FROM bookings")
        r = self.book(ctx, room="family", start=14, guests=3)
        assert r["error"] == "no_availability"
        assert count(ctx, "SELECT count(*) FROM bookings") == before
        assert count(ctx, "SELECT count(*) FROM guests") == 8  # no stray guest either

    def test_sells_exactly_the_rooms_that_exist(self, ctx):
        results = [self.book(ctx, room="single", start=40, guests=1, phone=f"+155501001{i:02d}")
                   for i in range(5)]
        assert [r["ok"] for r in results] == [True, True, True, True, False]  # 4 singles exist
        assert results[-1]["error"] == "no_availability"

    def test_one_full_night_blocks_the_whole_stay(self, ctx):
        # Family suites are full on day 14-15 only; a 12-18 stay crosses those nights.
        assert self.book(ctx, room="family", start=12, nights=6, guests=2)["error"] == "no_availability"

    def test_too_many_guests_for_room(self, ctx):
        assert self.book(ctx, room="double", guests=3)["error"] == "too_many_guests"

    def test_unknown_room_type(self, ctx):
        r = self.book(ctx, room="penthouse")
        assert r["error"] == "unknown_room_type" and "single, double, family" in r["message"]

    def test_room_type_case_ignored(self, ctx):
        assert self.book(ctx, room=" Double ")["ok"]

    @pytest.mark.parametrize(
        "change, error",
        [
            ({"name": "  "}, "invalid_name"),
            ({"phone": "123"}, "invalid_phone"),
            ({"start": -2}, "past_date"),
            ({"nights": 0}, "invalid_dates"),
            ({"guests": 0}, "invalid_guests"),
        ],
    )
    def test_bad_details_rejected(self, ctx, change, error):
        assert self.book(ctx, **change)["error"] == error

    def test_returning_guest_is_reused(self, ctx):
        self.book(ctx, phone="555-010-0001", name="Asha V.")  # Asha's number, typed differently
        assert count(ctx, "SELECT count(*) FROM guests") == 8

    def test_new_guest_is_added(self, ctx):
        self.book(ctx)
        assert count(ctx, "SELECT count(*) FROM guests") == 9

    def test_last_room_in_second_hotel(self, alpine):
        ctx = make_ctx(alpine)  # Alpine has a single chalet
        first = create_booking(ctx, "A", "+15550100060", "chalet", DAY(50), DAY(52), 4)
        second = create_booking(ctx, "B", "+15550100061", "chalet", DAY(51), DAY(53), 4)
        assert first["ok"] and first["booking"]["booking_id"].startswith("ALP-")
        assert second["error"] == "no_availability"


# --------------------------------------------------------------------------
# cancel_booking: refund from the policy, never refunded twice
# --------------------------------------------------------------------------

class TestCancelBooking:
    def cancel(self, ctx, booking_id):
        return cancel_booking(ctx, booking_id, PHONE[booking_id])

    def refund_rows(self, ctx, booking_id):
        return count(ctx, "SELECT count(*) FROM refunds WHERE booking_id = ?", booking_id)

    def test_early_cancel_gets_full_refund(self, ctx):
        r = self.cancel(ctx, "SEA-1001")
        assert (r["refund"], r["charged"]) == ("10080.00 INR", "0.00 INR")
        assert count(ctx, "SELECT count(*) FROM bookings WHERE id = 'SEA-1001' AND status = 'cancelled'") == 1
        assert self.refund_rows(ctx, "SEA-1001") == 1

    def test_late_cancel_keeps_one_night(self, ctx):
        # SEA-1002: single, check-in tomorrow (Sat). Sat night = 3,000 + 20% = 3,600, + 12% tax = 4,032.
        r = self.cancel(ctx, "SEA-1002")
        assert (r["amount_paid"], r["charged"], r["refund"]) == ("7392.00 INR", "4032.00 INR", "3360.00 INR")
        assert "inside the 48 h window" in r["reason"]

    def test_unpaid_booking_refunds_nothing(self, ctx):
        r = self.cancel(ctx, "SEA-1003")
        assert r["ok"] and r["refund"] == "0.00 INR"

    def test_already_refunded_booking_refused(self, ctx):
        r = self.cancel(ctx, "SEA-1004")
        assert r["error"] == "already_cancelled"
        assert self.refund_rows(ctx, "SEA-1004") == 1

    def test_result_warns_that_the_payment_method_is_unknown(self, ctx):
        assert "isn't known" in cancel_booking(ctx, "SEA-1002", "5550100002")["message"]

    def test_cancelling_twice_refunds_once(self, ctx):
        assert self.cancel(ctx, "SEA-1001")["ok"]
        second = self.cancel(ctx, "SEA-1001")
        assert second["error"] == "already_cancelled"
        assert self.refund_rows(ctx, "SEA-1001") == 1

    def test_past_stay_cannot_be_cancelled(self, ctx):
        assert self.cancel(ctx, "SEA-1005")["error"] == "stay_started"

    def test_arriving_today_before_check_in_time_is_late_cancel(self, ctx):
        r = self.cancel(ctx, "SEA-1006")  # 09:00, check-in at 14:00
        assert r["ok"] and r["charged"] != "0.00 INR"

    def test_arriving_today_after_check_in_time_refused(self, seaside):
        ctx = make_ctx(seaside, now=NINE_AM.replace(hour=14))  # exactly check-in time
        assert self.cancel(ctx, "SEA-1006")["error"] == "stay_started"

    def test_exactly_at_the_deadline_is_still_free(self, seaside):
        # SEA-1001 check-in: day 10 at 14:00. 48 h before that: day 8 at 14:00.
        deadline = NINE_AM.replace(hour=14) + timedelta(days=8)
        assert self.cancel(make_ctx(seaside, now=deadline), "SEA-1001")["charged"] == "0.00 INR"
        one_minute_late = deadline + timedelta(minutes=1)
        assert self.cancel(make_ctx(seaside, now=one_minute_late), "SEA-1001")["charged"] != "0.00 INR"

    def test_wrong_phone_changes_nothing(self, ctx):
        r = cancel_booking(ctx, "SEA-1001", PHONE["SEA-1002"])
        assert r["error"] == "not_found"
        assert count(ctx, "SELECT count(*) FROM bookings WHERE id = 'SEA-1001' AND status = 'confirmed'") == 1
        assert self.refund_rows(ctx, "SEA-1001") == 0

    def test_cancel_frees_the_room(self, ctx):
        before = check_availability(ctx, DAY(10), DAY(12), 2)["available"][0]["rooms_left"]
        self.cancel(ctx, "SEA-1001")
        assert check_availability(ctx, DAY(10), DAY(12), 2)["available"][0]["rooms_left"] == before + 1

    def test_second_hotel_uses_its_own_policy(self, alpine):
        ctx = make_ctx(alpine)
        # ALP-1001: in 10 days; Alpine's free window is 7 days, so full refund.
        assert cancel_booking(ctx, "ALP-1001", "+15550100001")["charged"] == "0.00 EUR"
        # ALP-1002: 2 nights from tomorrow; Alpine keeps 2 nights, i.e. everything.
        r = cancel_booking(ctx, "ALP-1002", "+15550100002")
        assert r["refund"] == "0.00 EUR" and r["charged"] == r["amount_paid"]

    def test_there_is_no_way_to_ask_for_a_bigger_refund(self):
        # The only inputs are who, which booking, and whether to just look: the refund amount is never an input.
        import inspect
        assert list(inspect.signature(cancel_booking).parameters) == ["ctx", "booking_id", "phone", "preview"]


# --------------------------------------------------------------------------
# preview: the same checks and numbers, but nothing is saved
# --------------------------------------------------------------------------

class TestPreview:
    BOOKING = ("Ivy Shah", "+15550100050", "double", DAY(30), DAY(32), 2)

    def test_cancel_preview_matches_the_real_thing(self, ctx):
        before = list(ctx.conn.iterdump())
        preview = cancel_booking(ctx, "SEA-1002", PHONE["SEA-1002"], preview=True)
        assert list(ctx.conn.iterdump()) == before
        real = cancel_booking(ctx, "SEA-1002", PHONE["SEA-1002"])
        assert all(preview[k] == real[k] for k in ("refund", "charged", "amount_paid"))

    def test_booking_preview_matches_the_real_thing(self, ctx):
        before = list(ctx.conn.iterdump())
        preview = create_booking(ctx, *self.BOOKING, preview=True)
        assert list(ctx.conn.iterdump()) == before
        real = create_booking(ctx, *self.BOOKING)["booking"]
        assert all(preview[k] == real[k] for k in ("total", "room_name", "check_in", "check_out", "guest_name"))

    def test_preview_applies_the_rules(self, ctx):
        assert cancel_booking(ctx, "SEA-1004", PHONE["SEA-1004"], preview=True)["error"] == "already_cancelled"
        full = ("Ivy", "+15550100050", "family", DAY(14), DAY(16), 3)
        assert create_booking(ctx, *full, preview=True)["error"] == "no_availability"


# --------------------------------------------------------------------------
# escalate_to_human: always allowed
# --------------------------------------------------------------------------

class TestEscalate:
    def test_creates_open_ticket(self, ctx):
        r = escalate_to_human(ctx, "Discount", "Asks for 10% off", "SEA-1003", "+15550100003")
        assert r == {"ok": True, "ticket_id": "T-1", "status": "open", "urgent": False,
                     "message": NORMAL_TICKET}
        row = ctx.conn.execute("SELECT * FROM tickets").fetchone()
        assert (row["booking_id"], row["category"], row["guest_phone"]) == ("SEA-1003", "discount", "+5550100003")

    @pytest.mark.parametrize("urgent", [True, False])
    def test_urgency_is_saved_for_staff(self, ctx, urgent):
        assert escalate_to_human(ctx, "room problem", "Locked out", urgent=urgent)["urgent"] is urgent
        assert count(ctx, "SELECT urgent FROM tickets") == int(urgent)

    def test_only_urgent_tickets_send_the_guest_to_the_phone(self, ctx):
        message = escalate_to_human(ctx, "leak", "Water", urgent=True)["message"]
        assert "phone the front desk now" in message and "nobody has been alerted" in message
        assert "phone the front desk" not in escalate_to_human(ctx, "leak", "Water")["message"]

    def test_works_without_booking_or_phone(self, ctx):
        assert escalate_to_human(ctx, "complaint", "Noisy neighbours")["ok"]

    def test_unknown_booking_or_bad_phone_still_escalates(self, ctx):
        r = escalate_to_human(ctx, "date change", "Wants to move dates", "SEA-9999", "abc")
        assert r["ok"]
        row = ctx.conn.execute("SELECT * FROM tickets").fetchone()
        assert row["booking_id"] is None and row["guest_phone"] is None
        assert "SEA-9999" in row["summary"] and "abc" in row["summary"]

    @pytest.mark.parametrize("category, summary", [("", "x"), ("x", ""), ("  ", "  ")])
    def test_needs_category_and_summary(self, ctx, category, summary):
        assert escalate_to_human(ctx, category, summary)["error"] == "invalid_ticket"
        assert count(ctx, "SELECT count(*) FROM tickets") == 0


class TestAddToTicket:
    def test_adds_the_words_and_keeps_what_was_there(self, ctx):
        escalate_to_human(ctx, "room problem", "AC broken")
        escalate_to_human(ctx, "invoice", "Wants a copy")
        assert add_to_ticket(ctx, " t-1 ", "2nd floor\nGuest added: free night")["ok"]
        rows = [r[0] for r in ctx.conn.execute("SELECT summary FROM tickets ORDER BY id")]
        assert rows == ["AC broken\nGuest added: 2nd floor Guest added: free night", "Wants a copy"]

    @pytest.mark.parametrize("ticket_id", ["T-2", "1", "", None, "T-1 OR 1=1"])
    def test_unknown_ticket_changes_nothing(self, ctx, ticket_id):
        escalate_to_human(ctx, "room problem", "AC broken")
        assert add_to_ticket(ctx, ticket_id, "hello")["error"] == "ticket_not_open"
        assert ctx.conn.execute("SELECT summary FROM tickets").fetchone()[0] == "AC broken"

    def test_closed_ticket_or_empty_note_is_refused(self, ctx):
        escalate_to_human(ctx, "room problem", "AC broken")
        assert add_to_ticket(ctx, "T-1", "  ")["error"] == "invalid_note"
        ctx.conn.execute("UPDATE tickets SET status = 'closed'")
        ctx.conn.commit()
        assert add_to_ticket(ctx, "T-1", "hello")["error"] == "ticket_not_open"


def test_an_urgent_ticket_gives_the_model_the_numbers_themselves(seaside, alpine):
    from dataclasses import replace

    from frontdesk.tools import _urgent_message
    assert "Call 112" in _urgent_message(seaside) and "555-010-0100" in _urgent_message(seaside)
    assert "555-010-0200" in _urgent_message(alpine)
    none = _urgent_message(replace(seaside, facts=()))  # a hotel that hasn't filled them in
    assert "112" not in none and "None" not in none and "phone the front desk now." in none
