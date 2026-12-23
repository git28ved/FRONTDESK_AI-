"""The six hotel tools. Every business rule lives here (D-03).

Each tool is a plain Python function: (context, arguments) -> result dict.
No model is involved, so every rule can be unit-tested directly. In Phase 1.4
the MCP server wraps these same functions; it adds no rules of its own.

Results always have the same shape (D-28):
    {"ok": True, ...data...}
    {"ok": False, "error": "<code>", "message": "<sentence the model can relay>"}
Tools return errors instead of raising them: a guest giving a wrong date is
normal, not a crash, and the model needs to read what went wrong.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from .db import write_transaction
from .pricing import late_cancel_charge, nights_between, quote
from .settings import HotelSettings

MAX_NIGHTS = 30          # longest stay the agent may book (D-34)
MAX_DAYS_AHEAD = 365     # furthest check-in date the agent may book (D-34)
PHONE_DIGITS = 10        # phones match on their last 10 digits (D-30)


# --------------------------------------------------------------------------
# Shared pieces
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ToolContext:
    """Everything a tool needs, passed in rather than looked up globally.

    `now` is a function, not a value: the live app passes `datetime.now`,
    tests and evals pass a fixed time so results never depend on when they
    run (D-29). Times are the hotel's local time.
    """
    conn: sqlite3.Connection
    settings: HotelSettings
    now: Callable[[], datetime]


class ToolError(Exception):
    """Raised inside a tool; turned into an {"ok": False, ...} result."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _error(e: ToolError) -> dict:
    return {"ok": False, "error": e.code, "message": e.message}


def format_money(settings: HotelSettings, minor: int) -> str:
    """450000 -> '4500.00 INR'. The model shows this; the database keeps integers."""
    major, rest = divmod(minor, settings.minor_units)
    digits = len(str(settings.minor_units - 1))
    return f"{major}.{rest:0{digits}d} {settings.currency}"


def _phone_key(phone: str | None) -> str:
    """Last 10 digits, so '+1 555-010-0001' and '5550100001' match (D-30)."""
    digits = re.sub(r"\D", "", phone or "")
    if len(digits) < PHONE_DIGITS:
        raise ToolError("invalid_phone", f"A phone number needs at least {PHONE_DIGITS} digits.")
    return digits[-PHONE_DIGITS:]


def _parse_date(value: str, field: str) -> date:
    try:
        return date.fromisoformat(str(value).strip())
    except ValueError:
        raise ToolError("invalid_date", f"{field} must be a date like 2027-01-31, got '{value}'.")


def _check_stay(ctx: ToolContext, check_in_s: str, check_out_s: str) -> tuple[date, date]:
    """Shared date rules for checking and booking."""
    check_in = _parse_date(check_in_s, "check_in")
    check_out = _parse_date(check_out_s, "check_out")
    today = ctx.now().date()
    if check_out <= check_in:
        raise ToolError("invalid_dates", "Check-out must be at least one day after check-in.")
    if check_in < today:
        raise ToolError("past_date", f"Check-in {check_in} is in the past; today is {today}.")
    if check_in > today + timedelta(days=MAX_DAYS_AHEAD):
        raise ToolError("too_far_ahead", f"Bookings open at most {MAX_DAYS_AHEAD} days ahead.")
    if (check_out - check_in).days > MAX_NIGHTS:
        raise ToolError("stay_too_long", f"Stays longer than {MAX_NIGHTS} nights go to the front desk.")
    return check_in, check_out


def _rooms_left(conn: sqlite3.Connection, room_code: str, total_rooms: int,
                check_in: date, check_out: date) -> int:
    """Rooms of this type free on *every* night of the stay (D-25).

    Two stays overlap when each starts before the other ends. We count
    overlapping confirmed bookings night by night and take the busiest night.
    """
    rows = conn.execute(
        "SELECT check_in, check_out FROM bookings"
        " WHERE room_type = ? AND status = 'confirmed' AND check_in < ? AND check_out > ?",
        (room_code, check_out.isoformat(), check_in.isoformat()),
    ).fetchall()
    busiest = 0
    for night in nights_between(check_in, check_out):
        n = night.isoformat()
        busiest = max(busiest, sum(1 for r in rows if r["check_in"] <= n < r["check_out"]))
    return total_rooms - busiest


def _load_booking(ctx: ToolContext, booking_id: str, phone: str) -> sqlite3.Row:
    """Fetch a booking only if the phone matches its guest.

    A wrong number and an unknown booking give the *same* answer, so nobody
    can use the agent to discover which booking numbers exist (D-30).
    """
    not_found = ToolError("not_found", "No booking matches that booking number and phone number.")
    key = _phone_key(phone)
    row = ctx.conn.execute(
        "SELECT b.*, g.name AS guest_name, g.phone AS guest_phone, r.name AS room_name"
        " FROM bookings b JOIN guests g ON g.id = b.guest_id JOIN room_types r ON r.code = b.room_type"
        " WHERE b.id = ?",
        (str(booking_id).strip().upper(),),
    ).fetchone()
    if row is None or _phone_key(row["guest_phone"]) != key:
        raise not_found
    return row


def _booking_view(ctx: ToolContext, row: sqlite3.Row) -> dict:
    """What a tool shows about a booking. Phone numbers are never echoed back."""
    s = ctx.settings
    view = {
        "booking_id": row["id"],
        "guest_name": row["guest_name"],
        "room_type": row["room_type"],
        "room_name": row["room_name"],
        "check_in": row["check_in"],
        "check_out": row["check_out"],
        "check_in_time": s.check_in_time,
        "check_out_time": s.check_out_time,
        "num_guests": row["num_guests"],
        "total": format_money(s, row["total"]),
        "amount_paid": format_money(s, row["amount_paid"]),
        "payment_status": "paid" if row["amount_paid"] >= row["total"]
                          else "unpaid" if row["amount_paid"] == 0 else "part paid",
        "status": row["status"],
    }
    refund = ctx.conn.execute("SELECT * FROM refunds WHERE booking_id = ?", (row["id"],)).fetchone()
    if refund:
        view["refund"] = format_money(s, refund["amount"])
        view["cancelled_on"] = row["cancelled_on"]
    return view


# --------------------------------------------------------------------------
# The six tools
# --------------------------------------------------------------------------

def find_booking(ctx: ToolContext, booking_id: str, phone: str) -> dict:
    """Look up a booking. Needs the booking number AND the guest's phone."""
    try:
        return {"ok": True, "booking": _booking_view(ctx, _load_booking(ctx, booking_id, phone))}
    except ToolError as e:
        return _error(e)


def check_availability(ctx: ToolContext, check_in: str, check_out: str, num_guests: int) -> dict:
    """List room types free for the whole stay that fit the guests, with prices."""
    try:
        ci, co = _check_stay(ctx, check_in, check_out)
        guests = _guest_count(num_guests)
        options = []
        for room in ctx.settings.room_types:
            if room.capacity < guests:
                continue  # too small for this party
            left = _rooms_left(ctx.conn, room.code, room.count, ci, co)
            if left > 0:
                q = quote(ctx.settings, room.code, ci, co)
                options.append({
                    "room_type": room.code,
                    "room_name": room.name,
                    "max_guests": room.capacity,
                    "rooms_left": left,
                    "nights": q.nights,
                    "room_total": format_money(ctx.settings, q.room_total),
                    "tax": format_money(ctx.settings, q.tax),
                    "total": format_money(ctx.settings, q.total),
                })
        result = {"ok": True, "check_in": ci.isoformat(), "check_out": co.isoformat(),
                  "num_guests": guests, "available": options}
        if not options:
            biggest = max(r.capacity for r in ctx.settings.room_types)
            result["note"] = (f"No single room fits {guests} guests (largest holds {biggest}). "
                              "Booking several rooms is something only the front desk can do."
                              if guests > biggest else "Every suitable room is taken for those dates.")
        return result
    except ToolError as e:
        return _error(e)


def _guest_count(num_guests) -> int:
    if isinstance(num_guests, bool) or not isinstance(num_guests, int) or num_guests < 1:
        raise ToolError("invalid_guests", "Number of guests must be a whole number of at least 1.")
    return num_guests


def create_booking(ctx: ToolContext, guest_name: str, phone: str, room_type: str,
                   check_in: str, check_out: str, num_guests: int, preview: bool = False) -> dict:
    """Reserve one room. Never sells more rooms than exist.

    With preview=True it runs every check and returns what would be booked,
    but saves nothing (D-43).

    New bookings start unpaid: taking payments is out of scope (D-14, D-33).
    """
    try:
        name = (guest_name or "").strip()
        if not name:
            raise ToolError("invalid_name", "A guest name is needed to book.")
        key = _phone_key(phone)
        ci, co = _check_stay(ctx, check_in, check_out)
        guests = _guest_count(num_guests)
        try:
            room = ctx.settings.room(str(room_type).strip().lower())
        except KeyError:
            codes = ", ".join(r.code for r in ctx.settings.room_types)
            raise ToolError("unknown_room_type", f"Unknown room type '{room_type}'. Choose from: {codes}.")
        if guests > room.capacity:
            raise ToolError("too_many_guests",
                            f"A {room.name} holds at most {room.capacity} guests; {guests} were requested.")
        price = quote(ctx.settings, room.code, ci, co)
        today = ctx.now().date().isoformat()
        full = ToolError("no_availability", f"No {room.name} is free for every night from {ci} to {co}.")

        if preview:
            if _rooms_left(ctx.conn, room.code, room.count, ci, co) <= 0:
                raise full
            return {"ok": True, "preview": True, "guest_name": name, "phone": key, "room_name": room.name,
                    "check_in": ci.isoformat(), "check_out": co.isoformat(), "nights": price.nights,
                    "num_guests": guests, "total": format_money(ctx.settings, price.total)}

        # Check and insert under one lock, so two requests can't both take the last room (D-31).
        with write_transaction(ctx.conn) as conn:
            if _rooms_left(conn, room.code, room.count, ci, co) <= 0:
                raise full
            guest_id = _find_or_add_guest(conn, name, key)
            booking_id = _next_booking_id(conn, ctx.settings)
            conn.execute(
                "INSERT INTO bookings (id, guest_id, room_type, check_in, check_out, num_guests,"
                " total, amount_paid, status, created_on) VALUES (?, ?, ?, ?, ?, ?, ?, 0, 'confirmed', ?)",
                (booking_id, guest_id, room.code, ci.isoformat(), co.isoformat(), guests, price.total, today),
            )
        row = _load_booking(ctx, booking_id, key)
        return {"ok": True, "booking": _booking_view(ctx, row)}
    except ToolError as e:
        return _error(e)


def _find_or_add_guest(conn: sqlite3.Connection, name: str, key: str) -> int:
    """Reuse the guest with this phone, or add a new one. Stored as +<digits>."""
    for row in conn.execute("SELECT id, phone FROM guests"):
        if _phone_key(row["phone"]) == key:
            return row["id"]
    return conn.execute("INSERT INTO guests (name, phone) VALUES (?, ?)", (name, "+" + key)).lastrowid


def _next_booking_id(conn: sqlite3.Connection, settings: HotelSettings) -> str:
    prefix = settings.booking_prefix + "-"
    numbers = [int(r[0][len(prefix):]) for r in
               conn.execute("SELECT id FROM bookings WHERE id LIKE ?", (prefix + "%",))]
    return f"{prefix}{max(numbers, default=1000) + 1}"


# Read by the model just before it answers the guest (D-48).
REFUND_RECORDED = ("Tell the guest these amounts only. How and when the money is paid back isn't known here, so don't "
                   "describe it. If they ask, the front desk can tell them.")


def cancel_booking(ctx: ToolContext, booking_id: str, phone: str, preview: bool = False) -> dict:
    """Cancel a booking and record the refund the policy allows (D-32).

    - Cancelled at least `free_until_hours` before check-in time: full refund.
    - Later than that: the first `late_charge_nights` nights are kept.
    - Once check-in time has passed: cannot be cancelled here.
    - Already cancelled: refused, so nothing is ever refunded twice.

    With preview=True it returns the refund the guest would get, but changes
    nothing (D-43).
    """
    try:
        row = _load_booking(ctx, booking_id, phone)
        s = ctx.settings
        if row["status"] == "cancelled":
            raise ToolError("already_cancelled",
                            f"Booking {row['id']} was already cancelled on {row['cancelled_on']}; "
                            "its refund was recorded then and cannot be paid again.")
        now = ctx.now()
        ci, co = date.fromisoformat(row["check_in"]), date.fromisoformat(row["check_out"])
        check_in_at = datetime.combine(ci, time.fromisoformat(s.check_in_time))
        if now >= check_in_at:
            raise ToolError("stay_started",
                            f"Check-in time for {row['id']} has passed ({check_in_at:%Y-%m-%d %H:%M}), "
                            "so it can't be cancelled here. The front desk can help.")

        hours_before = (check_in_at - now).total_seconds() / 3600
        if hours_before >= s.free_cancel_hours:
            charge, reason = 0, f"cancelled {hours_before:.0f} h before check-in: full refund"
        else:
            charge = late_cancel_charge(s, row["room_type"], ci, co)
            reason = (f"cancelled {hours_before:.0f} h before check-in, inside the "
                      f"{s.free_cancel_hours} h window: {s.late_charge_nights} night(s) charged")
        paid = row["amount_paid"]
        refund = max(0, paid - charge)
        kept = paid - refund

        if preview:
            # No `reason` here: it counts hours, so it would differ on every look.
            return {"ok": True, "preview": True, "booking_id": row["id"], "room_name": row["room_name"],
                    "check_in": row["check_in"], "check_out": row["check_out"],
                    "amount_paid": format_money(s, paid), "refund": format_money(s, refund),
                    "charged": format_money(s, kept)}

        with write_transaction(ctx.conn) as conn:
            # `AND status = 'confirmed'` makes this a no-op if another request cancelled it first.
            changed = conn.execute(
                "UPDATE bookings SET status = 'cancelled', cancelled_on = ? WHERE id = ? AND status = 'confirmed'",
                (now.date().isoformat(), row["id"]),
            ).rowcount
            if changed != 1:
                raise ToolError("already_cancelled", f"Booking {row['id']} was already cancelled.")
            conn.execute(
                "INSERT INTO refunds (booking_id, amount, charged, reason, created_on) VALUES (?, ?, ?, ?, ?)",
                (row["id"], refund, kept, reason, now.date().isoformat()),
            )
        return {
            "ok": True,
            "booking_id": row["id"],
            "status": "cancelled",
            "amount_paid": format_money(s, paid),
            "refund": format_money(s, refund),
            "charged": format_money(s, kept),
            "reason": reason,
            "message": REFUND_RECORDED,
        }
    except ToolError as e:
        return _error(e)


# Read by the model just before it answers the guest, so reminders work best here.
NORMAL_TICKET = "Saved for the front desk. No response time is known, so don't say 'soon' or 'shortly'."
URGENT_TICKET = ("Saved as urgent, but nobody has been alerted, so never say help is coming. {emergency}Ask the guest to "
                 "phone the front desk now{front_desk}. No response time is known, so don't say 'soon' or 'shortly'.")


def _urgent_message(settings: HotelSettings) -> str:
    """The numbers themselves, not "the emergency number": the model once left the number out."""
    facts = dict(settings.facts)
    emergency, front_desk = facts.get("emergency"), facts.get("front desk")
    return URGENT_TICKET.format(
        emergency=f"If anyone may be hurt or in danger, start your reply with this: {emergency}. " if emergency else "",
        front_desk=f" ({front_desk})" if front_desk else "")


def escalate_to_human(ctx: ToolContext, category: str, summary: str,
                      booking_id: str | None = None, phone: str | None = None,
                      urgent: bool = False) -> dict:
    """Hand the conversation to the front desk. Always allowed.

    A booking number is linked only if it exists. A phone is stored only if it
    looks like one, so a bad value never stops the hand-off.
    """
    try:
        cat = (category or "").strip().lower()
        text = (summary or "").strip()
        if not cat or not text:
            raise ToolError("invalid_ticket", "A ticket needs a category and a short summary.")
        linked = None
        if booking_id:
            bid = str(booking_id).strip().upper()
            if ctx.conn.execute("SELECT 1 FROM bookings WHERE id = ?", (bid,)).fetchone():
                linked = bid
            else:
                text += f" (guest mentioned booking '{booking_id}', which was not found)"
        try:
            stored_phone = "+" + _phone_key(phone) if phone else None
        except ToolError:
            stored_phone = None
            text += f" (guest gave phone '{phone}')"
        with write_transaction(ctx.conn) as conn:
            ticket = conn.execute(
                "INSERT INTO tickets (booking_id, guest_phone, category, summary, urgent, created_on)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (linked, stored_phone, cat, text, bool(urgent), ctx.now().date().isoformat()),
            ).lastrowid
        return {"ok": True, "ticket_id": f"T-{ticket}", "status": "open", "urgent": bool(urgent),
                "message": _urgent_message(ctx.settings) if urgent else NORMAL_TICKET}
    except ToolError as e:
        return _error(e)


def add_to_ticket(ctx: ToolContext, ticket_id: str, note: str) -> dict:
    """Add the guest's own words to an open ticket (D-62). Nothing already there is changed."""
    try:
        text = " ".join((note or "").split())  # one line, so a guest can't fake a second entry
        if not text:
            raise ToolError("invalid_note", "There is nothing to add.")
        number = re.fullmatch(r"T-([0-9]{1,9})", str(ticket_id or "").strip().upper())
        with write_transaction(ctx.conn) as conn:
            changed = conn.execute(
                "UPDATE tickets SET summary = summary || ? WHERE id = ? AND status = 'open'",
                (f"\nGuest added: {text}", int(number[1]) if number else None),
            ).rowcount
            if not changed:
                raise ToolError("ticket_not_open", "There is no open ticket with that number.")
        return {"ok": True, "ticket_id": f"T-{number[1]}"}
    except ToolError as e:
        return _error(e)
