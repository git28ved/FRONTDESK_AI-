"""The MCP server: makes the six tools callable by any MCP client.

This file adds no business rules. It describes each tool to the model, opens
a database connection for the call, and hands over to `tools.py` (D-04).

Run it (an MCP client normally starts it for you):
    python -m frontdesk.server --hotel hotels/seaside_inn.toml --db data/frontdesk.db

It talks to the client over stdin/stdout, so nothing here may print():
a stray line on stdout would corrupt the conversation. Logs go to stderr.
"""

from __future__ import annotations

import argparse
import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

from mcp.server import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from . import tools
from .db import connect
from .settings import HotelSettings, load_settings

# Input types. The descriptions are sent to the model with each tool.
BookingId = Annotated[str, Field(description="Booking number, e.g. SEA-1001")]
Phone = Annotated[str, Field(description="Guest's phone number, at least 10 digits, any format")]
CheckIn = Annotated[str, Field(description="Arrival date, YYYY-MM-DD")]
CheckOut = Annotated[str, Field(description="Departure date, YYYY-MM-DD")]
Guests = Annotated[int, Field(description="Number of people staying in the room")]

Confirmed = Annotated[bool, Field(description="Leave false to get a preview that changes nothing. Set true only "
                                              "after the guest has seen that preview and agreed to it")]

# Hints that tell a client how careful to be with a tool. They are advice
# only: the real protection is the rules in tools.py.
READS = ToolAnnotations(read_only_hint=True, open_world_hint=False)
ADDS = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False)
DESTROYS = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False)


def _is_busy(e: sqlite3.OperationalError) -> bool:
    """True if the database was only locked by someone else, so a retry may work."""
    # The low byte is the main error code; higher bits add detail.
    return (getattr(e, "sqlite_errorcode", 0) & 0xFF) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


def build_server(settings: HotelSettings, db_path: str | Path,
                 now: Callable[[], datetime] = datetime.now) -> MCPServer:
    """Create the server for one hotel. Tests call this directly with a fixed clock."""

    def run(tool: Callable[..., dict], *args) -> dict[str, Any]:
        # MCP runs each call on its own worker thread, and a SQLite connection
        # only works on the thread that opened it. So: one connection per call (D-37).
        with closing(connect(db_path)) as conn:
            try:
                return tool(tools.ToolContext(conn, settings, now), *args)
            except sqlite3.OperationalError as e:
                if not _is_busy(e):
                    raise  # a real fault: MCP logs it and hides the details from the client
                return {"ok": False, "error": "temporarily_unavailable",
                        "message": "The booking system is busy and nothing was changed. Try again."}

    server = MCPServer(
        name="frontdesk",
        instructions=f"Booking tools for {settings.name}. Prices are in {settings.currency} and include tax.",
        log_level="WARNING",
    )

    @server.tool(annotations=READS)
    def find_booking(booking_id: BookingId, phone: Phone) -> dict[str, Any]:
        """Look up one booking: dates, room, guests, payment and status.

        Needs both the booking number and the phone number it was made with.
        """
        return run(tools.find_booking, booking_id, phone)

    @server.tool(annotations=READS)
    def check_availability(check_in: CheckIn, check_out: CheckOut, num_guests: Guests) -> dict[str, Any]:
        """List the room types free for a whole stay, with the total price of each.

        Only rooms large enough for the party are listed.
        """
        return run(tools.check_availability, check_in, check_out, num_guests)

    @server.tool(annotations=ADDS)
    def create_booking(
        guest_name: Annotated[str, Field(description="Full name of the guest")],
        phone: Phone,
        room_type: Annotated[str, Field(description="room_type code returned by check_availability")],
        check_in: CheckIn,
        check_out: CheckOut,
        num_guests: Guests,
        confirmed: Confirmed = False,
    ) -> dict[str, Any]:
        """Reserve one room. The booking starts unpaid; the guest pays at the hotel."""
        return run(tools.create_booking, guest_name, phone, room_type, check_in, check_out, num_guests, not confirmed)

    @server.tool(annotations=DESTROYS)
    def cancel_booking(booking_id: BookingId, phone: Phone, confirmed: Confirmed = False) -> dict[str, Any]:
        """Cancel a booking and record the refund. This cannot be undone.

        The refund is worked out from the hotel's policy and cannot be changed.
        """
        return run(tools.cancel_booking, booking_id, phone, not confirmed)

    @server.tool(annotations=ADDS)
    def escalate_to_human(
        category: Annotated[str, Field(description="Short topic, e.g. 'date change', 'discount', 'room problem'")],
        summary: Annotated[str, Field(description="One or two sentences telling staff what the guest needs")],
        booking_id: Annotated[str | None, Field(description="Booking number, if the guest gave one")] = None,
        phone: Annotated[str | None, Field(description="Phone number, if the guest gave one")] = None,
        urgent: Annotated[bool, Field(description="True only if someone may be unsafe, the guest can't get into or "
                                                  "use their room, or damage is getting worse")] = False,
    ) -> dict[str, Any]:
        """Open a ticket for the front desk when the other tools cannot help.

        Use it for date changes, group bookings, discounts, complaints, problems in a room, or when the guest asks for a person.
        """
        return run(tools.escalate_to_human, category, summary, booking_id, phone, urgent)

    @server.tool(annotations=ADDS)
    def add_to_ticket(
        ticket_id: Annotated[str, Field(description="Ticket number, e.g. T-1")],
        note: Annotated[str, Field(description="What the guest said, in their own words")],
    ) -> dict[str, Any]:
        """Add something the guest said to a ticket that is still open."""
        return run(tools.add_to_ticket, ticket_id, note)

    return server


def check_database(settings: HotelSettings, db_path: Path) -> None:
    """Stop at startup if the database is missing or belongs to another hotel."""
    if not db_path.is_file():  # sqlite3.connect() would silently create an empty one
        raise SystemExit(f"No database at {db_path}. Build it with: python -m frontdesk.seed --db {db_path}")
    with closing(connect(db_path)) as conn:
        try:
            row = conn.execute("SELECT value FROM meta WHERE key = 'hotel_code'").fetchone()
        except sqlite3.DatabaseError as e:
            raise SystemExit(f"{db_path} is not a FrontDesk database: {e}")
    if row is None or row["value"] != settings.code:
        found = row["value"] if row else "no hotel"
        raise SystemExit(f"{db_path} was built for '{found}', but the settings file is for '{settings.code}'.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the FrontDesk AI MCP server over stdin/stdout.")
    parser.add_argument("--hotel", default="hotels/seaside_inn.toml", help="hotel settings file")
    parser.add_argument("--db", type=Path, default=Path("data/frontdesk.db"), help="database built by frontdesk.seed")
    parser.add_argument("--now", type=datetime.fromisoformat, default=None,
                        help="freeze the clock, e.g. 2027-01-15T09:00 (for tests and evals)")
    args = parser.parse_args()

    settings = load_settings(args.hotel)
    check_database(settings, args.db)
    now = (lambda: args.now) if args.now else datetime.now
    build_server(settings, args.db, now).run("stdio")


if __name__ == "__main__":
    main()
