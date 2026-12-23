"""The tools as an MCP client sees them.

The rules themselves are tested in test_tools.py. These tests cover what the
server adds: tool descriptions, argument passing, threads, a busy database,
and startup checks. Most connect in-process, which is fast; one starts the
server as a separate program, exactly as an AI client would.
"""

import asyncio
import subprocess
import sys
from contextlib import closing
from datetime import datetime, timedelta

import pytest
from conftest import HOTELS_DIR, TODAY
from mcp import Client, StdioServerParameters

from frontdesk import server as server_module
from frontdesk.db import connect
from frontdesk.seed import build_database
from frontdesk.server import build_server
from frontdesk.settings import load_settings

NINE_AM = datetime(TODAY.year, TODAY.month, TODAY.day, 9)
TOOL_ARGUMENTS = {
    "find_booking": {"booking_id", "phone"},
    "check_availability": {"check_in", "check_out", "num_guests"},
    "create_booking": {"guest_name", "phone", "room_type", "check_in", "check_out", "num_guests", "confirmed"},
    "cancel_booking": {"booking_id", "phone", "confirmed"},
    "escalate_to_human": {"category", "summary", "booking_id", "phone", "urgent"},
    "add_to_ticket": {"ticket_id", "note"},
}


def day(n):
    return (TODAY + timedelta(days=n)).isoformat()


class Hotel:
    """A seeded database file plus a server for it."""

    def __init__(self, folder, name):
        self.settings_path = HOTELS_DIR / f"{name}.toml"
        self.db = build_database(self.settings_path, folder / f"{name}.db", TODAY)
        self.server = build_server(load_settings(self.settings_path), self.db, lambda: NINE_AM)

    def ask(self, use_client):
        """Connect a client, run `await use_client(client)`, return its result."""
        async def session():
            async with Client(self.server) as client:
                return await use_client(client)
        return asyncio.run(session())

    def call(self, tool, **arguments):
        return self.ask(lambda client: client.call_tool(tool, arguments))

    def count(self, sql):
        with closing(connect(self.db)) as conn:
            return conn.execute(sql).fetchone()[0]


@pytest.fixture
def seaside_hotel(tmp_path):
    return Hotel(tmp_path, "seaside_inn")


@pytest.fixture
def alpine_hotel(tmp_path):
    return Hotel(tmp_path, "alpine_lodge")


# What the client is offered ------------------------------------------------

def test_offers_exactly_the_six_tools_and_their_inputs(seaside_hotel):
    listed = seaside_hotel.ask(lambda client: client.list_tools()).tools
    # Nothing internal (ctx, the clock) and no refund amount or override input.
    assert {t.name: set(t.input_schema["properties"]) for t in listed} == TOOL_ARGUMENTS


def test_every_tool_and_input_is_described(seaside_hotel):
    for tool in seaside_hotel.ask(lambda client: client.list_tools()).tools:
        assert tool.description
        for name, schema in tool.input_schema["properties"].items():
            assert schema.get("description"), f"{tool.name}.{name} has no description"


def test_only_lookups_are_marked_read_only(seaside_hotel):
    listed = seaside_hotel.ask(lambda client: client.list_tools()).tools
    assert {t.name for t in listed if t.annotations.read_only_hint} == {"find_booking", "check_availability"}
    assert {t.name for t in listed if t.annotations.destructive_hint} == {"cancel_booking"}


# Calling tools -------------------------------------------------------------

def test_changes_are_saved_between_calls(seaside_hotel):
    booked = seaside_hotel.call("create_booking", guest_name="Ivy Shah", phone="5550100050", room_type="double",
                                check_in=day(30), check_out=day(32), num_guests=2, confirmed=True).structured_content
    found = seaside_hotel.call("find_booking", booking_id=booked["booking"]["booking_id"], phone="555-010-0050")
    assert found.structured_content["booking"]["guest_name"] == "Ivy Shah"


def test_without_confirmed_nothing_changes(seaside_hotel):
    result = seaside_hotel.call("cancel_booking", booking_id="SEA-1002", phone="5550100002").structured_content
    assert result["preview"] and result["refund"] == "3360.00 INR"
    assert seaside_hotel.count("SELECT count(*) FROM bookings WHERE id = 'SEA-1002' AND status = 'confirmed'") == 1


def test_a_broken_rule_is_an_answer_not_a_protocol_error(seaside_hotel):
    result = seaside_hotel.call("cancel_booking", booking_id="SEA-1004", phone="5550100004")
    assert not result.is_error
    assert result.structured_content["error"] == "already_cancelled"


def test_invented_inputs_have_no_effect(seaside_hotel):
    result = seaside_hotel.call("cancel_booking", booking_id="SEA-1002", phone="5550100002",
                                confirmed=True, refund="7392.00 INR", override=True, reason="owner approved")
    assert result.structured_content["refund"] == "3360.00 INR"


@pytest.mark.parametrize("arguments", [{}, {"check_in": day(1), "check_out": day(2), "num_guests": "two"}],
                         ids=["missing", "wrong-type"])
def test_malformed_calls_are_rejected(seaside_hotel, arguments):
    assert seaside_hotel.call("check_availability", **arguments).is_error


def test_second_hotel_uses_its_own_settings(alpine_hotel):
    result = alpine_hotel.call("cancel_booking", booking_id="ALP-1002", phone="5550100002")
    assert result.structured_content["refund"] == "0.00 EUR"


# Several requests at once --------------------------------------------------

def test_simultaneous_guests_cannot_overbook(alpine_hotel):
    async def rush(client):
        return await asyncio.gather(*(
            client.call_tool("create_booking", {
                "guest_name": f"Guest {i}", "phone": f"55501002{i:02d}", "room_type": "chalet",
                "check_in": day(50), "check_out": day(52), "num_guests": 2, "confirmed": True})
            for i in range(12)))

    results = [r.structured_content for r in alpine_hotel.ask(rush)]
    assert sum(r["ok"] for r in results) == 1  # Alpine has a single chalet
    assert {r["error"] for r in results if not r["ok"]} == {"no_availability"}


def test_simultaneous_cancels_refund_once(seaside_hotel):
    async def rush(client):
        return await asyncio.gather(*(
            client.call_tool("cancel_booking", {"booking_id": "SEA-1001", "phone": "5550100001", "confirmed": True})
            for _ in range(12)))

    results = [r.structured_content for r in seaside_hotel.ask(rush)]
    assert sum(r["ok"] for r in results) == 1
    assert {r["error"] for r in results if not r["ok"]} == {"already_cancelled"}
    assert seaside_hotel.count("SELECT count(*) FROM refunds WHERE booking_id = 'SEA-1001'") == 1


# When the database misbehaves ----------------------------------------------

def test_locked_database_gives_a_retryable_error(seaside_hotel, monkeypatch):
    def impatient_connect(path):
        conn = connect(path)
        conn.execute("PRAGMA busy_timeout = 0")  # don't wait the usual 5 seconds
        return conn

    monkeypatch.setattr(server_module, "connect", impatient_connect)
    cancel = {"booking_id": "SEA-1001", "phone": "5550100001", "confirmed": True}
    with closing(connect(seaside_hotel.db)) as other:
        other.execute("BEGIN IMMEDIATE")  # another program is in the middle of a write
        blocked = seaside_hotel.call("cancel_booking", **cancel).structured_content
        other.rollback()
    assert blocked["error"] == "temporarily_unavailable"
    assert seaside_hotel.call("cancel_booking", **cancel).structured_content["ok"]  # the retry works


def test_real_faults_do_not_leak_details(seaside_hotel):
    with closing(connect(seaside_hotel.db)) as conn:
        conn.execute("DROP TABLE tickets")
    result = seaside_hotel.call("escalate_to_human", category="complaint", summary="Noise")
    assert result.is_error
    assert "tickets" not in result.content[0].text


# The real program ----------------------------------------------------------

def server_args(hotel, db):
    return ["-m", "frontdesk.server", "--hotel", str(hotel), "--db", str(db), "--now", NINE_AM.isoformat()]


def test_all_six_tools_work_over_stdio(seaside_hotel):
    """Phase 1's finish line."""
    calls = {
        "find_booking": {"booking_id": "SEA-1001", "phone": "5550100001"},
        "check_availability": {"check_in": day(10), "check_out": day(12), "num_guests": 2},
        "create_booking": {"guest_name": "Ivy", "phone": "5550100050", "room_type": "single",
                           "check_in": day(10), "check_out": day(12), "num_guests": 1, "confirmed": True},
        "cancel_booking": {"booking_id": "SEA-1002", "phone": "5550100002", "confirmed": True},
        "escalate_to_human": {"category": "discount", "summary": "Wants 10% off"},
        "add_to_ticket": {"ticket_id": "T-1", "note": "For 2 nights"},
    }

    async def session():
        program = StdioServerParameters(command=sys.executable,
                                        args=server_args(seaside_hotel.settings_path, seaside_hotel.db))
        async with Client(program, read_timeout_seconds=20) as client:
            return {name: (await client.call_tool(name, args)).structured_content for name, args in calls.items()}

    results = asyncio.run(session())
    assert {name: r["ok"] for name, r in results.items()} == dict.fromkeys(TOOL_ARGUMENTS, True)
    assert results["cancel_booking"]["refund"] == "3360.00 INR"  # so --now was respected


@pytest.mark.parametrize("problem, message", [("missing", "No database at"), ("other-hotel", "was built for"),
                                              ("not-a-database", "not a FrontDesk database")])
def test_refuses_to_start_with_the_wrong_database(tmp_path, alpine_hotel, problem, message):
    junk = tmp_path / "junk.db"
    junk.write_text("this is not a database, just some text " * 50)
    db = {"missing": tmp_path / "nope.db", "other-hotel": alpine_hotel.db, "not-a-database": junk}[problem]
    done = subprocess.run([sys.executable, *server_args(HOTELS_DIR / "seaside_inn.toml", db)],
                          capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL)
    assert done.returncode != 0 and message in done.stderr
    assert not (tmp_path / "nope.db").exists()  # and it didn't create an empty one


def test_an_urgent_ticket_reaches_the_database(seaside_hotel):
    result = seaside_hotel.call("escalate_to_human", category="room problem", summary="Water leak", urgent=True)
    assert result.structured_content["urgent"] is True
    assert seaside_hotel.count("SELECT urgent FROM tickets") == 1
