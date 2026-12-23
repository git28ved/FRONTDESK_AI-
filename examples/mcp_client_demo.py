"""Call the five guest tools through a real MCP client.

Starts the server as a separate program, exactly as an AI client would, on a
throwaway copy of the sample data with the clock frozen at 15 Jan 2027, 09:00.

    python examples/mcp_client_demo.py
"""

import asyncio
import json
import sys
import tempfile
from datetime import date
from pathlib import Path

from mcp import Client, StdioServerParameters

from frontdesk.seed import build_database

HOTEL = Path(__file__).parent.parent / "hotels" / "seaside_inn.toml"

CALLS = [
    ("find_booking", {"booking_id": "SEA-1001", "phone": "555-010-0001"}),
    ("check_availability", {"check_in": "2027-01-25", "check_out": "2027-01-27", "num_guests": 2}),
    ("create_booking", {"guest_name": "Ivy Shah", "phone": "555-010-0050", "room_type": "double",
                        "check_in": "2027-01-25", "check_out": "2027-01-27", "num_guests": 2, "confirmed": True}),
    ("cancel_booking", {"booking_id": "SEA-1002", "phone": "555-010-0002"}),  # a preview: changes nothing
    ("cancel_booking", {"booking_id": "SEA-1002", "phone": "555-010-0002", "confirmed": True}),
    ("escalate_to_human", {"category": "discount", "summary": "Guest asks for 10% off."}),
]


async def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        db = build_database(HOTEL, Path(folder) / "demo.db", date(2027, 1, 15))
        server = StdioServerParameters(
            command=sys.executable,
            args=["-m", "frontdesk.server", "--hotel", str(HOTEL), "--db", str(db), "--now", "2027-01-15T09:00"],
        )
        async with Client(server) as client:
            print("Tools offered:", ", ".join(t.name for t in (await client.list_tools()).tools))
            for name, arguments in CALLS:
                result = await client.call_tool(name, arguments)
                print(f"\n> {name}({arguments})")
                print(json.dumps(result.structured_content, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
