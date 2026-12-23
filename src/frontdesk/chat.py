"""Chat with the hotel agent in the terminal, using a real model.

    python -m frontdesk.chat

It uses a throwaway copy of the sample data, so nothing you do is kept. Each
message uses a few of the day's free requests. Every step is saved in logs/. Press Ctrl+D or type "quit" to stop.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import tempfile
from datetime import date, datetime
from pathlib import Path

import httpx2
from mcp import Client, StdioServerParameters

from .agent import Agent
from .providers import build_model, load_keys
from .seed import build_database
from .settings import load_settings
from .steplog import StepLog, describe_summary


async def chat(hotel: Path) -> None:
    settings = load_settings(hotel)
    keys = load_keys()
    log = StepLog(f"logs/chat-{datetime.now():%Y%m%d-%H%M%S}.jsonl")
    with tempfile.TemporaryDirectory() as folder:
        db = build_database(hotel, Path(folder) / "chat.db", date.today())
        server = StdioServerParameters(command=sys.executable,
                                       args=["-m", "frontdesk.server", "--hotel", str(hotel), "--db", str(db)])
        async with httpx2.AsyncClient() as web, Client(server) as tools:
            agent = Agent(build_model(web, keys), tools, settings, log=log)
            print(f"{settings.name}: Hello! How can I help? (sample booking: "
                  f"{settings.booking_prefix}-1002, phone 555-010-0002)\n")
            while not agent.closed:
                try:
                    text = await asyncio.to_thread(input, "You: ")
                except EOFError:
                    break
                if text.strip().lower() in ("quit", "exit"):
                    break
                if not text.strip():
                    continue
                before = len(agent.messages)
                reply = await agent.send(text)
                for m in agent.messages[before:]:
                    if m["role"] == "tool":
                        outcome = "ok" if m["result"]["ok"] else m["result"]["error"]
                        print(f"   [tool {m['name']}: {outcome}]")
                model = next((m["model"] for m in reversed(agent.messages) if m.get("model")), "no model")
                print(f"\n{settings.name}: {reply.text}\n")
                print(f"   [{model} | {reply.status} | {reply.steps} calls | {reply.tokens_used} tokens so far]\n")
    if log.entries:
        print(f"\n{describe_summary(log.entries)}\nFull log: python -m frontdesk.steplog {log.path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the hotel agent in the terminal.")
    parser.add_argument("--hotel", type=Path, default=Path("hotels/alpine_lodge.toml"), help="hotel settings file")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="   [%(message)s]")
    asyncio.run(chat(args.hotel))


if __name__ == "__main__":
    main()
