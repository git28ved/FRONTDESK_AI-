"""The public demo: one chat page, and the limits that keep it free and safe.

    python -m frontdesk.web        then open http://localhost:8000

Every conversation gets its own fresh copy of the sample hotel (D-56), so
visitors can't disturb each other and the data never gets old. The copy is
deleted when the conversation ends or has been idle for a while.

Nothing a visitor types is written to disk: the step log stays in memory.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import secrets
import tempfile
import time
from collections import defaultdict, deque
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import date, datetime
from importlib.resources import files
from pathlib import Path

import httpx2
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from mcp import Client
from pydantic import BaseModel

from .agent import Agent
from .models import Model
from .providers import build_model, load_keys
from .seed import build_database
from .server import build_server
from .settings import HotelSettings, load_settings


@dataclass(frozen=True)
class WebLimits:
    messages_per_minute: int = 6      # one visitor
    messages_per_day: int = 25        # one visitor, so nobody uses up everyone's share
    model_calls_per_day: int = 90     # all visitors together; Groq's free plan allows 100
    open_conversations: int = 100     # kept in memory at once
    idle_minutes: int = 30            # then a conversation is forgotten


class Message(BaseModel):
    text: str
    conversation: str | None = None


@dataclass
class Conversation:
    agent: Agent
    folder: tempfile.TemporaryDirectory
    db: Path
    last_used: float
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class Refused(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


class Allowance:
    """Counts messages and model calls. It lives in memory, so a restart starts again from zero."""

    def __init__(self, limits: WebLimits, clock: Callable[[], float], today: Callable[[], date]):
        self.limits, self.clock, self.today = limits, clock, today
        self._new_day()

    def _new_day(self) -> None:
        self.day, self.model_calls = self.today(), 0
        self.per_day: dict[str, int] = defaultdict(int)
        self.recent: dict[str, deque[float]] = defaultdict(deque)

    def take(self, visitor: str) -> None:
        """Count one message, or refuse it."""
        if self.today() != self.day:
            self._new_day()
        if self.model_calls >= self.limits.model_calls_per_day:
            raise Refused(429, "The demo has used up its free AI requests for today. Please come back tomorrow.")
        if self.per_day[visitor] >= self.limits.messages_per_day:
            raise Refused(429, "You've reached today's message limit for this demo. Please come back tomorrow.")
        recent, now = self.recent[visitor], self.clock()
        while recent and now - recent[0] >= 60:
            recent.popleft()
        if len(recent) >= self.limits.messages_per_minute:
            raise Refused(429, "That's a lot of messages at once. Please wait a minute.")
        recent.append(now)
        self.per_day[visitor] += 1


class Conversations:
    """The open conversations. The random id is the only way to reach one."""

    def __init__(self, hotel: Path, settings: HotelSettings, new_model: Callable[[], Model],
                 limits: WebLimits, clock: Callable[[], float]):
        self.hotel, self.settings, self.new_model = hotel, settings, new_model
        self.limits, self.clock = limits, clock
        self.open: dict[str, Conversation] = {}

    def get(self, key: str | None) -> tuple[str, Conversation]:
        self._forget_idle()
        if key is None:
            return self._start()
        if key not in self.open:
            raise Refused(410, "This conversation has ended. Please start a new one.")
        self.open[key].last_used = self.clock()
        return key, self.open[key]

    def _start(self) -> tuple[str, Conversation]:
        if len(self.open) >= self.limits.open_conversations:
            raise Refused(503, "The demo is busy right now. Please try again in a few minutes.")
        folder = tempfile.TemporaryDirectory(prefix="frontdesk-")
        db = build_database(self.hotel, Path(folder.name) / "hotel.db", date.today())
        # `tools` is filled in for each message, see `chat` below.
        agent = Agent(self.new_model(), None, self.settings)
        key = secrets.token_urlsafe(16)
        self.open[key] = Conversation(agent, folder, db, self.clock())
        return key, self.open[key]

    def _forget_idle(self) -> None:
        oldest = self.clock() - self.limits.idle_minutes * 60
        for key in [k for k, c in self.open.items() if c.last_used < oldest and not c.lock.locked()]:
            self.open.pop(key).folder.cleanup()

    def close(self) -> None:
        for c in self.open.values():
            c.folder.cleanup()
        self.open.clear()


def steps(entries: list[dict]) -> list[str]:
    """What the page shows under a reply: which model answered, and what each tool did."""
    shown = []
    for e in entries:
        if e["event"] == "model" and f"model: {e['model']}" not in shown:
            shown.append(f"model: {e['model']}")
        elif e["event"] == "tool":
            result = e["result"]
            shown.append(f"{e['name']}: " + (result["error"] if not result["ok"] else
                                            "preview only" if result.get("preview") else "done"))
    return shown


def create_app(hotel: Path, new_model: Callable[[], Model] | None = None, limits: WebLimits = WebLimits(),
               clock: Callable[[], float] = time.monotonic, today: Callable[[], date] = date.today,
               ip_header: str | None = None) -> FastAPI:
    """Tests pass their own model and clock. Without a model, the real ones are used."""
    settings = load_settings(hotel)
    allowance = Allowance(limits, clock, today)
    page = (files("frontdesk").joinpath("page.html").read_text(encoding="utf-8")
            .replace("{{hotel}}", settings.name).replace("{{prefix}}", settings.booking_prefix))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with httpx2.AsyncClient() as web:
            keys = {} if new_model else load_keys()
            app.state.chats = Conversations(hotel, settings, new_model or (lambda: build_model(web, keys)), limits, clock)
            if not new_model:
                build_model(web, keys)  # no key: stop now, not at the first visitor
            yield
            app.state.chats.close()

    app = FastAPI(title=f"{settings.name} demo", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(Refused)
    async def refused(request: Request, e: Refused) -> JSONResponse:
        return JSONResponse({"error": e.message}, status_code=e.status)

    @app.get("/", response_class=HTMLResponse)
    async def home() -> HTMLResponse:
        return HTMLResponse(page, headers={
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                                       "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
            "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer"})

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/chat")
    async def chat(message: Message, request: Request) -> dict:
        if not message.text.strip():
            raise Refused(422, "Please type a message.")
        # Behind a host's proxy, every request seems to come from the proxy. The host says which header holds the
        # visitor's address; a header that visitors could set themselves must not be used here.
        visitor = (request.headers.get(ip_header) if ip_header else None) or (request.client.host if request.client else "?")
        allowance.take(visitor)
        key, c = request.app.state.chats.get(message.conversation)
        if c.lock.locked():
            raise Refused(409, "I'm still answering your last message.")
        async with c.lock:
            before = len(c.agent.log.entries)
            # An MCP connection must be opened and closed by the same request. It is in-process, so this is quick.
            async with Client(build_server(settings, c.db)) as tools:
                c.agent.tools = tools
                reply = await c.agent.send(message.text)
            new = c.agent.log.entries[before:]
            allowance.model_calls += sum(e["event"] in ("model", "model_error") for e in new)
            c.last_used = clock()
        return {"conversation": key, "text": reply.text, "status": reply.status, "steps": steps(new)}

    return app


def main() -> None:
    import uvicorn
    parser = argparse.ArgumentParser(description="Run the chat page.")
    parser.add_argument("--hotel", type=Path, default=Path("hotels/alpine_lodge.toml"), help="hotel settings file")
    parser.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 inside a container")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    app = create_app(args.hotel, ip_header=os.environ.get("CLIENT_IP_HEADER"))
    # No access log: it would record visitors' addresses. One process only, because conversations live in memory.
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()
