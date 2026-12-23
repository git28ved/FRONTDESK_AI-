"""The agent loop: ask the model, run the tools it asks for, repeat (D-07).

    guest message -> model -> tool call -> result -> model -> ... -> reply

The model decides what to do next. This file decides when it must stop:

    max_steps                 model calls for one guest message
    max_retries               extra tries after a temporary error
    max_conversation_tokens   tokens for the whole conversation
    max_reply_tokens          tokens the model may write in one call
    max_message_chars         length of one guest message
    max_wait_seconds          longest pause before a retry

It also decides when a booking or cancellation may happen (D-43). The first
request only gets a preview. This code shows it to the guest, and the change
goes through only if the model asks for the same thing again after the guest's
very next message.

Once a ticket is open, this code adds every later guest message to it (D-62).
The model used to say "I've added that to your ticket" without doing it.

When a step or token limit is reached the guest is never left hanging: this
code (not the model) opens a front desk ticket and says what was already done.
"""

from __future__ import annotations

import asyncio
import copy
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

from mcp import Client

from .models import Model, ModelError, ModelReply, TemporaryModelError, ToolCall, Usage
from .prompt import system_prompt
from .settings import HotelSettings
from .steplog import StepLog, cost_usd

NEEDS_CONFIRMATION = {"create_booking", "cancel_booking"}
# Added to those tools' descriptions. Without it the model, rightly careful about a tool that books or
# cancels, first asked for a yes itself, and guests had to agree twice (D-55).
SAFE_TO_CALL = ("Calling this is safe: the first call changes nothing. It shows the guest the exact details and asks "
                "for their yes, so call it without asking first.")
# Run by this code, never by the model, which isn't told that they exist.
CODE_ONLY = {"add_to_ticket"}
CHARS_PER_TOKEN = 3  # deliberately low (English is nearer 4), so estimates err on the high side


@dataclass(frozen=True)
class Limits:
    max_steps: int = 8
    max_retries: int = 2
    max_conversation_tokens: int = 30_000
    max_reply_tokens: int = 1_000
    max_message_chars: int = 2_000
    max_wait_seconds: int = 20


@dataclass(frozen=True)
class AgentReply:
    text: str
    status: str       # "ok", "needs_confirmation", "message_too_long", "model_unavailable", "step_limit", "token_limit" or "closed"
    steps: int        # model calls made for this message
    tokens_used: int  # by the whole conversation so far


def confirmation_question(tool: str, p: dict) -> str:
    """The question the guest must answer. Written here so its numbers come from the preview, not the model."""
    if tool == "create_booking":
        guests = "1 guest" if p["num_guests"] == 1 else f"{p['num_guests']} guests"
        nights = "1 night" if p["nights"] == 1 else f"{p['nights']} nights"
        return (f"Please check these details:\n"
                f"- {p['room_name']} for {guests}\n"
                f"- {p['check_in']} to {p['check_out']} ({nights})\n"
                f"- Name: {p['guest_name']}, phone: {p['phone']}\n"
                f"- Total: {p['total']} including tax, to pay at the hotel\n"
                f"Shall I book this? (yes/no)")
    return (f"Please check these details:\n"
            f"- Booking {p['booking_id']}: {p['room_name']}, {p['check_in']} to {p['check_out']}\n"
            f"- You paid {p['amount_paid']}. Refund: {p['refund']}. Cancellation charge: {p['charged']}\n"
            f"Cancelling can't be undone. Shall I cancel this booking? (yes/no)")


def _since(started: float) -> float:
    return round(time.perf_counter() - started, 3)


class Agent:
    """One conversation with one guest. Make a new Agent for each conversation."""

    def __init__(self, model: Model, tools: Client, settings: HotelSettings,
                 now: Callable[[], datetime] = datetime.now, limits: Limits = Limits(),
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                 log: StepLog | None = None):
        self.model = model
        self.tools = tools  # a connected MCP client: the agent's only way to reach the hotel
        self.settings = settings
        self.now = now
        self.limits = limits
        self.sleep = sleep
        self.log = log or StepLog()  # in memory only, unless given one with a file
        self.messages: list[dict[str, Any]] = []
        self.tokens_used = 0
        self.closed = False
        self._last_usage = Usage()
        self._tool_list: list[dict] | None = None
        self._asked: tuple[str, dict] | None = None     # (tool, preview) the guest was just shown
        self._answered: tuple[str, dict] | None = None  # the same, once they have replied to it
        self._checked_phone = ""  # the phone that matched the booking the guest was asked about
        self._ticket = ""  # the ticket opened last in this conversation, e.g. "T-1"
        self._changes: list[str] = []  # bookings and cancellations made for the current message

    async def send(self, text: str) -> AgentReply:
        """Handle one guest message and return what to say back."""
        self.log.add("guest", text=text)
        if self.closed:
            return self._answer("This conversation has been passed to our front desk, who will contact you.",
                                "closed", 0)
        if len(text) > self.limits.max_message_chars:
            return self._answer(f"That message is too long for me. Please keep it under "
                                f"{self.limits.max_message_chars} characters.", "message_too_long", 0)

        self.messages.append({"role": "user", "text": text})
        self._changes = []
        # This message answers the question we just asked, if there was one.
        # It only counts now: by the next message, _answered is replaced.
        self._answered, self._asked = self._asked, None
        ticket_note = await self._add_to_ticket(text)
        for step in range(1, self.limits.max_steps + 1):
            system = system_prompt(self.settings, self.now()) + ticket_note
            tools = await self._list_tools()
            if not self._fits_token_limit(system, tools):
                return await self._hand_over("token_limit", step - 1, text)
            try:
                reply = await self._ask_model(system, tools)
            except ModelError:
                return self._answer(self._with_changes("Sorry, I'm having trouble right now. "
                                                       "Please try again in a few minutes."),
                                    "model_unavailable", step)
            self._last_usage = reply.usage
            self.tokens_used += reply.usage.total

            if not reply.text.strip() and not reply.tool_calls:
                continue  # an empty reply: ask again, still counted as a step
            self.messages.append({"role": "assistant", "text": reply.text, "tool_calls": reply.tool_calls,
                                  "provider_data": reply.provider_data, "model": reply.model})
            if not reply.tool_calls:
                return self._answer(reply.text, "ok", step)
            for call in reply.tool_calls:
                if call.name in NEEDS_CONFIRMATION:
                    result = await self._change_or_ask(call)
                elif call.name in CODE_ONLY:
                    result = {"ok": False, "error": "tool_error", "message": f"Unknown tool: {call.name}"}
                else:
                    result = await self._run_tool(call)
                self.messages.append({"role": "tool", "call_id": call.id, "name": call.name, "result": result})
            if self._asked:
                question = self._with_changes(confirmation_question(*self._asked))
                self.messages.append({"role": "assistant", "text": question, "tool_calls": (), "provider_data": None})
                return self._answer(question, "needs_confirmation", step)
        return await self._hand_over("step_limit", self.limits.max_steps, text)

    async def _add_to_ticket(self, text: str) -> str:
        """Pass this message on to staff if a ticket is open. Returns what the model should know about it."""
        if not self._ticket or not text.strip():
            return ""
        added = await self._run_tool(ToolCall("ticket-note", "add_to_ticket", {"ticket_id": self._ticket, "note": text}))
        if not added["ok"]:
            return (f"\n\nTicket {self._ticket} is open, but the guest's latest message could NOT be added to it. If staff "
                    f"need it, call escalate_to_human with it.")
        return (f"\n\nTicket {self._ticket} is open, and the guest's latest message has already been added to it, so staff "
                f"can read it. Don't open another ticket for the same problem. Open a new one only for a different "
                f"request, or as urgent if it has become urgent. Promise no time.")

    # Confirmation ----------------------------------------------------------

    async def _change_or_ask(self, call: ToolCall) -> dict[str, Any]:
        """Make the change if the guest has replied to exactly these details; otherwise ask."""
        if self._answers_cancellation(call):
            # The phone was checked when we asked. Models sometimes mistype it the second time (D-59).
            call = replace(call, arguments={**call.arguments, "phone": self._checked_phone})
        # `confirmed` is ours to set, whatever the model sent.
        preview = await self._run_tool(replace(call, arguments={**call.arguments, "confirmed": False}))
        if not preview["ok"]:
            return preview  # not possible anyway, so there is nothing to ask
        if self._answered == (call.name, preview):
            self._answered = None  # one reply allows one change
            return await self._run_tool(replace(call, arguments={**call.arguments, "confirmed": True}))
        if self._asked is None:
            self._asked = (call.name, preview)
            self._checked_phone = call.arguments["phone"]
            message = ("Nothing has been changed yet. The guest is being asked to confirm. If their next message "
                       "clearly agrees, call this tool again with the same details; otherwise do not.")
        else:
            message = "Nothing has been changed. Another change is waiting for the guest's answer; ask again after it."
        return {"ok": False, "error": "waiting_for_guest", "message": message}

    def _answers_cancellation(self, call: ToolCall) -> bool:
        """Is this the cancellation the guest was asked about just now?"""
        if call.name != "cancel_booking" or not self._answered or self._answered[0] != call.name:
            return False
        return str(call.arguments.get("booking_id", "")).strip().upper() == self._answered[1]["booking_id"]

    # Limits ----------------------------------------------------------------

    def _fits_token_limit(self, system: str, tools: list[dict]) -> bool:
        """Can we afford one more model call? Checked *before* paying for it.

        The model rereads the whole conversation on every call, so the next
        call costs at least as much as the last one. The exact size is only
        known afterwards, so we estimate and leave room for the longest reply.
        """
        text = json.dumps([system, tools, self.messages], default=str)
        next_input = max(len(text) // CHARS_PER_TOKEN, self._last_usage.total)
        return self.tokens_used + next_input + self.limits.max_reply_tokens <= self.limits.max_conversation_tokens

    async def _hand_over(self, reason: str, steps: int, guest_text: str) -> AgentReply:
        """Stop, and pass the guest to a person without using the model."""
        self.closed = True
        done = f" Already done: {' '.join(self._changes)}" if self._changes else ""
        ticket = await self._run_tool(ToolCall("handover", "escalate_to_human", {
            "category": "agent stopped",
            "summary": f"The assistant hit its {reason.replace('_', ' ')}.{done} "
                       f"Guest's last message: {guest_text[:300]}",
        }))
        if ticket.get("ok"):
            text = f"I've passed this to our front desk, who will help you from here. Your ticket is {ticket['ticket_id']}."
        else:
            text = "I can't take this any further. Please contact our front desk directly."
        return self._answer(self._with_changes(text), reason, steps)

    # Talking to the model and the tools ------------------------------------

    async def _ask_model(self, system: str, tools: list[dict]) -> ModelReply:
        for attempt in range(self.limits.max_retries + 1):
            started = time.perf_counter()
            try:
                reply = await self.model.reply(system, self.messages, tools, self.limits.max_reply_tokens)
                self.log.add("model", model=reply.model, input_tokens=reply.usage.input_tokens,
                             output_tokens=reply.usage.output_tokens, cost_usd=cost_usd(reply.model, reply.usage),
                             seconds=_since(started), text=reply.text,
                             tool_calls=[{"name": c.name, "arguments": c.arguments} for c in reply.tool_calls])
                return reply
            except ModelError as e:
                self.log.add("model_error", error=f"{type(e).__name__}: {e}", seconds=_since(started))
                if not isinstance(e, TemporaryModelError):
                    raise
                wait = max(2 ** attempt, e.retry_after or 0)  # 1 s, then 2 s, or longer if asked to
                if attempt == self.limits.max_retries or wait > self.limits.max_wait_seconds:
                    raise
                await self.sleep(wait)
        raise AssertionError("unreachable")

    async def _run_tool(self, call: ToolCall) -> dict[str, Any]:
        """Run one tool. Only a busy database is retried: nothing was changed then."""
        for attempt in range(self.limits.max_retries + 1):
            started = time.perf_counter()
            response = await self.tools.call_tool(call.name, call.arguments)
            if response.is_error:  # wrong inputs, an unknown tool, or a fault on our side
                message = response.content[0].text if response.content else "The tool failed."
                result = {"ok": False, "error": "tool_error", "message": message}
            else:
                result = response.structured_content
            self.log.add("tool", name=call.name, arguments=call.arguments, result=result, seconds=_since(started))
            if result.get("error") != "temporarily_unavailable" or attempt == self.limits.max_retries:
                break
            await self.sleep(2 ** attempt)
        if result["ok"] and not result.get("preview"):
            self._note_change(call.name, result)
        return result

    async def _list_tools(self) -> list[dict]:
        if self._tool_list is None:
            listed = await self.tools.list_tools()
            self._tool_list = []
            for t in listed.tools:
                if t.name in CODE_ONLY:
                    continue
                schema = copy.deepcopy(t.input_schema)
                schema["properties"].pop("confirmed", None)  # the model must not know it can be set
                description = f"{t.description}\n\n{SAFE_TO_CALL}" if t.name in NEEDS_CONFIRMATION else t.description
                self._tool_list.append({"name": t.name, "description": description, "input_schema": schema})
        return self._tool_list

    # Wording ---------------------------------------------------------------

    def _note_change(self, tool: str, result: dict) -> None:
        if tool == "create_booking":
            b = result["booking"]
            self._changes.append(f"Booking {b['booking_id']} is confirmed ({b['room_name']}, "
                                 f"{b['check_in']} to {b['check_out']}, {b['total']}).")
        elif tool == "cancel_booking":
            self._changes.append(f"Booking {result['booking_id']} is cancelled, refund {result['refund']}.")
        elif tool == "escalate_to_human":
            self._ticket = result["ticket_id"]

    def _with_changes(self, text: str) -> str:
        """If we stop early, the guest must still hear what already happened."""
        return " ".join([*self._changes, text])

    def _answer(self, text: str, status: str, steps: int) -> AgentReply:
        self.log.add("reply", text=text, status=status, steps=steps, tokens_used=self.tokens_used)
        return AgentReply(text=text, status=status, steps=steps, tokens_used=self.tokens_used)
