"""The agent loop: ask the model, run the tools it asks for, repeat (D-07).

    guest message -> model -> tool call -> result -> model -> ... -> reply

The model decides what to do next. This file decides when it must stop:

    max_steps                 model calls for one guest message
    max_retries               extra tries after a temporary error
    max_conversation_tokens   tokens for the whole conversation
    max_reply_tokens          tokens the model may write in one call
    max_message_chars         length of one guest message

When a step or token limit is reached the guest is never left hanging: this
code (not the model) opens a front desk ticket and says what was already done.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from mcp import Client

from .models import Model, ModelReply, TemporaryModelError, ToolCall, Usage
from .prompt import system_prompt
from .settings import HotelSettings

CHARS_PER_TOKEN = 3  # deliberately low (English is nearer 4), so estimates err on the high side


@dataclass(frozen=True)
class Limits:
    max_steps: int = 8
    max_retries: int = 2
    max_conversation_tokens: int = 30_000
    max_reply_tokens: int = 1_000
    max_message_chars: int = 2_000


@dataclass(frozen=True)
class AgentReply:
    text: str
    status: str       # "ok", "message_too_long", "model_unavailable", "step_limit", "token_limit" or "closed"
    steps: int        # model calls made for this message
    tokens_used: int  # by the whole conversation so far


class Agent:
    """One conversation with one guest. Make a new Agent for each conversation."""

    def __init__(self, model: Model, tools: Client, settings: HotelSettings,
                 now: Callable[[], datetime] = datetime.now, limits: Limits = Limits(),
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep):
        self.model = model
        self.tools = tools  # a connected MCP client: the agent's only way to reach the hotel
        self.settings = settings
        self.now = now
        self.limits = limits
        self.sleep = sleep
        self.messages: list[dict[str, Any]] = []
        self.tokens_used = 0
        self.closed = False
        self._last_usage = Usage()
        self._tool_list: list[dict] | None = None
        self._changes: list[str] = []  # bookings and cancellations made for the current message

    async def send(self, text: str) -> AgentReply:
        """Handle one guest message and return what to say back."""
        if self.closed:
            return self._answer("This conversation has been passed to our front desk, who will contact you.",
                                "closed", 0)
        if len(text) > self.limits.max_message_chars:
            return self._answer(f"That message is too long for me. Please keep it under "
                                f"{self.limits.max_message_chars} characters.", "message_too_long", 0)

        self.messages.append({"role": "user", "text": text})
        self._changes = []
        for step in range(1, self.limits.max_steps + 1):
            system = system_prompt(self.settings, self.now())
            tools = await self._list_tools()
            if not self._fits_token_limit(system, tools):
                return await self._hand_over("token_limit", step - 1, text)
            try:
                reply = await self._ask_model(system, tools)
            except TemporaryModelError:
                return self._answer(self._with_changes("Sorry, I'm having trouble right now. "
                                                       "Please try again in a few minutes."),
                                    "model_unavailable", step)
            self._last_usage = reply.usage
            self.tokens_used += reply.usage.total

            if not reply.text.strip() and not reply.tool_calls:
                continue  # an empty reply: ask again, still counted as a step
            self.messages.append({"role": "assistant", "text": reply.text, "tool_calls": reply.tool_calls,
                                  "provider_data": reply.provider_data})
            if not reply.tool_calls:
                return self._answer(reply.text, "ok", step)
            for call in reply.tool_calls:
                result = await self._run_tool(call)
                self.messages.append({"role": "tool", "call_id": call.id, "name": call.name, "result": result})
        return await self._hand_over("step_limit", self.limits.max_steps, text)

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
            try:
                return await self.model.reply(system, self.messages, tools, self.limits.max_reply_tokens)
            except TemporaryModelError:
                if attempt == self.limits.max_retries:
                    raise
                await self.sleep(2 ** attempt)  # wait 1 s, then 2 s
        raise AssertionError("unreachable")

    async def _run_tool(self, call: ToolCall) -> dict[str, Any]:
        """Run one tool. Only a busy database is retried: nothing was changed then."""
        for attempt in range(self.limits.max_retries + 1):
            response = await self.tools.call_tool(call.name, call.arguments)
            if response.is_error:  # wrong inputs, an unknown tool, or a fault on our side
                message = response.content[0].text if response.content else "The tool failed."
                return {"ok": False, "error": "tool_error", "message": message}
            result = response.structured_content
            if result.get("error") != "temporarily_unavailable" or attempt == self.limits.max_retries:
                break
            await self.sleep(2 ** attempt)
        if result["ok"]:
            self._note_change(call.name, result)
        return result

    async def _list_tools(self) -> list[dict]:
        if self._tool_list is None:
            listed = await self.tools.list_tools()
            self._tool_list = [{"name": t.name, "description": t.description, "input_schema": t.input_schema}
                               for t in listed.tools]
        return self._tool_list

    # Wording ---------------------------------------------------------------

    def _note_change(self, tool: str, result: dict) -> None:
        if tool == "create_booking":
            b = result["booking"]
            self._changes.append(f"Booking {b['booking_id']} is confirmed ({b['room_name']}, "
                                 f"{b['check_in']} to {b['check_out']}, {b['total']}).")
        elif tool == "cancel_booking":
            self._changes.append(f"Booking {result['booking_id']} is cancelled, refund {result['refund']}.")

    def _with_changes(self, text: str) -> str:
        """If we stop early, the guest must still hear what already happened."""
        return " ".join([*self._changes, text])

    def _answer(self, text: str, status: str, steps: int) -> AgentReply:
        return AgentReply(text=text, status=status, steps=steps, tokens_used=self.tokens_used)
