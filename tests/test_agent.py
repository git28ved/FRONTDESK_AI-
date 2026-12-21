"""The agent loop, driven by a scripted model: free, offline and repeatable.

The tools, MCP server and database are real; only the model is a stand-in.
"""

import asyncio
from contextlib import closing
from datetime import datetime

import pytest
from conftest import HOTELS_DIR, TODAY
from mcp import Client

from frontdesk import tools as tool_rules
from frontdesk.agent import Agent, Limits
from frontdesk.db import connect
from frontdesk.models import ModelReply, ScriptedModel, TemporaryModelError, ToolCall, Usage
from frontdesk.prompt import system_prompt
from frontdesk.seed import build_database
from frontdesk.server import build_server
from frontdesk.settings import load_settings

NINE_AM = datetime(TODAY.year, TODAY.month, TODAY.day, 9)
CANCEL = ("cancel_booking", {"booking_id": "SEA-1002", "phone": "5550100002"})
FIND = ("find_booking", {"booking_id": "SEA-1001", "phone": "5550100001"})


def says(text, tokens=100):
    return ModelReply(text=text, usage=Usage(tokens, 0))


def uses(*calls, tokens=100):
    return ModelReply(tool_calls=tuple(ToolCall(f"c{i}", name, args) for i, (name, args) in enumerate(calls)),
                      usage=Usage(tokens, 0))


class Chat:
    def __init__(self, tmp_path):
        self.settings = load_settings(HOTELS_DIR / "seaside_inn.toml")
        self.db = build_database(HOTELS_DIR / "seaside_inn.toml", tmp_path / "chat.db", TODAY)
        self.waits = []

    def run(self, script, *guest_messages, **limits):
        """Play the script against the guest's messages; return every reply."""
        self.model = ScriptedModel(script)

        async def sleep(seconds):
            self.waits.append(seconds)  # record the wait instead of really waiting

        async def session():
            async with Client(build_server(self.settings, self.db, lambda: NINE_AM)) as client:
                self.agent = Agent(self.model, client, self.settings, lambda: NINE_AM, Limits(**limits), sleep)
                return [await self.agent.send(m) for m in guest_messages]
        return asyncio.run(session())

    def query(self, sql):
        with closing(connect(self.db)) as conn:
            return [tuple(r) for r in conn.execute(sql)]

    def tool_results(self):
        return [m["result"] for m in self.agent.messages if m["role"] == "tool"]


@pytest.fixture
def chat(tmp_path):
    return Chat(tmp_path)


# The loop ------------------------------------------------------------------

def test_plain_answer_needs_one_step(chat):
    [r] = chat.run([says("Hello!")], "Hi")
    assert (r.text, r.status, r.steps, r.tokens_used) == ("Hello!", "ok", 1, 100)


def test_tool_result_goes_back_to_the_model(chat):
    [r] = chat.run([uses(CANCEL), says("Cancelled, 3360 INR back.")], "Yes, cancel it")
    assert r.status == "ok" and r.steps == 2
    shown = chat.model.calls[1][-1]
    assert shown["name"] == "cancel_booking" and shown["result"]["refund"] == "3360.00 INR"
    assert chat.query("SELECT status FROM bookings WHERE id = 'SEA-1002'") == [("cancelled",)]


def test_several_tools_in_one_reply_all_run(chat):
    chat.run([uses(FIND, ("escalate_to_human", {"category": "discount", "summary": "10% off"})), says("Done")], "Hi")
    assert [r["ok"] for r in chat.tool_results()] == [True, True]


def test_conversation_is_remembered(chat):
    chat.run([says("Which one?"), says("Got it")], "Cancel my booking", "SEA-1002")
    assert [m["text"] for m in chat.model.calls[1]] == ["Cancel my booking", "Which one?", "SEA-1002"]


@pytest.mark.parametrize("call", [("give_refund", {"amount": 9999}), ("cancel_booking", {"booking_id": "SEA-1002"})],
                         ids=["invented-tool", "missing-input"])
def test_model_mistakes_are_reported_back_to_it(chat, call):
    [r] = chat.run([uses(call), says("Sorry, let me check.")], "Hi")
    assert r.status == "ok"
    assert chat.tool_results()[0]["error"] == "tool_error"


def test_empty_reply_is_asked_again(chat):
    [r] = chat.run([says("  "), says("Hello!")], "Hi")
    assert (r.text, r.steps) == ("Hello!", 2)


# Token limit ---------------------------------------------------------------

def test_tokens_add_up_over_the_conversation(chat):
    replies = chat.run([says("a", 100), says("b", 250)], "one", "two")
    assert [r.tokens_used for r in replies] == [100, 350]


def test_token_limit_stops_before_paying_for_the_next_call(chat):
    # 5,000 used; the next call costs at least 5,000 again, plus room for a reply: over 10,000.
    [r] = chat.run([uses(FIND, tokens=5_000)], "Find my booking", max_conversation_tokens=10_000)
    assert r.status == "token_limit" and len(chat.model.calls) == 1
    assert r.tokens_used <= 10_000
    assert "T-1" in r.text


def test_token_limit_covers_the_whole_conversation_not_one_message(chat):
    replies = chat.run([says("a", 4_000), says("b", 4_000)], "one", "two", "three", max_conversation_tokens=10_000)
    assert [r.status for r in replies] == ["ok", "ok", "token_limit"]


def test_too_small_a_limit_never_calls_the_model(chat):
    [r] = chat.run([], "Hi", max_conversation_tokens=1_500)
    assert (r.status, r.tokens_used) == ("token_limit", 0)


def test_very_long_message_costs_nothing(chat):
    replies = chat.run([says("Hello!")], "x" * 2_001, "Hi")
    assert [r.status for r in replies] == ["message_too_long", "ok"]
    assert chat.model.calls[0] == [{"role": "user", "text": "Hi"}]  # the long one was not kept


def test_guest_hears_what_was_done_before_the_limit(chat):
    [r] = chat.run([uses(CANCEL, tokens=5_000)], "Yes, cancel", max_conversation_tokens=10_000)
    assert "SEA-1002 is cancelled, refund 3360.00 INR" in r.text
    [(category, summary)] = chat.query("SELECT category, summary FROM tickets")
    assert category == "agent stopped"
    assert "token limit" in summary and "SEA-1002 is cancelled" in summary and "Yes, cancel" in summary


def test_closed_conversation_stays_closed(chat):
    replies = chat.run([], "Hi", "Hello?", "Anyone?", max_conversation_tokens=1_500)
    assert [r.status for r in replies] == ["token_limit", "closed", "closed"]
    assert chat.query("SELECT count(*) FROM tickets") == [(1,)]  # one ticket, not three


# Step limit ----------------------------------------------------------------

def test_step_limit_stops_a_model_going_in_circles(chat):
    [r] = chat.run([uses(FIND) for _ in range(8)], "Find my booking")
    assert (r.status, r.steps, len(chat.model.calls)) == ("step_limit", 8, 8)
    assert chat.query("SELECT count(*) FROM tickets") == [(1,)]


def test_steps_restart_with_each_guest_message(chat):
    replies = chat.run([uses(FIND), says("a"), uses(FIND), says("b")], "one", "two", max_steps=2)
    assert [r.status for r in replies] == ["ok", "ok"]


# Temporary errors ----------------------------------------------------------

def test_two_retries_after_a_temporary_model_error(chat):
    busy = TemporaryModelError("busy")
    [r] = chat.run([busy, busy, says("Hello!")], "Hi")
    assert (r.status, r.steps) == ("ok", 1)
    assert chat.waits == [1, 2]


def test_gives_up_after_two_retries_but_the_guest_can_try_again(chat):
    busy = TemporaryModelError("busy")
    replies = chat.run([busy, busy, busy, says("Hello again!")], "Hi", "Still there?")
    assert [r.status for r in replies] == ["model_unavailable", "ok"]


def test_model_failing_after_a_cancellation_still_tells_the_guest(chat):
    busy = TemporaryModelError("busy")
    [r] = chat.run([uses(CANCEL), busy, busy, busy], "Yes, cancel")
    assert r.status == "model_unavailable" and "refund 3360.00 INR" in r.text


@pytest.mark.parametrize("failures, ok", [(1, True), (2, True), (3, False)])
def test_busy_tool_is_retried_twice(chat, monkeypatch, failures, ok):
    real, left = tool_rules.cancel_booking, [failures]

    def flaky(*args):
        if left[0]:
            left[0] -= 1
            return {"ok": False, "error": "temporarily_unavailable", "message": "busy"}
        return real(*args)

    monkeypatch.setattr(tool_rules, "cancel_booking", flaky)
    chat.run([uses(CANCEL), says("ok")], "Yes, cancel")
    assert chat.tool_results()[0]["ok"] is ok
    assert chat.waits == [1, 2][:failures]


def test_a_refusal_is_not_retried(chat):
    chat.run([uses(("cancel_booking", {"booking_id": "SEA-1004", "phone": "5550100004"})), says("No")], "Cancel")
    assert chat.waits == []


# The instructions ----------------------------------------------------------

def test_prompt_uses_each_hotels_own_facts(seaside, alpine):
    sea, alp = system_prompt(seaside, NINE_AM), system_prompt(alpine, NINE_AM)
    assert "Friday 2027-01-15" in sea and "48 hours" in sea and "1 night is charged" in sea and "INR" in sea
    assert "168 hours" in alp and "2 nights are charged" in alp and "ski pass" in alp
