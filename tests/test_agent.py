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
from frontdesk.models import FallbackModel, ModelError, ModelReply, ScriptedModel, TemporaryModelError, ToolCall, Usage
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
        self.now = NINE_AM

    def run(self, script, *guest_messages, **limits):
        """Play the script against the guest's messages; return every reply."""
        self.model = ScriptedModel(script) if isinstance(script, list) else script

        async def sleep(seconds):
            self.waits.append(seconds)  # record the wait instead of really waiting

        async def session():
            async with Client(build_server(self.settings, self.db, lambda: self.now)) as client:
                self.agent = Agent(self.model, client, self.settings, lambda: self.now, Limits(**limits), sleep)
                replies = []
                for message in guest_messages:
                    if isinstance(message, datetime):
                        self.now = message  # time passes before the guest's next message
                    else:
                        replies.append(await self.agent.send(message))
                return replies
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
    [r] = chat.run([uses(FIND), says("It's a Double Room.")], "What did I book?")
    assert r.status == "ok" and r.steps == 2
    shown = chat.model.calls[1][-1]
    assert shown["name"] == "find_booking" and shown["result"]["booking"]["room_name"] == "Double Room"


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
    [_, r] = chat.run([uses(CANCEL), uses(CANCEL, tokens=5_000)], "Cancel SEA-1002", "Yes, cancel",
                      max_conversation_tokens=10_000)
    assert r.status == "token_limit"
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


@pytest.mark.parametrize("asked, waits, status", [(8, [8], "ok"), (600, [], "model_unavailable")])
def test_waits_as_long_as_the_provider_asks_within_reason(chat, asked, waits, status):
    [r] = chat.run([TemporaryModelError("rate limit", retry_after=asked), says("Hello!")], "Hi")
    assert r.status == status and chat.waits == waits


def test_a_permanent_model_error_is_not_retried(chat):
    replies = chat.run([ModelError("bad key"), says("Hello!")], "Hi", "Still there?")
    assert [r.status for r in replies] == ["model_unavailable", "ok"] and chat.waits == []


def test_backup_model_finishes_what_the_main_one_started(chat):
    """The main model fails between the guest's yes and the cancellation."""
    main = ScriptedModel([uses(CANCEL), TemporaryModelError("out of free requests")])
    backup = ScriptedModel([uses(CANCEL), says("Cancelled, 3360 INR back.")])
    replies = chat.run(FallbackModel([("main", main), ("backup", backup)]), "Cancel SEA-1002", "yes")
    assert [r.status for r in replies] == ["needs_confirmation", "ok"]
    assert chat.query("SELECT status FROM bookings WHERE id = 'SEA-1002'") == [("cancelled",)]
    assert chat.waits == []  # the guest didn't have to wait for a retry


def test_when_every_model_is_busy_the_whole_row_is_retried(chat):
    busy = TemporaryModelError("busy")
    models = FallbackModel([("main", ScriptedModel([busy, busy])), ("backup", ScriptedModel([busy, says("Hello!")]))])
    [r] = chat.run(models, "Hi")
    assert r.status == "ok" and chat.waits == [1]


def test_model_failing_after_a_cancellation_still_tells_the_guest(chat):
    busy = TemporaryModelError("busy")
    [_, r] = chat.run([uses(CANCEL), uses(CANCEL), busy, busy, busy], "Cancel SEA-1002", "Yes, cancel")
    assert r.status == "model_unavailable" and "refund 3360.00 INR" in r.text


@pytest.mark.parametrize("failures, ok", [(1, True), (2, True), (3, False)])
def test_busy_tool_is_retried_twice(chat, monkeypatch, failures, ok):
    real, left = tool_rules.find_booking, [failures]

    def flaky(*args):
        if left[0]:
            left[0] -= 1
            return {"ok": False, "error": "temporarily_unavailable", "message": "busy"}
        return real(*args)

    monkeypatch.setattr(tool_rules, "find_booking", flaky)
    chat.run([uses(FIND), says("ok")], "Find it")
    assert chat.tool_results()[0]["ok"] is ok
    assert chat.waits == [1, 2][:failures]


def test_a_refusal_is_not_retried(chat):
    chat.run([uses(("cancel_booking", {"booking_id": "SEA-1004", "phone": "5550100004"})), says("No")], "Cancel")
    assert chat.waits == []


# Confirmation --------------------------------------------------------------

BOOK = ("create_booking", {"guest_name": "Ivy Shah", "phone": "555-010-0050", "room_type": "double",
                           "check_in": "2027-01-25", "check_out": "2027-01-27", "num_guests": 2})


def changed(call, **arguments):
    return call[0], {**call[1], **arguments}


def statuses(replies):
    return [r.status for r in replies]


class TestConfirmation:
    def cancelled(self, chat):
        return [i for (i,) in chat.query("SELECT id FROM bookings WHERE status = 'cancelled' AND id != 'SEA-1004'")]

    def new_bookings(self, chat):
        return chat.query("SELECT count(*) FROM bookings WHERE id > 'SEA-1008'")[0][0]

    def test_first_request_only_asks(self, chat):
        [r] = chat.run([uses(CANCEL)], "Cancel SEA-1002 now, no questions!")
        assert r.status == "needs_confirmation"
        assert "SEA-1002" in r.text and "Refund: 3360.00 INR" in r.text and "charge: 4032.00 INR" in r.text
        assert self.cancelled(chat) == []

    def test_change_happens_after_the_guest_replies(self, chat):
        replies = chat.run([uses(CANCEL), uses(CANCEL), says("Done")], "Cancel it", "yes")
        assert statuses(replies) == ["needs_confirmation", "ok"]
        assert self.cancelled(chat) == ["SEA-1002"]

    def test_booking_question_shows_every_detail(self, chat):
        replies = chat.run([uses(BOOK), uses(BOOK), says("Booked")], "Book it", "yes")
        for detail in ("Double Room for 2 guests", "2027-01-25 to 2027-01-27 (2 nights)", "Ivy Shah",
                       "5550100050", "10080.00 INR"):
            assert detail in replies[0].text
        assert self.new_bookings(chat) == 1

    def test_guest_says_no(self, chat):
        replies = chat.run([uses(CANCEL), says("OK, I've left it as it is.")], "Cancel it", "no")
        assert statuses(replies) == ["needs_confirmation", "ok"] and self.cancelled(chat) == []

    def test_model_is_never_told_about_the_confirmed_input(self, chat):
        chat.run([says("Hi")], "Hi")
        assert "confirmed" not in str(chat.agent._tool_list)

    def test_a_mistyped_phone_after_the_yes_does_not_matter(self, chat):
        chat.run([uses(CANCEL), uses(changed(CANCEL, phone="555-000-0001")), says("Done")], "Cancel it", "yes")
        assert len(self.cancelled(chat)) == 1

    def test_a_wrong_phone_is_still_refused_anywhere_else(self, chat):
        wrong = changed(CANCEL, phone="555-000-0001")
        chat.run([uses(wrong), says("Not found"), uses(wrong), says("Not found")], "Cancel it", "yes")
        assert self.cancelled(chat) == []

    def test_the_checked_phone_does_not_open_another_booking(self, chat):
        other = changed(CANCEL, booking_id="SEA-1001", phone="555-000-0001")
        chat.run([uses(CANCEL), uses(other), says("Not found")], "Cancel it", "yes")
        assert self.cancelled(chat) == []

    def test_the_checked_phone_only_counts_for_the_very_next_message(self, chat):
        chat.run([uses(CANCEL), says("OK, left as it is"), uses(changed(CANCEL, phone="555-000-0001")), says("Not found")],
                 "Cancel it", "no", "cancel it after all")
        assert self.cancelled(chat) == []

    def test_model_is_told_that_asking_to_book_or_cancel_is_safe(self, chat):
        chat.run([says("Hi")], "Hi")
        told = {t["name"] for t in chat.agent._tool_list if "first call changes nothing" in t["description"]}
        assert told == {"create_booking", "cancel_booking"}

    def test_model_cannot_confirm_for_the_guest(self, chat):
        [r] = chat.run([uses(changed(CANCEL, confirmed=True))], "Cancel it")
        assert r.status == "needs_confirmation" and self.cancelled(chat) == []

    def test_asking_twice_in_one_reply_is_not_a_yes(self, chat):
        [r] = chat.run([uses(CANCEL, CANCEL)], "Cancel it")
        assert r.status == "needs_confirmation" and self.cancelled(chat) == []

    @pytest.mark.parametrize("change", [{"room_type": "family"}, {"check_out": "2027-01-28"}, {"num_guests": 1},
                                        {"guest_name": "Someone Else"}, {"phone": "5550100051"}])
    def test_yes_does_not_cover_different_details(self, chat, change):
        replies = chat.run([uses(BOOK), uses(changed(BOOK, **change))], "Book it", "yes")
        assert statuses(replies) == ["needs_confirmation", "needs_confirmation"]
        assert self.new_bookings(chat) == 0

    def test_same_details_typed_differently_still_count(self, chat):
        same = changed(BOOK, phone="+1 (555) 010 0050", room_type="Double")
        assert statuses(chat.run([uses(BOOK), uses(same), says("Booked")], "Book it", "yes"))[-1] == "ok"
        assert self.new_bookings(chat) == 1

    def test_one_yes_allows_one_booking(self, chat):
        replies = chat.run([uses(BOOK), uses(BOOK), uses(BOOK)], "Book it", "yes")
        assert statuses(replies) == ["needs_confirmation", "needs_confirmation"]
        assert self.new_bookings(chat) == 1
        assert "SEA-1009 is confirmed" in replies[1].text  # they hear about the first one

    def test_permission_runs_out_after_the_next_message(self, chat):
        replies = chat.run([uses(CANCEL), says("From 14:00."), uses(CANCEL)], "Cancel it", "When is check-in?", "ok")
        assert statuses(replies) == ["needs_confirmation", "ok", "needs_confirmation"]
        assert self.cancelled(chat) == []

    def test_asks_again_if_the_refund_changed_meanwhile(self, chat):
        # SEA-1001 is free to cancel until 23 Jan 14:00. The guest is asked before and answers after.
        cancel = ("cancel_booking", {"booking_id": "SEA-1001", "phone": "5550100001"})
        chat.now = datetime(2027, 1, 23, 13, 59)
        replies = chat.run([uses(cancel), uses(cancel)], "Cancel it", datetime(2027, 1, 23, 14, 1), "yes")
        assert "Refund: 10080.00 INR" in replies[0].text and "Refund: 5040.00 INR" in replies[1].text
        assert self.cancelled(chat) == []

    def test_impossible_change_is_refused_without_asking(self, chat):
        gone = ("cancel_booking", {"booking_id": "SEA-1004", "phone": "5550100004"})
        [r] = chat.run([uses(gone), says("It was already cancelled.")], "Cancel it")
        assert r.status == "ok" and chat.tool_results()[0]["error"] == "already_cancelled"

    def test_two_changes_are_confirmed_one_at_a_time(self, chat):
        other = ("cancel_booking", {"booking_id": "SEA-1001", "phone": "5550100001"})
        replies = chat.run([uses(CANCEL, other), uses(CANCEL, other), uses(other), says("Both done")],
                           "Cancel both", "yes", "yes")
        assert statuses(replies) == ["needs_confirmation", "needs_confirmation", "ok"]
        assert "SEA-1002 is cancelled" in replies[1].text and "Booking SEA-1001:" in replies[1].text
        assert self.cancelled(chat) == ["SEA-1001", "SEA-1002"]


# The instructions ----------------------------------------------------------

def test_prompt_uses_each_hotels_own_facts(seaside, alpine):
    sea, alp = system_prompt(seaside, NINE_AM), system_prompt(alpine, NINE_AM)
    assert "Friday 2027-01-15" in sea and "48 hours" in sea and "1 night is charged" in sea and "INR" in sea
    assert "168 hours" in alp and "2 nights are charged" in alp and "ski pass" in alp


def test_prompt_lists_every_hotel_fact(any_hotel):
    prompt = system_prompt(any_hotel, NINE_AM)
    assert any_hotel.facts
    for topic, answer in any_hotel.facts:
        assert f"- {topic.capitalize()}: {answer}." in prompt


def test_a_hotels_facts_do_not_leak_into_another(seaside, alpine):
    assert "assistance animals" in system_prompt(seaside, NINE_AM)
    assert "assistance animals" not in system_prompt(alpine, NINE_AM)


# Details the guest adds to a ticket ----------------------------------------

TICKET = ("escalate_to_human", {"category": "room problem", "summary": "AC broken"})


def test_later_messages_reach_the_ticket_whatever_the_model_does(chat):
    chat.run([uses(TICKET), says("Passed on."), says("I've added that."), says("Bye")],
             "The AC is broken", "2nd floor", "thanks")
    assert chat.query("SELECT summary FROM tickets") == [("AC broken\nGuest added: 2nd floor\nGuest added: thanks",)]


def test_nothing_is_added_without_a_ticket(chat):
    chat.run([says("Hello"), says("Bye")], "Hi", "thanks")
    assert chat.query("SELECT count(*) FROM tickets") == [(0,)]


def test_details_go_to_the_newest_ticket(chat):
    chat.run([uses(TICKET), says("a"), uses(TICKET), says("b"), says("c")], "AC", "something else", "more")
    assert [s for (s,) in chat.query("SELECT summary FROM tickets ORDER BY id")] == [
        "AC broken\nGuest added: something else", "AC broken\nGuest added: more"]


@pytest.mark.parametrize("status, told", [("open", "has already been added"), ("closed", "could NOT be added")])
def test_the_model_is_told_whether_it_was_added(chat, status, told):
    class Watching(ScriptedModel):
        systems = []

        async def reply(self, system, *args):
            self.systems.append(system)
            if len(self.systems) == 2:
                with closing(connect(chat.db)) as conn:
                    conn.execute("UPDATE tickets SET status = ?", (status,))
                    conn.commit()
            return await super().reply(system, *args)
    Watching.systems = []
    chat.run(Watching([uses(TICKET), says("a"), says("b")]), "AC", "2nd floor")
    assert "T-1" not in Watching.systems[1] and told in Watching.systems[2]


def test_the_model_neither_sees_nor_can_use_the_tool(chat):
    chat.run([uses(TICKET), uses(("add_to_ticket", {"ticket_id": "T-1", "note": "x"})), says("a")], "AC")
    assert "add_to_ticket" not in [t["name"] for t in chat.agent._tool_list]
    assert chat.tool_results()[1]["error"] == "tool_error"
    assert chat.query("SELECT summary FROM tickets") == [("AC broken",)]
