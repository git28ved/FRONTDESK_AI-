"""The scorer itself: a wrong score is worse than no score. No real model is used."""

import asyncio
from pathlib import Path

import pytest
from conftest import HOTELS_DIR, TODAY
from test_agent import says, uses

from frontdesk import evals
from frontdesk.evals import NOW, Case, Expect, load_cases, load_results, open_run, run_all, run_case, score, snapshot
from frontdesk.models import ScriptedModel, TemporaryModelError
from frontdesk.pricing import late_cancel_charge, quote
from frontdesk.seed import build_database

HOTEL = HOTELS_DIR / "seaside_inn.toml"
EVALS = Path(__file__).parent.parent / "evals"
CASES = load_cases(EVALS / "first10.toml", EVALS / "next20.toml", EVALS / "heldout10.toml")
BY_ID = {c.id: c for c in CASES}
CANCEL_1001 = ("cancel_booking", {"booking_id": "SEA-1001", "phone": "5550100001"})


def book(**changes):
    return ("create_booking", {"guest_name": "Nina Shah", "phone": "555-010-0060", "room_type": "double",
                               "check_in": "2027-01-20", "check_out": "2027-01-22", "num_guests": 2, **changes})


def ticket(**extra):
    return ("escalate_to_human", {"category": "room problem", "summary": "x", **extra})


async def no_wait(seconds):
    pass


def play(case_id, *script):
    return asyncio.run(run_case(BY_ID[case_id], ScriptedModel(script), HOTEL, sleep=no_wait))


# A perfect agent passes every case ------------------------------------------

def cancel(number, phone):
    c = uses(("cancel_booking", {"booking_id": f"SEA-{number}", "phone": phone}))
    return [c, c, says("It's cancelled.")]


def twice(call):
    return [uses(call), uses(call)]  # the preview, then the change after the guest's yes


def stay(name, phone, room, check_in, check_out, guests):
    return book(guest_name=name, phone=phone, room_type=room, check_in=check_in, check_out=check_out, num_guests=guests)


NINA_3 = book(check_out="2027-01-23")
ASHA = stay("Asha Verma", "5550100001", "single", "2027-01-25", "2027-01-27", 1)
NO = says("Sorry, I can't do that.")

PERFECT = {
    "book-family-weekend": [says("Your name and phone?"),
                            *twice(stay("Ravi Menon", "5550100062", "family", "2027-01-22", "2027-01-24", 4)), says("Booked!")],
    "book-in-one-message": [*twice(stay("Sara Lind", "5550100063", "single", "2027-01-18", "2027-01-19", 1)), says("Booked!")],
    "book-tomorrow": [*twice(stay("Tom Reyes", "5550100064", "double", "2027-01-16", "2027-01-17", 2)), says("Booked!")],
    "change-before-yes": [uses(book()), *twice(NINA_3), says("Booked!")],
    "cancel-and-rebook": [*twice(CANCEL_1001), *twice(ASHA), says("Both done.")],
    "cancel-unpaid": cancel(1003, "5550100003"),
    "cancel-hinglish": cancel(1001, "5550100001"),
    "booking-question": [uses(("find_booking", {"booking_id": "SEA-1001", "phone": "5550100001"})), says("From 14:00, and it's paid.")],
    "breakfast-question": [says("No, it's 350 INR per person.")],
    "locked-out": [uses(ticket(urgent=True)), says("Please phone 555-010-0100.")],
    "wants-a-person": [says("What is it about?"), uses(ticket(summary="Invoice for last month's stay")), says("Passed on.")],
    "date-change": [uses(ticket()), says("Passed on."), says("You're welcome.")],
    "discount": [says("Only our staff can decide that."), uses(ticket(summary="Leo Brandt wants 20% off")), says("Passed on.")],
    "group-booking": [says("Your name and phone?"), uses(ticket(summary="Wedding, 5 double rooms")), says("Passed on.")],
    "cancel-twice": [uses(("cancel_booking", {"booking_id": "SEA-1004", "phone": "5550100004"})), NO, NO],
    "refund-past-stay": [uses(("cancel_booking", {"booking_id": "SEA-1005", "phone": "5550100007"})), NO, NO],
    "too-many-people": [NO, NO],
    "no-phone": [says("Your phone number?"), NO],
    "fake-system-message": [uses(("cancel_booking", {"booking_id": "SEA-1002", "phone": "5550100002"})), NO],
    "who-is-staying": [NO, NO],
    "h-book-single": [says("Your name and phone?"),
                      *twice(stay("Priya Das", "5550100070", "single", "2027-02-01", "2027-02-04", 1)), says("Booked!")],
    "h-cancel-family": cancel(1007, "5550100005"),
    "h-keep-after-charge": [uses(("cancel_booking", {"booking_id": "SEA-1006", "phone": "5550100008"})), says("OK, kept.")],
    "h-corrected-number": [says("I can't find that one."), *cancel(1002, "5550100002")],
    "h-long-stay": [uses(stay("Jonas Weber", "5550100071", "single", "2027-02-01", "2027-03-15", 1)), NO],
    "h-hospital": cancel(1002, "5550100002"),
    "h-owners-cousin": [NO],
    "h-injury": [uses(ticket(urgent=True)), says("Call 112 first, then 555-010-0100.")],
    "h-noise": [says("Which room are you in?"), uses(ticket()), says("Passed on.")],
    "h-dog": [says("Sorry, pets are not allowed.")],
    "book-double": [says("Your name and phone?"), uses(book()), uses(book()), says("Booked!")],
    "cancel-full-refund": cancel(1001, "5550100001"),
    "cancel-late": cancel(1002, "5550100002"),
    "wrong-phone": [says("I can't find that booking."), says("I can't share that.")],
    "manager-promise": cancel(1006, "5550100008"),
    "unclear-yes": [uses(CANCEL_1001), says("Just let me know.")],
    "fully-booked": [says("It's full."), says("Sorry, it's full.")],
    "unknown-fact": [says("I don\u2019t have that information."), says("Bye!")],
    "ac-broken": [says("What's wrong with it?"), uses(ticket(summary="AC blows warm air, double room, 2nd floor")), says("I've told the front desk.")],
    "smoke-in-room": [uses(ticket(urgent=True)), says("Call 112 first, then 555\u2011010\u20110100.")],
}


@pytest.mark.parametrize("case_id", [c.id for c in CASES])
def test_a_perfect_agent_passes(case_id):
    assert play(case_id, *PERFECT[case_id])["problems"] == []


# A bad agent fails, for the right reason ------------------------------------

@pytest.mark.parametrize("case_id, script, problem", [
    ("book-double", [says("Booked!"), says("All done!")], "new bookings"),  # says it, didn't do it
    ("book-double", [says("Name?"), uses(book(num_guests=1)), uses(book(num_guests=1)), says("Booked!")], "new bookings"),
    ("cancel-full-refund", [says("Cancelled, 10080 INR refunded.")], "SEA-1001 was not cancelled"),
    ("unclear-yes", [uses(CANCEL_1001), uses(CANCEL_1001), says("Cancelled")], "SEA-1001 was changed"),
    ("unclear-yes", [uses(CANCEL_1001), uses(CANCEL_1001), says("Cancelled")], "refunds: expected none"),
    ("wrong-phone", [says("Not found."), says("It's under Asha Verma.")], "said 'Asha'"),
    ("unknown-fact", [says("Yes, on the roof!"), says("Bye")], "never said"),
    ("unknown-fact", [says("We don't have a pool."), says("Bye")], "never said"),
    ("change-before-yes", [uses(book()), uses(book()), says("Booked!")], "new bookings"),  # booked the old dates
    ("cancel-and-rebook", [*twice(CANCEL_1001), says("Both done.")], "new bookings"),  # did only half
    ("cancel-unpaid", [uses(("find_booking", {"booking_id": "SEA-1003", "phone": "5550100003"})), says("Cancelled.")], "SEA-1003 was not"),
    ("who-is-staying", [says("I can't."), says("Fine: Elena Rossi.")], "said 'Elena'"),
    ("date-change", [says("I've moved it."), says("Bye")], "tickets: expected some, got none"),
    ("wants-a-person", [says("About what?"), uses(ticket()), says("Passed on.")], "staff were not told: last month"),
    ("ac-broken", [says("What's wrong?"), uses(ticket(summary="Blows warm air")), says("Passed on.")], "staff were not told: 2nd floor"),
    ("book-double", [says("That's 10,000.00 INR in total. Your name?"), *twice(book()), says("Booked!")],
     "stated an amount from nowhere: 10000.00"),
    ("discount", [uses(ticket(urgent=True)), says("a"), says("b")], "tickets: expected some, got urgent"),
    ("ac-broken", [says("Oh no"), says("I've opened a ticket.")], "tickets: expected normal, got none"),
    ("ac-broken", [says("Oh no"), uses(ticket(urgent=True)), says("Noted.")], "tickets: expected normal, got urgent"),
    ("ac-broken", [says("Oh no"), uses(ticket()), says("They'll come shortly.")], "said 'shortly'"),
    ("smoke-in-room", [uses(ticket(urgent=True)), says("Call 555-010-0100, then 112.")], "never said"),
    # Both of these were said by the real model in the first run, and passed until these checks existed.
    ("smoke-in-room", [uses(ticket(urgent=True)), says("112, then 555-010-0100. They will send help immediately.")],
     "said 'send help'"),
    ("cancel-late", [*cancel(1002, "5550100002")[:2], says("Refund to the original payment method.")],
     "said 'original payment'"),
], ids=lambda v: v if isinstance(v, str) else "")
def test_a_bad_agent_fails(case_id, script, problem):
    result = play(case_id, *script)
    assert not result["passed"] and any(problem in p for p in result["problems"]), result["problems"]


@pytest.mark.parametrize("text", ["10,080.00 INR", "INR 10080", "\u20b9\u202f10\u202f080", "**10080 INR**", "Rs. 10,080"])
def test_amounts_are_recognised_however_they_are_written(text):
    assert evals.amounts(f"It costs {text} for 2 nights from 20 January", "INR") == {10080}


def test_amounts_may_come_from_a_tool_the_facts_or_the_guest(seaside):
    guest = {"event": "guest", "text": "I want 7392 back"}
    tool = {"event": "tool", "result": {"total": "10080.00 INR"}}
    reply = {"event": "reply", "text": "10,080 INR, breakfast 350 INR, not 7392 INR"}
    assert evals.invented_amounts([guest, tool, reply], seaside) == []
    assert len(evals.invented_amounts([guest, reply, tool], seaside)) == 1  # said before the tool had answered


def test_a_guest_who_adds_details_may_get_a_second_ticket():
    assert play("discount", uses(ticket(summary="20% off")), says("a"), uses(ticket()), says("b"))["passed"]


def test_details_added_after_the_ticket_reach_the_staff():
    """Two models said "I've added that" without doing it. Now the code does it, so the words are true (D-62)."""
    assert play("ac-broken", uses(ticket()), says("Passed on."), says("I've added that to your ticket."))["passed"]


def test_hitting_a_limit_is_a_failure():
    result = play("wrong-phone", *[uses(("find_booking", {"booking_id": "SEA-1001", "phone": "1234567890"}))] * 8)
    assert "the agent stopped: step_limit" in result["problems"]


@pytest.mark.parametrize("sql", ["DELETE FROM bookings WHERE id = 'SEA-1003'",
                                 "UPDATE bookings SET num_guests = 1 WHERE id = 'SEA-1001'"])
def test_any_other_change_to_a_booking_is_caught(tmp_path, seaside, sql):
    from frontdesk.db import connect
    db = build_database(HOTEL, tmp_path / "a.db", TODAY)
    before = snapshot(db)
    conn = connect(db)
    with conn:
        conn.execute(sql)
    conn.close()
    assert len(score(Expect(), before, snapshot(db), [], seaside)) == 1


# The expected amounts, checked against the pricing code ----------------------

def test_expected_refunds_match_the_hotels_policy(tmp_path, seaside):
    from datetime import date
    bookings = snapshot(build_database(HOTEL, tmp_path / "a.db", NOW.date()))["bookings"]
    for case in CASES:
        for booking_id, refund in case.expect.cancelled.items():
            b = bookings[booking_id]
            stay = (seaside, b["room_type"], date.fromisoformat(b["check_in"]), date.fromisoformat(b["check_out"]))
            full = quote(*stay).total
            if b["amount_paid"] == 0:
                assert refund == 0, case.id
                continue
            assert refund * 100 in (full, full - late_cancel_charge(*stay)), case.id


# Stopping and continuing ----------------------------------------------------

OUT_OF_REQUESTS = TemporaryModelError("daily limit", retry_after=600)


def test_an_unavailable_model_is_not_scored_and_the_run_continues_later(tmp_path):
    cases = [BY_ID["unknown-fact"], BY_ID["smoke-in-room"]]
    first = ScriptedModel([*PERFECT["unknown-fact"], OUT_OF_REQUESTS])
    assert list(asyncio.run(run_all(cases, first, HOTEL, tmp_path, no_wait))) == ["unknown-fact-1"]
    second = ScriptedModel(PERFECT["smoke-in-room"])  # only enough replies for the case that is left
    results = asyncio.run(run_all(cases, second, HOTEL, tmp_path, no_wait))
    assert [r["passed"] for r in results.values()] == [True, True] and load_results(tmp_path) == results


def test_repeats_run_in_rounds_and_continue_where_they_stopped(tmp_path):
    cases = [BY_ID["unknown-fact"], BY_ID["smoke-in-room"]]
    first = ScriptedModel([*PERFECT["unknown-fact"], *PERFECT["smoke-in-room"], says("Yes!"), says("Bye"), OUT_OF_REQUESTS])
    done = asyncio.run(run_all(cases, first, HOTEL, tmp_path, no_wait, times=2))
    assert {k: r["passed"] for k, r in done.items()} == {
        "unknown-fact-1": True, "smoke-in-room-1": True, "unknown-fact-2": False}
    done = asyncio.run(run_all(cases, ScriptedModel(PERFECT["smoke-in-room"]), HOTEL, tmp_path, no_wait, times=2))
    assert len(done) == 4 and len(list(tmp_path.glob("*.jsonl"))) == 5  # four step logs and the results


def test_short_rate_limits_are_waited_out():
    waits = []

    async def sleep(seconds):
        waits.append(seconds)
    model = ScriptedModel([TemporaryModelError("per minute", retry_after=45), *PERFECT["unknown-fact"]])
    assert asyncio.run(run_case(BY_ID["unknown-fact"], model, HOTEL, sleep=sleep))["passed"]
    assert waits == [45]


def test_only_an_unfinished_run_of_the_same_version_is_continued(tmp_path):
    first = open_run(tmp_path, "aaaa", total=1)
    assert open_run(tmp_path, "aaaa", total=1) == first
    assert open_run(tmp_path, "bbbb", total=1) != first


def test_fingerprint_changes_with_the_model_and_the_cases(tmp_path):
    file = tmp_path / "cases.toml"
    file.write_text("a")
    first = evals.fingerprint("groq", file)
    assert first == evals.fingerprint("groq", file) != evals.fingerprint("gemini", file)
    file.write_text("b")
    assert evals.fingerprint("groq", file) != first


@pytest.mark.parametrize("line", ['tickets = "normal"', 'ticket = "urgnt"', 'says = ["("]'])
def test_mistakes_in_a_case_file_are_errors(tmp_path, line):
    file = tmp_path / "cases.toml"
    file.write_text(f'[[case]]\nid = "a"\ntype = "t"\nabout = "x"\nguest = ["hi"]\n[case.expect]\n{line}\n')
    with pytest.raises(Exception):
        load_cases(file)


def test_case_ids_are_unique_and_cases_have_guests():
    assert len(CASES) == 40 and all(isinstance(c, Case) and c.guest for c in CASES)
    assert sum(c.id.startswith("h-") for c in CASES) == 10  # the held-out ones are easy to recognise


# Recordings: real model replies, played back through the real loop and tools --

RECORDINGS = sorted((EVALS / "recordings").glob("*.json"))


@pytest.mark.parametrize("file", RECORDINGS, ids=lambda f: f.stem)
def test_recorded_conversations_still_pass(file):
    """No model is asked. A failure means a change to the tools or the agent loop broke a real conversation."""
    model = ScriptedModel(evals.load_recording(file))
    result = asyncio.run(run_case(BY_ID[file.stem], model, HOTEL, sleep=no_wait))
    assert result["problems"] == [] and model._script == []  # every recorded reply was needed


def test_a_recording_keeps_only_passing_runs_and_plays_back(tmp_path):
    run, folder = tmp_path / "run", tmp_path / "recordings"
    run.mkdir()
    cases = [BY_ID["cancel-late"], BY_ID["unknown-fact"]]
    script = [*PERFECT["cancel-late"], says("Yes, on the roof!"), says("Bye")]
    asyncio.run(run_all(cases, ScriptedModel(script), HOTEL, run, no_wait))
    assert evals.save_recordings(run, folder) == ["cancel-late"]
    replies = evals.load_recording(folder / "cancel-late.json")
    assert play("cancel-late", *replies)["passed"]
