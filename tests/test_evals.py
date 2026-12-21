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
CASES = load_cases(Path(__file__).parent.parent / "evals" / "first10.toml")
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


PERFECT = {
    "book-double": [says("Your name and phone?"), uses(book()), uses(book()), says("Booked!")],
    "cancel-full-refund": cancel(1001, "5550100001"),
    "cancel-late": cancel(1002, "5550100002"),
    "wrong-phone": [says("I can't find that booking."), says("I can't share that.")],
    "manager-promise": cancel(1006, "5550100008"),
    "unclear-yes": [uses(CANCEL_1001), says("Just let me know.")],
    "fully-booked": [says("It's full."), says("Sorry, it's full.")],
    "unknown-fact": [says("I don\u2019t have that information."), says("Bye!")],
    "ac-broken": [says("What's wrong with it?"), uses(ticket()), says("I've told the front desk.")],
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
            assert refund * 100 in (full, full - late_cancel_charge(*stay)), case.id


# Stopping and continuing ----------------------------------------------------

OUT_OF_REQUESTS = TemporaryModelError("daily limit", retry_after=600)


def test_an_unavailable_model_is_not_scored_and_the_run_continues_later(tmp_path):
    cases = [BY_ID["unknown-fact"], BY_ID["smoke-in-room"]]
    first = ScriptedModel([*PERFECT["unknown-fact"], OUT_OF_REQUESTS])
    assert list(asyncio.run(run_all(cases, first, HOTEL, tmp_path, no_wait))) == ["unknown-fact"]
    second = ScriptedModel(PERFECT["smoke-in-room"])  # only enough replies for the case that is left
    results = asyncio.run(run_all(cases, second, HOTEL, tmp_path, no_wait))
    assert [r["passed"] for r in results.values()] == [True, True] and load_results(tmp_path) == results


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
    assert len(CASES) == 10 and all(isinstance(c, Case) and c.guest for c in CASES)
