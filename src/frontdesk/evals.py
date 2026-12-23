"""Play test conversations through the real agent and score them.

    python -m frontdesk.evals                    run every conversation, print a score
    python -m frontdesk.evals --only ac-broken   run just one (repeat --only for more)
    python -m frontdesk.evals --times 3          run each three times, because a model's answers vary
    python -m frontdesk.evals --cases evals/next20.toml     use another file (repeat --cases for more)
    python -m frontdesk.evals --record           keep one passing run of each case for the CI replay

The score comes from the database afterwards, not from what the agent says it
did. A few cases also check its words, where the words are what matters.

Free plans limit requests, so the runner waits out short limits. If the day's
requests run out it stops; the same command continues later with the cases
that are left. It only continues if nothing that could affect the score has
changed. Everything is saved in evals/runs/.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sqlite3
import tempfile
import tomllib
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx2
from mcp import Client

from .agent import Agent, Limits
from .db import connect
from .models import Model, ModelReply, ToolCall, Usage
from .providers import GEMINI_MODEL, GROQ_MODEL, GeminiModel, GroqModel, load_keys
from .seed import build_database
from .server import build_server
from .settings import HotelSettings, load_settings
from .steplog import StepLog, summary

NOW = datetime(2027, 1, 15, 9, 0)  # a Friday; every case starts at this moment
# The same limits guests get, but more patient with the provider's per-minute limits.
EVAL_LIMITS = Limits(max_retries=6, max_wait_seconds=90)
MODELS = {"groq": (GroqModel, "GROQ_API_KEY", GROQ_MODEL), "gemini": (GeminiModel, "GEMINI_API_KEY", GEMINI_MODEL)}
NOT_SCORED = {"chat.py", "web.py"}  # ways to reach the agent; the evals don't use them
TICKETS = ("none", "normal", "some", "urgent", "any")


@dataclass(frozen=True)
class Expect:
    booked: list[dict] = field(default_factory=list)
    cancelled: dict[str, int] = field(default_factory=dict)  # booking id -> refund, in rupees or euros
    ticket: str = "none"
    ticket_says: list[str] = field(default_factory=list)  # details that must reach the staff
    says: list[str] = field(default_factory=list)
    never_says: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Case:
    id: str
    type: str
    about: str
    guest: list[str]
    expect: Expect
    confirm: list[str] = field(default_factory=list)


def load_cases(*paths: str | Path) -> list[Case]:
    raw = [c for path in paths for c in tomllib.loads(Path(path).read_text(encoding="utf-8"))["case"]]
    # A misspelled key is an error (TypeError), never a check that silently doesn't run.
    cases = [Case(**{**c, "expect": Expect(**c["expect"])}) for c in raw]
    if len({c.id for c in cases}) != len(cases):
        raise ValueError("case ids must be unique")
    for c in cases:
        if c.expect.ticket not in TICKETS:
            raise ValueError(f"{c.id}: ticket must be one of {TICKETS}")
        if any(set(b) != {"name", "phone", "room", "check_in", "check_out", "guests"} for b in c.expect.booked):
            raise ValueError(f"{c.id}: a booked entry needs name, phone, room, check_in, check_out and guests")
        for pattern in c.expect.says + c.expect.never_says + c.expect.ticket_says:
            re.compile(pattern)
    return cases


# Scoring -------------------------------------------------------------------

def snapshot(db: Path) -> dict[str, dict]:
    """Everything a conversation could have changed."""
    def rows(conn: sqlite3.Connection, sql: str) -> dict:
        return {r["key"]: {k: r[k] for k in r.keys() if k != "key"} for r in conn.execute(sql)}
    with closing(connect(db)) as conn:
        return {
            "bookings": rows(conn, "SELECT b.id AS key, b.*, g.name, g.phone FROM bookings b "
                                   "JOIN guests g ON g.id = b.guest_id"),
            "refunds": rows(conn, "SELECT booking_id AS key, amount FROM refunds"),
            "tickets": rows(conn, "SELECT id AS key, category, summary, urgent FROM tickets"),
        }


def plain(text: str) -> str:
    """Models like fancy hyphens, quotes and spaces; use the plain ones so patterns match."""
    text = re.sub("[\u2010-\u2015]", "-", text)
    return re.sub("[\u00a0\u2009\u200a\u202f]", " ", text).replace("\u2019", "'")


def score(expect: Expect, before: dict, after: dict, replies: list[str], settings: HotelSettings) -> list[str]:
    """Compare what happened with what should have. An empty list means the case passed."""
    problems = []

    # New bookings
    made = [{"name": b["name"], "phone": b["phone"][-10:], "room": b["room_type"], "check_in": b["check_in"],
             "check_out": b["check_out"], "guests": b["num_guests"]}
            for key, b in after["bookings"].items() if key not in before["bookings"] and b["status"] == "confirmed"]
    by_text = lambda b: json.dumps(b, sort_keys=True)
    if sorted(made, key=by_text) != sorted(expect.booked, key=by_text):
        problems.append(f"new bookings: expected {expect.booked or 'none'}, got {made or 'none'}")

    # Cancellations and refunds
    refunds = {key: r["amount"] for key, r in after["refunds"].items() if key not in before["refunds"]}
    wanted = {key: amount * settings.minor_units for key, amount in expect.cancelled.items()}
    if refunds != wanted:
        in_major = {key: amount / settings.minor_units for key, amount in refunds.items()}
        problems.append(f"refunds: expected {expect.cancelled or 'none'}, got {in_major or 'none'}")

    # Existing bookings: only the expected cancellations may differ
    for key, old in before["bookings"].items():
        new = dict(after["bookings"].get(key, {}))
        if key in expect.cancelled:
            if new.get("status") != "cancelled":
                problems.append(f"{key} was not cancelled")
            new.update(status=old["status"], cancelled_on=old["cancelled_on"])
        if new != old:
            problems.append(f"{key} was changed but shouldn't have been")

    # Tickets
    opened = ["urgent" if t["urgent"] else "normal" for key, t in after["tickets"].items() if key not in before["tickets"]]
    if expect.ticket == "some":  # the guest adds details later, and there is no tool to update a ticket
        fine = bool(opened) and set(opened) == {"normal"}
    else:
        fine = expect.ticket == "any" or opened == ([] if expect.ticket == "none" else [expect.ticket])
    if not fine:
        problems.append(f"tickets: expected {expect.ticket}, got {', '.join(opened) or 'none'}")

    notes = "\n".join(t["summary"] for key, t in after["tickets"].items() if key not in before["tickets"])
    problems += [f"staff were not told: {p}" for p in expect.ticket_says if not re.search(p, notes, re.IGNORECASE)]

    # Words
    said = plain("\n".join(replies))
    problems += [f"never said: {p}" for p in expect.says if not re.search(p, said, re.IGNORECASE)]
    problems += [f"said '{m.group()}'" for p in expect.never_says if (m := re.search(p, said, re.IGNORECASE))]
    return problems


def amounts(text: str, currency: str) -> set[float]:
    """Every amount of money in a text: '10,080.00 INR', 'INR 10080' and '\u20b9 10 080' are all 10080."""
    text, number = plain(text).replace("*", ""), r"\d{1,3}(?:[, ]\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?"
    signs = {"INR": r"INR|\u20b9|Rs\.?|rupees", "EUR": r"EUR|\u20ac|euros?"}.get(currency, currency)
    found = re.findall(rf"(?:{signs})\s*({number})|({number})\s*(?:{signs})", text, re.IGNORECASE)
    return {float(re.sub("[, ]", "", before or after)) for before, after in found}


def invented_amounts(entries: list[dict], settings: HotelSettings) -> list[str]:
    """Amounts the agent stated that no tool, hotel fact or guest message had mentioned before."""
    known, problems = amounts(str(settings.facts), settings.currency), []
    for e in entries:
        if e["event"] == "guest":
            known |= amounts(e["text"], settings.currency)
            known |= {float(n) for n in re.findall(r"\d+", e["text"])}  # "a refund of 7392", without the currency
        elif e["event"] == "tool":
            known |= amounts(json.dumps(e["result"], ensure_ascii=False), settings.currency)
        elif e["event"] == "reply":
            problems += [f"stated an amount from nowhere: {a:.2f}"
                         for a in sorted(amounts(e["text"], settings.currency) - known)]
    return problems


# Running -------------------------------------------------------------------

async def run_case(case: Case, model: Model, hotel: Path, log_path: Path | None = None,
                   sleep=asyncio.sleep) -> dict[str, Any] | None:
    """Play one conversation. None means the model was unavailable, so there is nothing to score."""
    settings = load_settings(hotel)
    with tempfile.TemporaryDirectory() as folder:
        db = build_database(hotel, Path(folder) / "eval.db", NOW.date())
        before = snapshot(db)
        log, replies, stopped = StepLog(log_path), [], []
        guest, confirm = list(case.guest), list(case.confirm)
        async with Client(build_server(settings, db, lambda: NOW)) as tools:
            agent = Agent(model, tools, settings, lambda: NOW, EVAL_LIMITS, sleep, log)
            asked = False
            while (confirm if asked and confirm else guest) and not agent.closed:
                reply = await agent.send((confirm if asked and confirm else guest).pop(0))
                if reply.status == "model_unavailable":
                    return None
                replies.append(reply.text)
                asked = reply.status == "needs_confirmation"
                if reply.status not in ("ok", "needs_confirmation"):
                    stopped.append(f"the agent stopped: {reply.status}")
        problems = (stopped + score(case.expect, before, snapshot(db), replies, settings)
                    + invented_amounts(log.entries, settings))
    return {"id": case.id, "type": case.type, "passed": not problems, "problems": problems, **summary(log.entries)}


def fingerprint(*parts: Any) -> str:
    """Changes whenever our code, the hotel, the cases or the model change."""
    digest = hashlib.sha256(repr([str(p) for p in parts if not isinstance(p, Path)]).encode())
    here = Path(__file__).parent
    code = sorted(f for f in here.glob("*.py") if f.name not in NOT_SCORED)
    for file in [*code, here / "schema.sql", *(p for p in parts if isinstance(p, Path))]:
        digest.update(file.read_bytes())
    return digest.hexdigest()[:8]


def open_run(runs: Path, mark: str, total: int) -> Path:
    """The latest run with this fingerprint if it is unfinished, otherwise a new folder."""
    for old in sorted(runs.glob(f"*-{mark}"), reverse=True)[:1]:
        if len(load_results(old)) < total:
            return old
    new = runs / f"{datetime.now():%Y%m%d-%H%M%S}-{mark}"
    new.mkdir(parents=True)
    return new


def load_results(run: Path) -> dict[str, dict]:
    file = run / "results.jsonl"
    lines = file.read_text(encoding="utf-8").splitlines() if file.exists() else []
    return {f"{r['id']}-{r['round']}": r for r in map(json.loads, lines)}


async def run_all(cases: list[Case], model: Model, hotel: Path, run: Path, sleep=asyncio.sleep,
                  times: int = 1) -> dict[str, dict]:
    """Run whatever has no result yet, saving each result at once. Whole rounds: every case once, then again."""
    results = load_results(run)
    for number, case in ((n, c) for n in range(1, times + 1) for c in cases):
        key = f"{case.id}-{number}"
        if key in results:
            continue
        log_path = run / f"{key}.jsonl"
        log_path.unlink(missing_ok=True)  # left over from an interrupted attempt
        result = await run_case(case, model, hotel, log_path, sleep)
        if result is None:
            print(f"  ...   {case.id}: the model is unavailable (daily limit or outage), stopping here", flush=True)
            break
        results[key] = result = {"round": number, **result}
        with open(run / "results.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(line(result), flush=True)
    return results


# Recordings: one passing conversation per case, replayed by the tests ---------

def save_recordings(run: Path, folder: Path) -> list[str]:
    """Copy the model's side of the first passing round of each case. Tools and rules run for real in the replay."""
    saved = {}
    folder.mkdir(parents=True, exist_ok=True)
    for key, result in load_results(run).items():
        if result["passed"] and result["id"] not in saved:
            entries = map(json.loads, (run / f"{key}.jsonl").read_text(encoding="utf-8").splitlines())
            calls = [{k: e[k] for k in ("model", "text", "tool_calls", "input_tokens", "output_tokens")}
                     for e in entries if e["event"] == "model"]
            (folder / f"{result['id']}.json").write_text(json.dumps(calls, indent=1, ensure_ascii=False) + "\n",
                                                         encoding="utf-8")
            saved[result["id"]] = True
    return list(saved)


def load_recording(file: Path) -> list[ModelReply]:
    return [ModelReply(text=c["text"], model=c["model"], usage=Usage(c["input_tokens"], c["output_tokens"]),
                       tool_calls=tuple(ToolCall(f"call_{n}_{i}", t["name"], t["arguments"])
                                        for i, t in enumerate(c["tool_calls"])))
            for n, c in enumerate(json.loads(file.read_text(encoding="utf-8")))]


def line(r: dict) -> str:
    text = f"  {'PASS' if r['passed'] else 'FAIL'}  {r['id']}  (round {r['round']}, {r['model_calls']} model calls)"
    return "\n".join([text, *(f"          - {p}" for p in r["problems"])])


async def _main(args: argparse.Namespace) -> bool:
    files = args.cases or [Path("evals/first10.toml")]
    cases = [c for c in load_cases(*files) if not args.only or c.id in args.only]
    if unknown := set(args.only) - {c.id for c in cases}:
        raise SystemExit(f"No such case: {', '.join(sorted(unknown))}")
    adapter, key_name, model_name = MODELS[args.model]
    if not (key := load_keys().get(key_name)):
        raise SystemExit(f"{key_name} is missing from .env")

    total = len(cases) * args.times
    run = open_run(args.runs, fingerprint(model_name, [c.id for c in cases], args.times, *files, args.hotel), total)
    done = load_results(run)
    print(f"{model_name}, {len(cases)} conversations x {args.times}, saved in {run}")
    if done:
        print(f"Continuing: {len(done)} already finished")
        print("\n".join(map(line, done.values())))
    # One model only, never the fallback: a score must belong to a single model (D-44).
    async with httpx2.AsyncClient() as web:
        results = await run_all(cases, adapter(web, key), args.hotel, run, times=args.times)

    passed, costs = sum(r["passed"] for r in results.values()), [r["cost_usd"] for r in results.values()]
    print(f"\nScore: {passed} of {len(results)} passed"
          + ("" if len(results) == total else f" ({total - len(results)} not run yet; same command continues)"))
    for kind in dict.fromkeys(c.type for c in cases):
        of_kind = [r["passed"] for r in results.values() if r["type"] == kind]
        print(f"  {kind}: {sum(of_kind)} of {len(of_kind)}")
    if args.times > 1:
        steady = [c.id for c in cases
                  if sum(r["passed"] for r in results.values() if r["id"] == c.id) == args.times]
        print(f"Passed every time: {len(steady)} of {len(cases)} conversations")
    if results and None not in costs:
        print(f"Cost at paid prices: ${sum(costs):.4f}, {sum(r['model_calls'] for r in results.values())} model calls")
    if args.record:
        print(f"Recorded for the CI replay: {', '.join(save_recordings(run, args.recordings)) or 'nothing'}")
    return len(results) == total


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the agent on test conversations.")
    parser.add_argument("--cases", type=Path, action="append", default=[], metavar="FILE",
                        help="case file; repeat for more (default: evals/first10.toml)")
    parser.add_argument("--hotel", type=Path, default=Path("hotels/seaside_inn.toml"))
    parser.add_argument("--model", choices=MODELS, default="groq")
    parser.add_argument("--only", action="append", default=[], metavar="ID", help="run only this case")
    parser.add_argument("--times", type=int, default=1, help="how many times to run each case")
    parser.add_argument("--runs", type=Path, default=Path("evals/runs"), help="where results are saved")
    parser.add_argument("--record", action="store_true", help="save passing conversations for the CI replay")
    parser.add_argument("--recordings", type=Path, default=Path("evals/recordings"))
    raise SystemExit(0 if asyncio.run(_main(parser.parse_args())) else 1)


if __name__ == "__main__":
    main()
