"""The step log: what the agent did, one line per step.

Each line is a JSON object written the moment a step ends, so a crash loses
nothing that came before it. Read a saved log with:

    python -m frontdesk.steplog logs/chat-....jsonl

A log holds everything the guest typed, phone numbers included. That is fine
for invented guests, but these files must stay out of Git.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import Usage

log = logging.getLogger(__name__)

# US dollars per million tokens (input, output) on each provider's paid plan,
# read from their price pages on 2026-12-21. We use the free plans, so this is
# what a conversation *would* cost. Discounts for cached input are ignored.
PRICES = {
    "openai/gpt-oss-120b": (0.33, 0.71),
    "gemini-3.5-flash-lite": (0.30, 2.50),
}


def cost_usd(model: str, usage: Usage) -> float | None:
    """Estimated price of one model call, or None if we don't know the model's price."""
    if model not in PRICES:
        return None
    input_price, output_price = PRICES[model]
    return (usage.input_tokens * input_price + usage.output_tokens * output_price) / 1_000_000


class StepLog:
    """The steps of one conversation, kept in memory and, if given a path, in a file."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.entries: list[dict[str, Any]] = []
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, event: str, **details: Any) -> None:
        entry = {"time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "event": event, **details}
        self.entries.append(entry)
        if self.path:
            try:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
            except OSError as e:  # a full disk must not stop a guest from being helped
                log.warning("could not write the step log: %s", e)


def summary(entries: list[dict]) -> dict[str, Any]:
    """Totals for one conversation. The cost is None if any call's price is unknown."""
    calls = [e for e in entries if e["event"] == "model"]
    costs = [e["cost_usd"] for e in calls]
    return {
        "model_calls": len(calls),
        "failed_calls": sum(e["event"] == "model_error" for e in entries),
        "tool_calls": sum(e["event"] == "tool" for e in entries),
        "input_tokens": sum(e["input_tokens"] for e in calls),
        "output_tokens": sum(e["output_tokens"] for e in calls),
        "cost_usd": None if None in costs else sum(costs),
        "model_seconds": round(sum(e["seconds"] for e in entries if e["event"] in ("model", "model_error")), 2),
    }


def _money(cost: float | None) -> str:
    return "price unknown" if cost is None else f"${cost:.5f}"


def describe(entry: dict) -> str:
    """One step as a line a person can read."""
    match entry["event"]:
        case "guest":
            return f"GUEST  {entry['text']}"
        case "model":
            wants = ", ".join(c["name"] for c in entry["tool_calls"])
            return (f"MODEL  {entry['model'] or 'unknown'}: {'asks for ' + wants if wants else 'answers'}  "
                    f"[{entry['input_tokens']} in, {entry['output_tokens']} out, {entry['seconds']:.2f} s, "
                    f"{_money(entry['cost_usd'])}]")
        case "model_error":
            return f"ERROR  {entry['error']}  [{entry['seconds']:.2f} s]"
        case "tool":
            result = entry["result"]
            outcome = result["error"] if not result["ok"] else "preview only" if result.get("preview") else "ok"
            return f"TOOL   {entry['name']}({json.dumps(entry['arguments'], ensure_ascii=False)}) -> {outcome}  [{entry['seconds']:.2f} s]"
        case "reply":
            return f"AGENT  {entry['text']}  [{entry['status']}]"
        case other:
            return other


def describe_summary(entries: list[dict]) -> str:
    s = summary(entries)
    failed = f" ({s['failed_calls']} failed)" if s["failed_calls"] else ""
    return (f"{s['model_calls']} model calls{failed}, {s['tool_calls']} tool calls, {s['input_tokens']} tokens in, "
            f"{s['output_tokens']} out, {s['model_seconds']} s waiting for the model, "
            f"{_money(s['cost_usd'])} at paid prices")


def main() -> None:
    parser = argparse.ArgumentParser(description="Show a saved step log in readable form.")
    parser.add_argument("file", type=Path)
    entries = [json.loads(line) for line in parser.parse_args().file.read_text(encoding="utf-8").splitlines()]
    for entry in entries:
        print(describe(entry))
    print("\nTotal:", describe_summary(entries))


if __name__ == "__main__":
    main()
