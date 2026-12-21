"""The step log: every step is recorded, with the right totals."""

import json
import subprocess
import sys

import pytest
from test_agent import CANCEL, FIND, chat, says, uses  # `chat` is a fixture

from frontdesk.models import ModelError, ModelReply, TemporaryModelError, Usage
from frontdesk.providers import GEMINI_MODEL, GROQ_MODEL
from frontdesk.steplog import PRICES, StepLog, cost_usd, describe, summary

BUSY = TemporaryModelError("busy")


def events(chat):
    return [e["event"] for e in chat.agent.log.entries]


def test_every_step_is_logged_in_order(chat):
    chat.run([uses(FIND), says("Found it")], "Find my booking")
    assert events(chat) == ["guest", "model", "tool", "model", "reply"]
    tool = chat.agent.log.entries[2]
    assert (tool["name"], tool["arguments"], tool["result"]["ok"]) == (*FIND, True)
    assert chat.agent.log.entries[-1]["text"] == "Found it"


def test_both_the_preview_and_the_real_change_are_logged(chat):
    chat.run([uses(CANCEL), uses(CANCEL), says("Done")], "Cancel it", "yes")
    confirmed = [e["arguments"]["confirmed"] for e in chat.agent.log.entries if e["event"] == "tool"]
    assert confirmed == [False, False, True]  # shown to the guest, checked again, then done


def test_failed_model_calls_are_logged_too(chat):
    chat.run([BUSY, says("Hi")], "Hello")
    assert events(chat) == ["guest", "model_error", "model", "reply"]
    chat.run([ModelError("key rejected")], "Hello")
    assert events(chat) == ["guest", "model_error", "reply"]
    assert "key rejected" in chat.agent.log.entries[1]["error"]


def test_a_refused_message_is_logged(chat):
    chat.run([], "x" * 50, max_message_chars=10)
    assert events(chat) == ["guest", "reply"]


def test_tool_faults_are_logged(chat):
    chat.run([uses(("no_such_tool", {})), says("Sorry")], "Hi")
    assert [e["result"]["error"] for e in chat.agent.log.entries if e["event"] == "tool"] == ["tool_error"]


# Cost and totals -----------------------------------------------------------

def test_cost_uses_separate_input_and_output_prices():
    assert cost_usd(GROQ_MODEL, Usage(1_000_000, 0)) == pytest.approx(PRICES[GROQ_MODEL][0])
    assert cost_usd(GROQ_MODEL, Usage(0, 1_000_000)) == pytest.approx(PRICES[GROQ_MODEL][1])


def test_every_model_we_use_has_a_price():
    assert {GROQ_MODEL, GEMINI_MODEL} <= PRICES.keys()


def test_summary_adds_up_the_conversation(chat):
    def reply(text, tokens_in, tokens_out):
        return ModelReply(text=text, usage=Usage(tokens_in, tokens_out), model=GROQ_MODEL)
    chat.run([reply("a", 1000, 50), BUSY, reply("b", 2000, 70)], "one", "two")
    s = summary(chat.agent.log.entries)
    assert (s["model_calls"], s["failed_calls"], s["input_tokens"], s["output_tokens"]) == (2, 1, 3000, 120)
    assert s["cost_usd"] == pytest.approx(cost_usd(GROQ_MODEL, Usage(3000, 120)))
    assert s["input_tokens"] + s["output_tokens"] == chat.agent.tokens_used


def test_an_unknown_price_is_never_shown_as_free(chat):
    chat.run([says("Hi")], "Hello")  # scripted replies have no model name
    assert summary(chat.agent.log.entries)["cost_usd"] is None
    assert "price unknown" in describe(chat.agent.log.entries[1])


# The file ------------------------------------------------------------------

def test_each_step_is_on_disk_at_once(tmp_path):
    log = StepLog(tmp_path / "logs" / "a.jsonl")
    log.add("guest", text="नमस्ते\nline two")
    assert [json.loads(line) for line in log.path.read_text(encoding="utf-8").splitlines()] == log.entries
    log.add("reply", text="Hi", status="ok")
    assert len(log.path.read_text(encoding="utf-8").splitlines()) == 2


def test_a_log_that_cannot_be_written_does_not_stop_the_agent(tmp_path, caplog):
    log = StepLog(tmp_path)  # a folder, so writing to it fails
    log.add("guest", text="Hi")
    assert len(log.entries) == 1 and "could not write" in caplog.text


def test_reader_prints_a_saved_log(tmp_path, chat):
    chat.run([uses(FIND), says("Found it")], "Find my booking")
    saved = StepLog(tmp_path / "a.jsonl")
    for e in chat.agent.log.entries:
        saved.add(**{k: v for k, v in e.items() if k != "time"})
    out = subprocess.run([sys.executable, "-m", "frontdesk.steplog", saved.path], capture_output=True, text=True).stdout
    assert "GUEST  Find my booking" in out and "find_booking" in out and "2 model calls, 1 tool calls" in out
