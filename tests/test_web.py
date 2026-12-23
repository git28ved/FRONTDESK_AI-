"""The public chat page: its limits, and that visitors can't reach each other."""

from datetime import date
from pathlib import Path

import pytest
from conftest import HOTELS_DIR
from fastapi.testclient import TestClient
from test_agent import says, uses

from frontdesk.models import ModelError, ScriptedModel
from frontdesk.web import WebLimits, create_app

CANCEL = ("cancel_booking", {"booking_id": "SEA-1001", "phone": "5550100001"})


class Site:
    """The page with scripted models: one script per conversation, in order."""

    def __init__(self, *scripts, ip_header=None, **limits):
        self.time, self.day, scripts = 1000.0, date(2027, 1, 15), list(scripts)
        self.app = create_app(HOTELS_DIR / "seaside_inn.toml", lambda: ScriptedModel(scripts.pop(0)), WebLimits(**limits),
                              lambda: self.time, lambda: self.day, ip_header)

    def __enter__(self):
        self.web = TestClient(self.app)
        self.web.__enter__()
        return self

    def __exit__(self, *args):
        self.web.__exit__(*args)

    def say(self, text, conversation=None, **headers):
        return self.web.post("/chat", json={"text": text, "conversation": conversation}, headers=headers)


def test_the_page_and_health_check():
    with Site() as site:
        page = site.web.get("/")
        assert "Seaside Inn" in page.text and "SEA-1002" in page.text and "{{" not in page.text
        assert "default-src 'none'" in page.headers["content-security-policy"]
        assert site.web.get("/health").json() == {"status": "ok"}
        assert site.web.get("/docs").status_code == 404


def test_a_whole_cancellation():
    with Site([uses(CANCEL), uses(CANCEL), says("Done")]) as site:
        first = site.say("cancel SEA-1001").json()
        assert first["status"] == "needs_confirmation" and "Cancellation charge: 0.00 INR" in first["text"]
        second = site.say("yes", first["conversation"]).json()
        assert second["text"] == "Done" and second["steps"][-1] == "cancel_booking: done"


def test_each_visitor_has_their_own_hotel():
    script = [uses(CANCEL), uses(CANCEL), says("Done")]
    with Site(script, script) as site:
        for _ in range(2):  # the second visitor can cancel the same sample booking
            chat = site.say("cancel").json()["conversation"]
            assert site.say("yes", chat).json()["steps"][-1] == "cancel_booking: done"
        assert len(site.app.state.chats.open) == 2


def test_an_unknown_conversation_is_refused():
    with Site([says("Hi")]) as site:
        site.say("hello")
        assert site.say("hello", "guess").status_code == 410


def test_idle_conversations_are_deleted():
    with Site([says("Hi")], [says("Hi")], idle_minutes=30) as site:
        chat = site.say("hello").json()["conversation"]
        folder = Path(site.app.state.chats.open[chat].folder.name)
        assert folder.exists()
        site.time += 31 * 60
        assert site.say("hello again", chat).status_code == 410
        assert not folder.exists()


def test_all_databases_are_deleted_when_the_server_stops():
    with Site([says("Hi")]) as site:
        chat = site.say("hello").json()["conversation"]
        folder = Path(site.app.state.chats.open[chat].folder.name)
    assert not folder.exists()


@pytest.mark.parametrize("text", ["", "   \n"])
def test_empty_messages_cost_nothing(text):
    with Site() as site:
        assert site.say(text).status_code == 422


def test_messages_per_minute():
    with Site([says("a"), says("b"), says("c")], messages_per_minute=2) as site:
        chat = site.say("1").json()["conversation"]
        assert site.say("2", chat).status_code == 200
        assert site.say("3", chat).status_code == 429
        site.time += 60
        assert site.say("4", chat).status_code == 200


def test_messages_per_day_and_a_new_day():
    with Site([says("a"), says("b")], messages_per_day=1) as site:
        chat = site.say("1").json()["conversation"]
        assert "tomorrow" in site.say("2", chat).json()["error"]
        site.day = date(2027, 1, 16)
        assert site.say("3", chat).status_code == 200


def test_model_calls_are_capped_for_everyone_together():
    failed = [ModelError("key rejected")]  # a failed request counts too
    with Site([says("a")], failed, [says("c")], model_calls_per_day=2, ip_header="x-visitor") as site:
        assert site.say("1", **{"x-visitor": "1.1.1.1"}).status_code == 200
        assert site.say("1", **{"x-visitor": "2.2.2.2"}).json()["status"] == "model_unavailable"
        assert "used up" in site.say("1", **{"x-visitor": "3.3.3.3"}).json()["error"]


def test_visitors_are_told_apart_only_by_the_header_we_chose():
    with Site([says("a")], [says("b")], ip_header="x-visitor", messages_per_day=1) as site:
        assert site.say("1", **{"x-visitor": "1.1.1.1"}).status_code == 200
        assert site.say("1", **{"x-visitor": "2.2.2.2"}).status_code == 200
        assert site.say("1", **{"x-visitor": "1.1.1.1"}).status_code == 429
    with Site([says("a")], messages_per_day=1) as site:  # no header chosen: a made-up one doesn't help
        assert site.say("1", **{"x-forwarded-for": "1.1.1.1"}).status_code == 200
        assert site.say("1", **{"x-forwarded-for": "2.2.2.2"}).status_code == 429


def test_the_number_of_open_conversations_is_limited():
    with Site([says("a")], [says("b")], open_conversations=1) as site:
        assert site.say("1").status_code == 200
        assert site.say("1").status_code == 503


def test_nothing_a_visitor_types_is_saved():
    with Site([says("a")]) as site:
        chat = site.say("my secret").json()["conversation"]
        assert site.app.state.chats.open[chat].agent.log.path is None
