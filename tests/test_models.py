"""The fallback: a backup model answers when the main one can't."""

import asyncio

import pytest

from frontdesk.models import FallbackModel, ModelError, ModelReply, ScriptedModel, TemporaryModelError

BUSY = TemporaryModelError("busy")
BAD_KEY = ModelError("key rejected")


def text(t, data=None):
    return ModelReply(text=t, provider_data=data)


def ask(model, messages=()):
    return asyncio.run(model.reply("system", list(messages), [], 100))


def pair(main_script, backup_script):
    main, backup = ScriptedModel(main_script), ScriptedModel(backup_script)
    return main, backup, FallbackModel([("main", main), ("backup", backup)])


def test_backup_is_not_used_while_the_main_model_works():
    _, backup, model = pair([text("hi")], [])
    reply = ask(model)
    assert (reply.text, reply.model) == ("hi", "main") and backup.calls == []


@pytest.mark.parametrize("error", [BUSY, BAD_KEY], ids=["busy", "bad-key"])
def test_backup_answers_when_the_main_model_fails(error, caplog):
    _, _, model = pair([error], [text("hello")])
    reply = ask(model)
    assert (reply.text, reply.model) == ("hello", "backup")
    assert "main could not answer" in caplog.text  # the switch is logged, never silent


def test_stays_with_the_backup_after_switching():
    main, _, model = pair([BUSY], [text("one"), text("two")])
    assert [ask(model).model, ask(model).model] == ["backup", "backup"]
    assert len(main.calls) == 1


def test_goes_back_to_the_main_model_if_the_backup_fails():
    _, _, model = pair([BUSY, text("back")], [text("one"), BUSY])
    assert [ask(model).model, ask(model).model] == ["backup", "main"]


@pytest.mark.parametrize("errors, retryable", [((BUSY, BAD_KEY), True), ((BAD_KEY, BUSY), True),
                                               ((BAD_KEY, BAD_KEY), False)])
def test_when_all_fail_retry_only_if_it_could_help(errors, retryable):
    _, _, model = pair([errors[0]], [errors[1]])
    with pytest.raises(ModelError) as raised:
        ask(model)
    assert isinstance(raised.value, TemporaryModelError) is retryable


def test_a_bug_in_our_code_is_not_hidden():
    _, backup, model = pair([ZeroDivisionError()], [text("hello")])
    with pytest.raises(ZeroDivisionError):
        ask(model)
    assert backup.calls == []


def test_private_data_only_goes_back_to_the_model_that_made_it():
    main, backup, model = pair([text("a", data="main-secret"), BUSY, text("d")], [text("b", data="backup-secret"), BUSY])
    messages = []
    for _ in range(3):  # main answers, then the backup, then main again
        reply = ask(model, messages)
        messages.append({"role": "assistant", "text": reply.text, "provider_data": reply.provider_data})
    assert [m["provider_data"] for m in backup.calls[0]] == [None]
    assert [m["provider_data"] for m in main.calls[2]] == ["main-secret", None]


def test_needs_at_least_one_model():
    with pytest.raises(ValueError):
        FallbackModel([])
