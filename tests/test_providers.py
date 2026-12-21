"""The Groq and Gemini connections, tested offline against pretend web answers."""

import asyncio
import json

import httpx2
import pytest

from frontdesk.models import ModelError, TemporaryModelError, ToolCall
from frontdesk.providers import NO_SIGNATURE, GeminiModel, GroqModel, build_model, load_keys

TOOLS = [{"name": "find_booking", "description": "Look up", "input_schema": {"type": "object", "properties": {}}}]
CALL = ToolCall("c1", "find_booking", {"booking_id": "SEA-1001"})
HISTORY = [
    {"role": "user", "text": "Find SEA-1001"},
    {"role": "assistant", "text": "", "tool_calls": (CALL, ToolCall("c2", "find_booking", {})), "provider_data": None},
    {"role": "tool", "call_id": "c1", "name": "find_booking", "result": {"ok": True}},
    {"role": "tool", "call_id": "c2", "name": "find_booking", "result": {"ok": False}},
    {"role": "assistant", "text": "Found it.", "tool_calls": (), "provider_data": None},
    {"role": "user", "text": "Thanks"},
]
GROQ_OK = {"choices": [{"message": {"content": "Hi"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
GEMINI_OK = {"candidates": [{"content": {"parts": [{"text": "Hi"}]}}],
             "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 2, "thoughtsTokenCount": 3,
                               "totalTokenCount": 15}}


def ask(provider, answer, status=200, headers=None, messages=HISTORY, tools=TOOLS):
    """Send the messages to a pretend provider; return its reply and the request it received."""
    seen = []

    def pretend(request):
        seen.append(request)
        if isinstance(answer, Exception):
            raise answer
        content = answer if isinstance(answer, str) else json.dumps(answer)
        return httpx2.Response(status, content=content, headers=headers)

    async def session():
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(pretend)) as client:
            return await provider(client, "secret-key").reply("Be kind", messages, tools, 500)
    return asyncio.run(session()), seen[0]


both = pytest.mark.parametrize("provider, ok", [(GroqModel, GROQ_OK), (GeminiModel, GEMINI_OK)],
                               ids=["groq", "gemini"])


@both
def test_text_and_token_counts_are_read(provider, ok):
    reply, _ = ask(provider, ok)
    assert reply.text == "Hi" and reply.tool_calls == ()
    assert (reply.usage.input_tokens, reply.usage.output_tokens) == (10, 5)  # Gemini: 2 written + 3 thinking


@both
def test_key_is_sent_in_a_header_never_in_the_address(provider, ok):
    _, request = ask(provider, ok)
    assert "secret-key" not in str(request.url)
    assert "secret-key" in request.headers.get("authorization", "") + request.headers.get("x-goog-api-key", "")


@both
@pytest.mark.parametrize("status, temporary", [(429, True), (500, True), (503, True), (400, False), (401, False),
                                               (413, False)])
def test_failures_are_sorted_into_temporary_and_permanent(provider, ok, status, temporary):
    with pytest.raises(ModelError) as raised:
        ask(provider, {"error": {"message": "nope"}}, status, {"retry-after": "7"})
    assert isinstance(raised.value, TemporaryModelError) is temporary
    assert str(status) in str(raised.value) and "nope" in str(raised.value)
    if temporary:
        assert raised.value.retry_after == 7


@both
@pytest.mark.parametrize("answer", [httpx2.ConnectError("x"), httpx2.ReadTimeout("x"), "<html>oops</html>"],
                         ids=["no-connection", "timeout", "not-json"])
def test_connection_problems_are_temporary(provider, ok, answer):
    with pytest.raises(TemporaryModelError):
        ask(provider, answer)


# Groq ----------------------------------------------------------------------

def test_groq_request_format():
    _, request = ask(GroqModel, GROQ_OK)
    body = json.loads(request.content)
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "tool", "tool", "assistant", "user"]
    assert body["messages"][2]["tool_calls"][0]["function"]["arguments"] == '{"booking_id": "SEA-1001"}'
    assert body["messages"][3]["tool_call_id"] == "c1" and body["messages"][3]["content"] == '{"ok": true}'
    assert body["max_completion_tokens"] == 500


def groq_call(arguments):
    call = {"id": "x", "function": {"name": "find_booking", "arguments": arguments}}
    return {**GROQ_OK, "choices": [{"message": {"content": None, "tool_calls": [call]}}]}


def test_groq_tool_call_is_read():
    reply, _ = ask(GroqModel, groq_call('{"booking_id": "SEA-1001"}'))
    assert reply.tool_calls == (ToolCall("x", "find_booking", {"booking_id": "SEA-1001"}),) and reply.text == ""


@pytest.mark.parametrize("arguments", ['{"booking_id": ', '["SEA-1001"]'], ids=["cut-off", "not-an-object"])
def test_groq_broken_arguments_are_asked_again(arguments):
    with pytest.raises(TemporaryModelError):
        ask(GroqModel, groq_call(arguments))


def test_groq_rejecting_the_models_own_tool_call_is_temporary():
    with pytest.raises(TemporaryModelError):
        ask(GroqModel, {"error": {"message": "Invalid tool call", "failed_generation": "{..."}}, 400)


# Gemini --------------------------------------------------------------------

def test_gemini_request_format():
    _, request = ask(GeminiModel, GEMINI_OK)
    contents = json.loads(request.content)["contents"]
    assert [c["role"] for c in contents] == ["user", "model", "user", "model", "user"]
    results = [p["functionResponse"]["id"] for p in contents[2]["parts"]]
    assert results == ["c1", "c2"]  # both results together, in order


def test_gemini_accepts_tool_calls_made_by_groq():
    _, request = ask(GeminiModel, GEMINI_OK)
    first, second = json.loads(request.content)["contents"][1]["parts"]
    assert first["thoughtSignature"] == NO_SIGNATURE and "thoughtSignature" not in second


def test_gemini_gets_its_own_parts_back_unchanged():
    parts = [{"text": "thinking", "thought": True},
             {"functionCall": {"id": "g1", "name": "find_booking", "args": {}}, "thoughtSignature": "abc"}]
    reply, _ = ask(GeminiModel, {**GEMINI_OK, "candidates": [{"content": {"parts": parts}}]})
    assert reply.text == "" and reply.tool_calls == (ToolCall("g1", "find_booking", {}),)
    message = {"role": "assistant", "text": "", "tool_calls": reply.tool_calls, "provider_data": reply.provider_data}
    _, request = ask(GeminiModel, GEMINI_OK, messages=[HISTORY[0], message])
    assert json.loads(request.content)["contents"][1]["parts"] == parts


def test_gemini_blocked_question_is_permanent():
    with pytest.raises(ModelError) as raised:
        ask(GeminiModel, {"promptFeedback": {"blockReason": "OTHER"}})
    assert not isinstance(raised.value, TemporaryModelError)


# Keys ----------------------------------------------------------------------

def test_keys_come_from_the_env_file(tmp_path, monkeypatch):
    for name in ("GROQ_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    env = tmp_path / ".env"
    env.write_text('# GROQ_API_KEY=old\nGROQ_API_KEY= "abc" \nGEMINI_API_KEY=\nOTHER=1\n')
    assert load_keys(env) == {"GROQ_API_KEY": "abc"}
    monkeypatch.setenv("GROQ_API_KEY", "from-environment")
    assert load_keys(env) == {"GROQ_API_KEY": "from-environment"}


def test_groq_is_first_and_gemini_the_backup():
    names = [name for name, _ in build_model(None, {"GEMINI_API_KEY": "b", "GROQ_API_KEY": "a"})._models]
    assert names == ["openai/gpt-oss-120b", "gemini-3.5-flash-lite"]


def test_no_keys_stops_with_a_clear_message():
    with pytest.raises(SystemExit, match="No API key"):
        build_model(None, {})
