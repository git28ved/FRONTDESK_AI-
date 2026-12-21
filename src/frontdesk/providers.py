"""Connections to the real models: Groq (main) and Gemini (backup).

Each class translates our own message format into the provider's web request,
and the answer back into a `ModelReply`. They use plain HTTP rather than each
company's library: it is little code, and nothing is hidden.

httpx2 checks website certificates against the operating system's own list.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx2

from .models import FallbackModel, Model, ModelError, ModelReply, TemporaryModelError, ToolCall, Usage

GROQ_MODEL = "openai/gpt-oss-120b"
GEMINI_MODEL = "gemini-3.5-flash-lite"
TIMEOUT_SECONDS = 15  # both models normally answer within a few seconds

# Busy, rate-limited, timed out or broken on their side: worth another try.
TEMPORARY_STATUSES = {408, 429, 498, 500, 502, 503, 504}

# Gemini 3 insists on a signature with each tool call it is shown. For a call
# made by another model, Google documents this value to skip the check.
NO_SIGNATURE = "skip_thought_signature_validator"


async def _post(client: httpx2.AsyncClient, url: str, headers: dict, body: dict) -> dict:
    """Send one request. Every way it can fail becomes one of our two error types."""
    try:
        response = await client.post(url, headers=headers, json=body, timeout=TIMEOUT_SECONDS)
    except httpx2.TransportError as e:  # no connection, or no answer in time
        raise TemporaryModelError(f"no connection: {type(e).__name__}") from e
    if response.is_success:
        try:
            return response.json()
        except ValueError as e:
            raise TemporaryModelError("the answer was not valid JSON") from e

    try:
        error = response.json()["error"]
        message = str(error["message"])
    except (ValueError, KeyError, TypeError):
        error, message = {}, "no details"
    text = f"HTTP {response.status_code}: {message[:300]}"
    # Groq answers 400 when the *model* wrote a broken tool call. Asking again usually fixes that.
    broken_call = "failed_generation" in error or error.get("code") == "tool_use_failed"
    if response.status_code in TEMPORARY_STATUSES or broken_call:
        raise TemporaryModelError(text, retry_after=_seconds(response.headers.get("retry-after")))
    raise ModelError(text)


def _seconds(value: str | None) -> float | None:
    try:
        return float(value) if value else None
    except ValueError:
        return None


class GroqModel:
    """Groq's chat API, which follows OpenAI's format."""

    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, client: httpx2.AsyncClient, api_key: str, model: str = GROQ_MODEL):
        self._client, self._api_key, self._model = client, api_key, model

    async def reply(self, system: str, messages: list[dict], tools: list[dict],
                    max_output_tokens: int) -> ModelReply:
        data = await _post(self._client, self.URL, {"Authorization": f"Bearer {self._api_key}"}, {
            "model": self._model,
            "messages": [{"role": "system", "content": system}, *map(self._message, messages)],
            "tools": [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                        "parameters": t["input_schema"]}} for t in tools],
            "max_completion_tokens": max_output_tokens,
            "reasoning_effort": "low",  # hidden thinking counts towards our token limits
        })
        try:
            message, usage = data["choices"][0]["message"], data["usage"]
            calls = tuple(ToolCall(c["id"], c["function"]["name"], _arguments(c["function"]["arguments"]))
                          for c in message.get("tool_calls") or ())
            return ModelReply(text=message.get("content") or "", tool_calls=calls, model=self._model,
                              usage=Usage(usage["prompt_tokens"], usage["completion_tokens"]))
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise TemporaryModelError(f"unexpected answer from Groq: {type(e).__name__} {e}") from e

    @staticmethod
    def _message(m: dict) -> dict[str, Any]:
        if m["role"] == "tool":
            return {"role": "tool", "tool_call_id": m["call_id"], "name": m["name"], "content": json.dumps(m["result"])}
        out: dict[str, Any] = {"role": m["role"], "content": m["text"]}
        if m.get("tool_calls"):
            out["tool_calls"] = [{"id": c.id, "type": "function",
                                  "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                                 for c in m["tool_calls"]]
        return out


def _arguments(text: str) -> dict[str, Any]:
    arguments = json.loads(text or "{}")
    if not isinstance(arguments, dict):
        raise ValueError("tool arguments must be a JSON object")
    return arguments


class GeminiModel:
    """Google's generateContent API."""

    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, client: httpx2.AsyncClient, api_key: str, model: str = GEMINI_MODEL):
        self._client, self._api_key, self._model = client, api_key, model

    async def reply(self, system: str, messages: list[dict], tools: list[dict],
                    max_output_tokens: int) -> ModelReply:
        body: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": self._contents(messages),
            "generationConfig": {"maxOutputTokens": max_output_tokens, "thinkingConfig": {"thinkingLevel": "low"}},
        }
        if tools:
            body["tools"] = [{"functionDeclarations": [
                {"name": t["name"], "description": t["description"], "parametersJsonSchema": t["input_schema"]}
                for t in tools]}]
        # The key goes in a header, never in the URL, where it could end up in logs.
        data = await _post(self._client, self.URL.format(model=self._model), {"x-goog-api-key": self._api_key}, body)
        if not data.get("candidates"):
            raise ModelError(f"Gemini gave no answer: {data.get('promptFeedback')}")
        try:
            parts = data["candidates"][0].get("content", {}).get("parts", [])
            calls = tuple(ToolCall(p["functionCall"].get("id") or f"call_{len(messages)}_{i}",
                                   p["functionCall"]["name"], p["functionCall"].get("args") or {})
                          for i, p in enumerate(parts) if "functionCall" in p)
            usage = data["usageMetadata"]
            return ModelReply(
                text="".join(p["text"] for p in parts if "text" in p and not p.get("thought")),
                tool_calls=calls, model=self._model,
                # Total minus prompt, so that hidden thinking tokens are counted too.
                usage=Usage(usage["promptTokenCount"], usage["totalTokenCount"] - usage["promptTokenCount"]),
                provider_data=parts,  # includes signatures Gemini wants back unchanged
            )
        except (KeyError, IndexError, TypeError) as e:
            raise TemporaryModelError(f"unexpected answer from Gemini: {type(e).__name__} {e}") from e

    @staticmethod
    def _contents(messages: list[dict]) -> list[dict]:
        contents: list[dict] = []
        for m in messages:
            if m["role"] == "tool":
                role, parts = "user", [{"functionResponse": {"id": m["call_id"], "name": m["name"],
                                                             "response": m["result"]}}]
            elif m["role"] == "user":
                role, parts = "user", [{"text": m["text"]}]
            elif m.get("provider_data"):
                role, parts = "model", list(m["provider_data"])
            else:  # written by our own code, or by the other model
                role, parts = "model", [{"text": m["text"]}] if m["text"] else []
                for i, c in enumerate(m.get("tool_calls") or ()):
                    part = {"functionCall": {"id": c.id, "name": c.name, "args": c.arguments}}
                    if i == 0:
                        part["thoughtSignature"] = NO_SIGNATURE
                    parts.append(part)
            # Results of several tool calls must arrive together, so join neighbours with the same role.
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"].extend(parts)
            else:
                contents.append({"role": role, "parts": parts})
        return contents


def load_keys(path: str | Path = ".env") -> dict[str, str]:
    """Read API keys from the environment first, then from the .env file."""
    keys: dict[str, str] = {}
    if Path(path).is_file():
        for line in Path(path).read_text().splitlines():
            name, equals, value = line.partition("=")
            if equals and not name.lstrip().startswith("#"):
                keys[name.strip()] = value.strip().strip("\"'")
    names = ("GROQ_API_KEY", "GEMINI_API_KEY")
    return {n: v for n in names if (v := os.environ.get(n) or keys.get(n))}


def build_model(client: httpx2.AsyncClient, keys: dict[str, str]) -> FallbackModel:
    """Groq first, Gemini as the backup (D-45). A missing key just skips that model."""
    models: list[tuple[str, Model]] = []
    if key := keys.get("GROQ_API_KEY"):
        models.append((GROQ_MODEL, GroqModel(client, key)))
    if key := keys.get("GEMINI_API_KEY"):
        models.append((GEMINI_MODEL, GeminiModel(client, key)))
    if not models:
        raise SystemExit("No API key found. Copy .env.example to .env and add GROQ_API_KEY or GEMINI_API_KEY.")
    return FallbackModel(models)
