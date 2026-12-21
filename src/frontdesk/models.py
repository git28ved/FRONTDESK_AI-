"""What the agent needs from a language model, whichever company makes it.

The agent only knows the `Model` interface below. Each provider gets a small
adapter that translates to and from it, so switching models never touches the
agent loop. `ScriptedModel` is a stand-in that plays back prepared replies:
free, instant, and the same every time. `FallbackModel` puts several models in
a row, so a backup answers when the main one can't.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol


log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolCall:
    """The model asking for a tool to be run. It cannot run anything itself."""
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Usage:
    """Tokens one model call used, as reported by the provider."""
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class ModelReply:
    """Either text for the guest, or tools to run first."""
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: Usage = field(default_factory=Usage)
    provider_data: Any = None  # anything the provider wants sent back unchanged next time
    model: str = ""            # which model answered, when there is more than one


class ModelError(Exception):
    """The provider could not answer, e.g. a rejected key. Trying again won't help."""


class TemporaryModelError(ModelError):
    """The provider is busy or rate-limited: trying again may work."""

    def __init__(self, message: str = "", retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after  # seconds the provider asked us to wait, if it said


class Model(Protocol):
    async def reply(self, system: str, messages: list[dict], tools: list[dict],
                    max_output_tokens: int) -> ModelReply: ...


class FallbackModel:
    """Tries models in order until one answers (D-44).

    Make a new one for each conversation. After a switch it stays with the
    backup, so a guest isn't bounced between two models mid-conversation.
    Don't use it in evals: a score must belong to a single model.
    """

    def __init__(self, models: Sequence[tuple[str, Model]]):
        if not models:
            raise ValueError("at least one model is needed")
        self._models = list(models)
        self._current = 0

    async def reply(self, system: str, messages: list[dict], tools: list[dict],
                    max_output_tokens: int) -> ModelReply:
        errors = []
        for offset in range(len(self._models)):
            position = (self._current + offset) % len(self._models)
            name, model = self._models[position]
            try:
                reply = await model.reply(system, _only_own_data(messages, name), tools, max_output_tokens)
            except ModelError as e:
                log.warning("model %s could not answer (%s: %s)", name, type(e).__name__, e)
                errors.append(e)
                continue
            self._current = position
            return replace(reply, model=name, provider_data=(name, reply.provider_data))
        # Nobody answered. If waiting might help any of them, tell the agent to retry.
        temporary = [e for e in errors if isinstance(e, TemporaryModelError)]
        raise min(temporary, key=lambda e: e.retry_after or 0) if temporary else errors[0]


def _only_own_data(messages: list[dict], name: str) -> list[dict]:
    """Give each model back only its own provider_data: another provider's means nothing to it."""
    cleaned = []
    for message in messages:
        if message.get("provider_data") is not None:
            owner, data = message["provider_data"]
            message = {**message, "provider_data": data if owner == name else None}
        cleaned.append(message)
    return cleaned


class ScriptedModel:
    """Plays back prepared replies in order. An exception in the script is raised."""

    def __init__(self, script: Iterable[ModelReply | Exception]):
        self._script = list(script)
        self.calls: list[list[dict]] = []  # the messages it was shown on each call

    async def reply(self, system: str, messages: list[dict], tools: list[dict],
                    max_output_tokens: int) -> ModelReply:
        self.calls.append(list(messages))
        if not self._script:
            raise AssertionError("the agent called the model more often than the script expected")
        step = self._script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step
