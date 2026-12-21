"""What the agent needs from a language model, whichever company makes it.

The agent only knows the `Model` interface below. Each provider gets a small
adapter that translates to and from it, so switching models never touches the
agent loop. `ScriptedModel` is a stand-in that plays back prepared replies:
free, instant, and the same every time.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol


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


class TemporaryModelError(Exception):
    """The provider is busy or rate-limited: trying again may work."""


class Model(Protocol):
    async def reply(self, system: str, messages: list[dict], tools: list[dict],
                    max_output_tokens: int) -> ModelReply: ...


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
