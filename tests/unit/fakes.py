"""Fakes for the agent graph tests: a scripted chat model, fake time, a fake policy search.

No real model, no network. The test modules import this file as `fakes`.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

LEAK = "provider-secret-text https://api.groq.example/v1 sk-LEAK"

_ids = itertools.count(1)


class FakeClock:
    """A clock that moves only when the fake sleep is called (or advance())."""

    def __init__(self) -> None:
        self.t = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds

    def advance(self, seconds: float) -> None:
        self.t += seconds


def http_error(status: int, retry_after: float | None = None) -> Exception:
    """A fake provider error with a status code, a Retry-After header and leaky text."""
    error = Exception(LEAK)
    headers = {} if retry_after is None else {"retry-after": str(retry_after)}
    error.status_code = status  # type: ignore[attr-defined]
    error.response = SimpleNamespace(status_code=status, headers=headers)  # type: ignore[attr-defined]
    return error


def text(content: str) -> AIMessage:
    """A model reply with plain text and no tool calls."""
    return AIMessage(content=content)


def truncated_reply(limit: int = 1024) -> AIMessage:
    """An empty reply that stopped because the output budget ran out (all spent on reasoning)."""
    return AIMessage(
        content="",
        response_metadata={"finish_reason": "length"},
        usage_metadata={"input_tokens": 50, "output_tokens": limit, "total_tokens": 50 + limit},
    )


def tool_call(name: str, args: dict[str, Any] | None = None) -> AIMessage:
    """A model reply that calls one tool."""
    return tool_calls([(name, args or {})])


def tool_calls(calls: list[tuple[str, dict[str, Any]]]) -> AIMessage:
    """A model reply that calls several tools at once."""
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": args, "id": f"call_{next(_ids)}", "type": "tool_call"}
            for name, args in calls
        ],
    )


def malformed_tool_call(name: str, raw_args: str) -> AIMessage:
    """A model reply whose tool call arguments were not valid JSON."""
    return AIMessage(
        content="",
        invalid_tool_calls=[
            {
                "name": name,
                "args": raw_args,
                "id": f"call_{next(_ids)}",
                "error": "bad json",
                "type": "invalid_tool_call",
            }
        ],
    )


@dataclass
class Request:
    """One request the fake model received."""

    tools_bound: bool
    messages: list[BaseMessage]


class FakeChatModel:
    """Plays a script: each request gets the next item (AIMessage, or an Exception to raise).

    When the script is empty, `fallback(tools_bound)` supplies the answer (for loop tests).
    """

    def __init__(
        self,
        script: list[Any] | None = None,
        fallback: Callable[[bool], Any] | None = None,
    ) -> None:
        self.script: list[Any] = list(script or [])
        self.fallback = fallback
        self.requests: list[Request] = []
        self.efforts: list[str | None] = []  # per-request reasoning_effort override (None = default)
        self.bound_tools: Any = None

    def _next(
        self, tools_bound: bool, messages: list[BaseMessage], effort: str | None = None
    ) -> Any:
        self.requests.append(Request(tools_bound, list(messages)))
        self.efforts.append(effort)
        if self.script:
            item = self.script.pop(0)
            if callable(item):  # a script step may do something first (for example move the clock)
                item = item()
        elif self.fallback is not None:
            item = self.fallback(tools_bound)
        else:
            raise AssertionError("fake model script exhausted")
        if isinstance(item, Exception):
            raise item
        return item

    def invoke(self, messages: list[BaseMessage]) -> Any:
        return self._next(False, messages)

    def bind(self, **kwargs: Any) -> Any:
        parent = self

        class Plain:
            def invoke(self, messages: list[BaseMessage]) -> Any:
                return parent._next(False, messages, kwargs.get("reasoning_effort"))

        return Plain()

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        if self.bound_tools is None:
            self.bound_tools = tools
        parent = self

        class Bound:
            def invoke(self, messages: list[BaseMessage]) -> Any:
                return parent._next(True, messages, kwargs.get("reasoning_effort"))

        return Bound()


@dataclass
class FakeChunk:
    """Looks like RetrievedChunk (no chromadb needed)."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    score: float = 0.0


class FakeSearcher:
    """A fake policy searcher that records its calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def search(self, query: str, **kwargs: Any) -> list[FakeChunk]:
        self.calls.append((query, kwargs))
        return [FakeChunk("claims-1", "claims", "Not Received Policy", "Claim window", "Text one")]
