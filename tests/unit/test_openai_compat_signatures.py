"""Gemini thought signatures in the OpenAI-compatible adapter. httpx.MockTransport only: no network.

A fake Gemini answers 400 when the first function call of any assistant message after the last
user message has no thought signature (Google's rule), or when a call's arguments are not JSON.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from services.agent.llm.openai_compat import (
    DUMMY_SIGNATURE,
    MAX_SIGNATURE_CHARS,
    SIGNATURES_KEY,
    OpenAICompatChat,
    parse_completion,
    to_openai_messages,
)
from services.agent.llm.router import CircuitBreaker, RoutedLlmClient, make_candidate
from services.agent.settings import LlmSettings, ProviderSpec
from services.agent.tools.read_tools import TOOL_SPECS
from services.agent.tools.results import ListRecorder

NOW = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
KEY = "AIza-test-key-0123456789abcdef-SECRET"
BASE = "https://example.invalid/v1beta/openai/"
REAL = "REAL-SIGNATURE-abc123=="
ALLOWED_MESSAGE_KEYS = {"role", "content", "tool_calls", "tool_call_id"}
ALLOWED_CALL_KEYS = {"id", "type", "function", "extra_content"}


# ---------- helpers ----------


def tool_call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def result(call_id: str) -> ToolMessage:
    return ToolMessage(content='{"ok":true}', tool_call_id=call_id)


def groq_history() -> list[Any]:
    """A mid-turn history made by Groq: one single call, then a parallel pair."""
    return [
        SystemMessage(content="s"),
        HumanMessage(content="where is my order?"),
        AIMessage(content="", tool_calls=[tool_call("g1", "get_order", {"order_id": "DM-1"})]),
        result("g1"),
        AIMessage(
            content="",
            tool_calls=[
                tool_call("g2", "get_payments", {"order_id": "DM-1"}),
                tool_call("g3", "get_refunds", {"order_id": "DM-1"}),
            ],
        ),
        result("g2"),
        result("g3"),
    ]


def first_call_missing_signature(messages: list[dict[str, Any]]) -> bool:
    """Google's rule: the first function call of each assistant message after the last user message."""
    last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
    for message in messages[last_user + 1 :]:
        calls = message.get("tool_calls")
        if message["role"] == "assistant" and calls:
            sig = ((calls[0].get("extra_content") or {}).get("google") or {}).get("thought_signature")
            if not sig:
                return True
    return False


def arguments_not_json(messages: list[dict[str, Any]]) -> bool:
    for message in messages:
        for call in message.get("tool_calls") or []:
            try:
                json.loads(call["function"]["arguments"])
            except ValueError:
                return True
    return False


class FakeGemini:
    """A mock endpoint that enforces the signature and JSON rules, then plays its replies."""

    def __init__(self, *replies: dict[str, Any]) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        if first_call_missing_signature(body["messages"]) or arguments_not_json(body["messages"]):
            error = {"error": {"code": 400, "message": "missing a thought_signature", "status": "INVALID_ARGUMENT"}}
            return httpx.Response(400, json=[error])
        return httpx.Response(200, json=self.replies.pop(0) if self.replies else completion())


def completion(
    content: str = "hi", tool_calls: list[dict[str, Any]] | None = None, finish: str = "stop"
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {"choices": [{"index": 0, "message": message, "finish_reason": finish}]}


def gemini_call(call_id: str, name: str, args: str, signature: str | None = None) -> dict[str, Any]:
    raw: dict[str, Any] = {"id": call_id, "type": "function", "function": {"name": name, "arguments": args}}
    if signature is not None:
        raw["extra_content"] = {"google": {"thought_signature": signature}}
    return raw


def make_chat(handler: Any, name: str = "gemini") -> OpenAICompatChat:
    spec = ProviderSpec(name=name, model="test-model", api_key=KEY, base_url=BASE)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAICompatChat(spec, timeout_s=5.0, max_output_tokens=256, client=client)


def assistant_calls(body: dict[str, Any]) -> list[list[dict[str, Any]]]:
    return [m["tool_calls"] for m in body["messages"] if m["role"] == "assistant" and m.get("tool_calls")]


def signature_of(call: dict[str, Any]) -> str | None:
    return ((call.get("extra_content") or {}).get("google") or {}).get("thought_signature")


# ---------- a Groq-made history sent to Gemini ----------


def test_first_call_of_each_message_gets_the_dummy_and_later_parallel_calls_get_none() -> None:
    handler = FakeGemini(completion())
    make_chat(handler).invoke(groq_history())
    single, pair = assistant_calls(handler.requests[0])
    assert signature_of(single[0]) == DUMMY_SIGNATURE
    assert signature_of(pair[0]) == DUMMY_SIGNATURE
    assert "extra_content" not in pair[1]


def test_the_old_behaviour_fails_the_fake_validator_and_the_new_passes() -> None:
    old_style = to_openai_messages(groq_history())  # no signatures: what we used to send
    assert first_call_missing_signature(old_style) is True
    handler = FakeGemini(completion("fine"))
    reply = make_chat(handler).invoke(groq_history())  # a 400 would raise here
    assert reply.content == "fine"
    assert first_call_missing_signature(handler.requests[0]["messages"]) is False


def test_the_groq_style_request_is_exactly_what_it_always_was() -> None:
    history = [
        HumanMessage(content="u"),
        AIMessage(content="", tool_calls=[tool_call("c1", "get_order", {"order_id": "DM-1"})]),
        result("c1"),
        AIMessage(
            content="",
            invalid_tool_calls=[{"name": "get_order", "args": "{bad", "id": None, "error": "x", "type": "invalid_tool_call"}],
        ),
    ]
    expected = [
        {"role": "user", "content": "u"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_order", "arguments": '{"order_id": "DM-1"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": '{"ok":true}'},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "get_order", "arguments": "{bad"}}],
        },
    ]
    assert to_openai_messages(history) == expected
    # A provider that is not a signature provider (the adapter named "groq") sends the same bytes.
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=completion())

    make_chat(handler, name="groq").invoke(history)
    assert json.dumps(seen[0]["messages"], sort_keys=True) == json.dumps(expected, sort_keys=True)
    assert "thought_signature" not in json.dumps(seen[0])


# ---------- round trip: a real signature is kept and sent back ----------


def test_a_real_signature_is_kept_and_echoed_not_replaced_by_the_dummy() -> None:
    handler = FakeGemini(
        completion("", [gemini_call("gm1", "get_order", '{"order_id":"DM-1"}', REAL)], "tool_calls"),
        completion("done"),
    )
    chat = make_chat(handler)
    first = chat.invoke([SystemMessage(content="s"), HumanMessage(content="u")])
    assert first.additional_kwargs == {SIGNATURES_KEY: {"gm1": REAL}}
    chat.invoke([SystemMessage(content="s"), HumanMessage(content="u"), first, result("gm1")])
    (calls,) = assistant_calls(handler.requests[1])
    assert signature_of(calls[0]) == REAL


def test_a_real_signature_is_never_overwritten_and_only_the_first_call_gets_a_dummy() -> None:
    message = AIMessage(
        content="",
        tool_calls=[tool_call("a", "get_order", {}), tool_call("b", "get_refunds", {})],
        additional_kwargs={SIGNATURES_KEY: {"b": REAL}},
    )
    first, second = to_openai_messages([message], signatures=True)[0]["tool_calls"]
    assert signature_of(first) == DUMMY_SIGNATURE  # the first call had none
    assert signature_of(second) == REAL  # a saved real one is kept as it is
    keep = AIMessage(content="", tool_calls=[tool_call("a", "get_order", {})], additional_kwargs={SIGNATURES_KEY: {"a": REAL}})
    assert signature_of(to_openai_messages([keep], signatures=True)[0]["tool_calls"][0]) == REAL


@pytest.mark.parametrize("bad", [123, "", "x" * (MAX_SIGNATURE_CHARS + 1), {"a": 1}])
def test_an_unusable_signature_in_a_reply_is_not_kept(bad: Any) -> None:
    raw = gemini_call("gm1", "get_order", "{}")
    raw["extra_content"] = {"google": {"thought_signature": bad}}
    reply = parse_completion(completion("", [raw]), SimpleNamespace(next=lambda: "call_1"))  # type: ignore[arg-type]
    assert reply.additional_kwargs == {}


def test_a_reply_without_signatures_has_no_extra_kwargs() -> None:
    reply = parse_completion(completion("hi"), SimpleNamespace(next=lambda: "call_1"))  # type: ignore[arg-type]
    assert reply.additional_kwargs == {}


# ---------- malformed calls never reach Gemini as broken JSON ----------


def test_an_invalid_call_is_replayed_to_gemini_with_empty_json_arguments() -> None:
    history = [
        HumanMessage(content="u"),
        AIMessage(
            content="",
            invalid_tool_calls=[{"name": None, "args": "{bad json", "id": None, "error": "x", "type": "invalid_tool_call"}],
        ),
        result("call_0"),
    ]
    handler = FakeGemini(completion("ok"))
    make_chat(handler).invoke(history)  # the fake rejects non-JSON arguments with a 400
    (calls,) = assistant_calls(handler.requests[0])
    assert calls[0]["id"] == "call_0"  # still pairs with the tool result
    assert calls[0]["function"] == {"name": "invalid_call", "arguments": "{}"}
    assert signature_of(calls[0]) == DUMMY_SIGNATURE
    assert "bad json" not in json.dumps(handler.requests[0])


# ---------- the message allow-list ----------


@pytest.mark.parametrize("name", ["gemini", "groq"])
def test_message_keys_stay_inside_the_allow_list(name: str) -> None:
    handler = FakeGemini(completion()) if name == "gemini" else (lambda _r: httpx.Response(200, json=completion()))
    seen: list[dict[str, Any]] = []

    def spy(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return handler(request)

    make_chat(spy, name=name).invoke(groq_history())
    for message in seen[0]["messages"]:
        assert set(message) <= ALLOWED_MESSAGE_KEYS
        for call in message.get("tool_calls") or []:
            assert set(call) <= ALLOWED_CALL_KEYS
            if "extra_content" in call:
                assert set(call["extra_content"]) == {"google"}
                assert set(call["extra_content"]["google"]) == {"thought_signature"}


# ---------- router level: Groq 429 on the third call, then Gemini ----------


class FakeGroq:
    """A ChatModel that plays a script of AIMessages and exceptions (the same shape the router tests use)."""

    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)

    def _next(self, _messages: list[Any]) -> Any:
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def invoke(self, messages: list[Any]) -> Any:
        return self._next(messages)

    def bind(self, **_kwargs: Any) -> Any:
        return self

    def bind_tools(self, _tools: Any, **_kwargs: Any) -> Any:
        return self


def http_429() -> Exception:
    error = Exception("provider text that must never be kept")
    error.status_code = 429  # type: ignore[attr-defined]
    error.response = SimpleNamespace(status_code=429, headers={})  # type: ignore[attr-defined]
    error.body = None  # type: ignore[attr-defined]
    return error


class FixedClock:
    def __call__(self) -> float:
        return 1000.0

    def sleep(self, _seconds: float) -> None:
        return None


def test_a_mid_turn_groq_429_falls_back_to_gemini_with_a_valid_history(
    caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = FixedClock()
    groq = FakeGroq(
        [
            AIMessage(content="", tool_calls=[tool_call("g1", "get_order", {"order_id": "DM-1"})]),
            AIMessage(
                content="",
                tool_calls=[
                    tool_call("g2", "get_payments", {"order_id": "DM-1"}),
                    tool_call("g3", "get_refunds", {"order_id": "DM-1"}),
                ],
            ),
            http_429(),  # the third call
        ]
    )
    gemini_server = FakeGemini(
        completion("", [gemini_call("gm1", "get_shipment_timeline", '{"order_id":"DM-1"}', REAL)], "tool_calls")
    )
    gemini = make_chat(gemini_server)
    settings = {"api_key": KEY, "max_retries": 0}
    candidates = {
        name: make_candidate(
            name,
            chat,
            LlmSettings(model=f"{name}-model", **settings),
            TOOL_SPECS,
            clock=clock,
            sleep=clock.sleep,
            jitter=lambda: 0.0,
            now=lambda: NOW,
        )
        for name, chat in (("groq", groq), ("gemini", gemini))
    }
    route = [candidates["groq"], candidates["gemini"]]
    client = RoutedLlmClient(
        {"investigate": route, "respond": route},
        candidates["groq"].settings,
        CircuitBreaker(99, 60.0, clock),
        max_provider_attempts=12,
        clock=clock,
        sleep=clock.sleep,
        jitter=lambda: 0.0,
        now=lambda: NOW,
    )
    recorder = ListRecorder()
    turn = client.for_turn("sess-1", recorder, "turn-1")

    history: list[Any] = [SystemMessage(content="s"), HumanMessage(content="where is my order?")]
    with caplog.at_level(logging.DEBUG):
        first = turn.call(history, node="investigate")
        history += [first, result("g1")]
        second = turn.call(history, node="investigate")
        history += [second, result("g2"), result("g3")]
        third = turn.call(history, node="investigate")  # Groq answers 429; Gemini takes over

    assert third.tool_calls[0]["name"] == "get_shipment_timeline"
    assert [r.provider for r in recorder.llm_records] == ["groq", "groq", "groq", "gemini"]
    (request,) = gemini_server.requests  # one request, and the fake did not answer 400
    assert not first_call_missing_signature(request["messages"])
    single, pair = assistant_calls(request)
    assert signature_of(single[0]) == signature_of(pair[0]) == DUMMY_SIGNATURE
    assert "extra_content" not in pair[1]
    assert third.additional_kwargs[SIGNATURES_KEY] == {"gm1": REAL}

    # Nothing about signatures is logged, printed or kept in the records.
    shown = capsys.readouterr().out + caplog.text + repr(recorder.llm_records)
    assert REAL not in shown and DUMMY_SIGNATURE not in shown and "thought_signature" not in shown
