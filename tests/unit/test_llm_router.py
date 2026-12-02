"""Unit tests for RoutedLlmClient, RoutedLlmTurn and build_llm_client.

Fake providers and a fake clock: no network, no real keys, no .env, no real waiting.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from services.agent.llm.groq_client import LlmClient, LlmError
from services.agent.llm.openai_compat import OpenAICompatChat
from services.agent.llm.router import (
    CircuitBreaker,
    RoutedLlmClient,
    RoutedLlmTurn,
    build_llm_client,
    make_candidate,
)
from services.agent.settings import LlmSettings, ProviderSpec, RouteSettings
from services.agent.tools.read_tools import TOOL_SPECS
from services.agent.tools.results import FallbackReason, ListRecorder, LlmStatus

KEY = "gsk_test_key_abcdefghijklmnopqrstuvwxyz0123456789"
URL = "https://api.example.invalid/v1"
LEAK = f"provider-secret-text {URL} {KEY}"
NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)
MESSAGES = [HumanMessage(content="hello")]


# ---------- fakes ----------


class Clock:
    """A clock that moves only when a fake sleeps, a fake provider is slow, or advance() is called."""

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


class Slow:
    """A scripted answer that takes `seconds` of (fake) time first."""

    def __init__(self, seconds: float, result: Any) -> None:
        self.seconds = seconds
        self.result = result


class APITimeoutError(Exception):
    """Same class name as the Groq SDK's timeout error."""


class APIConnectionError(Exception):
    """Same class name as the Groq SDK's connection error."""


def http_error(status: int, retry_after: float | None = None, body: dict[str, Any] | None = None) -> Exception:
    """A fake provider error: status, Retry-After, a body, and leaky text that must never be kept."""
    error = Exception(LEAK)
    headers = {} if retry_after is None else {"retry-after": str(retry_after)}
    error.status_code = status  # type: ignore[attr-defined]
    error.response = SimpleNamespace(status_code=status, headers=headers)  # type: ignore[attr-defined]
    error.body = body  # type: ignore[attr-defined]
    return error


def tool_use_failed() -> Exception:
    body = {"error": {"type": "invalid_request_error", "code": "tool_use_failed", "message": "m"}}
    return http_error(400, body=body)


def bad_request() -> Exception:
    body = {"error": {"type": "invalid_request_error", "message": "bad thing"}}
    return http_error(400, body=body)


def ok(text: str = "hi") -> AIMessage:
    return AIMessage(content=text)


def empty_truncated() -> AIMessage:
    return AIMessage(content="", response_metadata={"finish_reason": "length"})


class FakeChat:
    """A ChatModel that plays a script (AIMessage, Exception or Slow) and logs every request."""

    def __init__(self, name: str, script: list[Any], log: list[tuple[str, bool]], clock: Clock) -> None:
        self.name = name
        self.script = list(script)
        self.log = log
        self.clock = clock
        self.seen: list[list[Any]] = []

    def _next(self, tools_bound: bool, messages: list[Any]) -> Any:
        self.log.append((self.name, tools_bound))
        self.seen.append(list(messages))
        item = self.script.pop(0)
        if isinstance(item, Slow):
            self.clock.advance(item.seconds)
            item = item.result
        if isinstance(item, Exception):
            raise item
        return item

    def invoke(self, messages: list[Any]) -> Any:
        return self._next(False, messages)

    def bind(self, **kwargs: Any) -> Any:
        parent = self

        class Plain:
            def invoke(self, messages: list[Any]) -> Any:
                return parent._next(False, messages)

        return Plain()

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        parent = self

        class Bound:
            def invoke(self, messages: list[Any]) -> Any:
                return parent._next(True, messages)

        return Bound()


def make_router(
    scripts: dict[str, list[Any]],
    *,
    routes: dict[str, list[str]] | None = None,
    per_provider: dict[str, dict[str, Any]] | None = None,
    breaker_failures: int = 99,
    cooldown: float = 60.0,
    max_provider_attempts: int = 12,
    **overrides: Any,
) -> SimpleNamespace:
    """A RoutedLlmClient over fake providers (max_retries 0 unless a test says otherwise)."""
    clock = Clock()
    log: list[tuple[str, bool]] = []
    chats: dict[str, FakeChat] = {}
    candidates = {}
    for name, script in scripts.items():
        values: dict[str, Any] = {"model": f"{name}-model", "api_key": KEY, "max_retries": 0}
        values.update(overrides)
        values.update((per_provider or {}).get(name, {}))
        chats[name] = FakeChat(name, script, log, clock)
        candidates[name] = make_candidate(
            name,
            chats[name],
            LlmSettings(**values),
            TOOL_SPECS,
            clock=clock,
            sleep=clock.sleep,
            jitter=lambda: 0.0,
            now=lambda: NOW,
        )
    names = routes or {"investigate": list(scripts), "respond": list(scripts)}
    breaker = CircuitBreaker(breaker_failures, cooldown, clock)
    client = RoutedLlmClient(
        {node: [candidates[n] for n in route] for node, route in names.items()},
        candidates[next(iter(scripts))].settings,
        breaker,
        max_provider_attempts=max_provider_attempts,
        clock=clock,
        sleep=clock.sleep,
        jitter=lambda: 0.0,
        now=lambda: NOW,
    )
    recorder = ListRecorder()
    return SimpleNamespace(
        client=client,
        clock=clock,
        log=log,
        chats=chats,
        candidates=candidates,
        breaker=breaker,
        recorder=recorder,
        turn=client.for_turn("sess-1", recorder, "turn-1"),
    )


def call(router: SimpleNamespace, node: str = "investigate", with_tools: bool = True) -> AIMessage:
    return router.turn.call(MESSAGES, node=node, with_tools=with_tools)


def new_turn(router: SimpleNamespace) -> None:
    """Start a fresh customer turn (new deadline and call cap); the breaker state is shared."""
    router.turn = router.client.for_turn("sess-1", router.recorder, "turn-next")


def reasons(router: SimpleNamespace) -> list[Any]:
    return [r.fallback_reason for r in router.recorder.llm_records]


# ---------- fallback: the triggers ----------


@pytest.mark.parametrize(
    ("failure", "status", "reason", "expected"),
    [
        (http_error(429, retry_after=5), LlmStatus.RATE_LIMITED, "http_429", FallbackReason.RATE_LIMITED),
        (http_error(500), LlmStatus.UNAVAILABLE, "http_500", FallbackReason.SERVER_ERROR),
        (http_error(503), LlmStatus.UNAVAILABLE, "http_503", FallbackReason.SERVER_ERROR),
        (APITimeoutError(), LlmStatus.UNAVAILABLE, "network_error", FallbackReason.TIMEOUT_OR_NETWORK),
        (APIConnectionError(), LlmStatus.UNAVAILABLE, "network_error", FallbackReason.TIMEOUT_OR_NETWORK),
        (tool_use_failed(), LlmStatus.BAD_REQUEST, "http_400", FallbackReason.TOOL_CALL_REJECTED),
    ],
)
def test_falls_back_to_the_next_provider(
    failure: Exception, status: LlmStatus, reason: str, expected: FallbackReason
) -> None:
    router = make_router({"groq": [failure], "gemini": [ok("from gemini")]}, max_retries=2)
    assert call(router).content == "from gemini"
    assert router.log == [("groq", True), ("gemini", True)]  # no retry and no backoff on the first
    assert router.clock.sleeps == []
    first, second = router.recorder.llm_records
    assert (first.provider, first.model, first.route_index) == ("groq", "groq-model", 0)
    assert (first.status, first.internal_reason, first.fallback_reason) == (status, reason, expected)
    assert (second.provider, second.model, second.route_index) == ("gemini", "gemini-model", 1)
    assert (second.status, second.fallback_reason) == (LlmStatus.OK, None)
    assert router.turn.calls_made == 1


def test_falls_back_when_the_reply_stays_empty_after_the_low_effort_retry() -> None:
    router = make_router({"groq": [empty_truncated(), empty_truncated()], "gemini": [ok("answer")]})
    assert call(router, "respond", with_tools=False).content == "answer"
    assert router.log == [("groq", False), ("groq", False), ("gemini", False)]
    first = router.recorder.llm_records[0]
    assert (first.status, first.internal_reason, first.attempts) == (LlmStatus.BAD_RESPONSE, "output_truncated", 2)
    assert first.fallback_reason == FallbackReason.EMPTY_OUTPUT


def test_the_same_messages_and_tools_go_to_every_provider() -> None:
    router = make_router({"groq": [tool_use_failed()], "gemini": [ok()]})
    call(router)
    assert router.chats["groq"].seen == router.chats["gemini"].seen == [MESSAGES]
    assert router.log == [("groq", True), ("gemini", True)]  # tools bound on both


def test_the_last_provider_keeps_todays_retries_and_a_non_last_does_not() -> None:
    router = make_router({"groq": [http_error(500)], "gemini": [http_error(500), ok("late")]}, max_retries=2)
    assert call(router).content == "late"
    assert router.log == [("groq", True), ("gemini", True), ("gemini", True)]
    assert router.clock.sleeps == [1.0]  # one backoff, from the last provider only
    assert router.recorder.llm_records[1].attempts == 2


# ---------- no fallback ----------


def test_no_fallback_on_our_own_bad_request() -> None:
    router = make_router({"groq": [bad_request()], "gemini": [ok()]})
    with pytest.raises(LlmError) as info:
        call(router)
    assert (info.value.status, info.value.reason) == (LlmStatus.BAD_REQUEST, "http_400")
    assert info.value.provider_code == "invalid_request_error"
    assert router.log == [("groq", True)]  # gemini was never asked
    (record,) = router.recorder.llm_records
    assert record.fallback_reason is None and record.provider == "groq"


def test_no_fallback_when_the_call_cap_is_reached() -> None:
    router = make_router({"groq": [ok(), ok()], "gemini": [ok()]}, max_llm_calls=1)
    call(router)
    with pytest.raises(LlmError) as info:
        call(router)
    assert info.value.status == LlmStatus.CAP_REACHED
    assert len(router.log) == 1 and len(router.recorder.llm_records) == 1  # no request, no record


def test_no_fallback_when_the_deadline_passed() -> None:
    router = make_router({"groq": [ok()], "gemini": [ok()]}, turn_deadline_s=30.0)
    router.clock.advance(31)
    with pytest.raises(LlmError) as info:
        call(router)
    assert info.value.status == LlmStatus.DEADLINE
    assert router.log == [] and router.recorder.llm_records == []
    assert router.turn.calls_made == 0


def test_the_deadline_ends_a_call_between_attempts() -> None:
    router = make_router({"groq": [Slow(40, http_error(500))], "gemini": [ok()]}, turn_deadline_s=30.0)
    with pytest.raises(LlmError) as info:
        call(router)
    assert info.value.status == LlmStatus.DEADLINE
    assert router.log == [("groq", True)]  # gemini got no turn: no time left
    assert reasons(router) == [FallbackReason.SERVER_ERROR]


# ---------- circuit breaker inside the router ----------


def test_401_falls_back_and_opens_the_breaker_at_once() -> None:
    router = make_router({"groq": [http_error(401), ok("g")], "gemini": [ok("a"), ok("b")]}, breaker_failures=5)
    assert call(router).content == "a"
    assert reasons(router) == [FallbackReason.MISCONFIGURED, None]
    assert router.breaker.is_open("groq") is True
    assert call(router).content == "b"  # groq is skipped: no request and no record for it
    assert router.log == [("groq", True), ("gemini", True), ("gemini", True)]
    last = router.recorder.llm_records[-1]
    assert (last.provider, last.route_index) == ("gemini", 0)  # the first provider TRIED
    assert len(router.recorder.llm_records) == 3


def test_breaker_opens_after_n_failures_skips_and_recovers() -> None:
    router = make_router(
        {"groq": [http_error(500), http_error(500), ok("g4"), ok("g5")], "gemini": [ok("a")] * 3},
        breaker_failures=2,
    )
    call(router)
    call(router)  # the second failure opens the breaker
    call(router)  # groq is skipped
    assert router.log == [
        ("groq", True), ("gemini", True),
        ("groq", True), ("gemini", True),
        ("gemini", True),
    ]  # fmt: skip
    router.clock.advance(61)
    new_turn(router)  # the cooldown passes between turns, each turn has its own deadline
    assert call(router).content == "g4"  # the half-open probe succeeds
    assert call(router).content == "g5"  # and the breaker is closed again
    assert router.log[-2:] == [("groq", True), ("groq", True)]
    assert router.breaker.is_open("groq") is False


def test_a_failed_half_open_probe_opens_the_breaker_again() -> None:
    router = make_router(
        {"groq": [http_error(500), http_error(500), ok("g5"), ok("g6")], "gemini": [ok()] * 4},
        breaker_failures=1,
    )
    call(router)  # opens
    router.clock.advance(30)
    new_turn(router)
    call(router)  # skipped
    router.clock.advance(31)
    new_turn(router)
    call(router)  # the probe fails
    router.clock.advance(30)
    new_turn(router)
    call(router)  # skipped again: the cooldown restarted
    assert [name for name, _tools in router.log].count("groq") == 2
    router.clock.advance(31)
    new_turn(router)
    assert call(router).content == "g5"  # a second probe succeeds
    assert call(router).content == "g6"


def test_when_every_provider_is_blocked_each_is_still_tried_once_in_order() -> None:
    router = make_router(
        {"groq": [http_error(500), http_error(500)], "gemini": [http_error(500), ok("late")]},
        breaker_failures=1,
    )
    with pytest.raises(LlmError) as info:
        call(router)
    assert info.value.reason == "http_500"  # the last provider's error, as today
    assert router.breaker.is_open("groq") and router.breaker.is_open("gemini")
    assert call(router).content == "late"  # all blocked: we still try them, once each, in order
    assert router.log == [("groq", True), ("gemini", True), ("groq", True), ("gemini", True)]
    assert router.breaker.is_open("gemini") is False  # the success closed it


# ---------- caps ----------


def test_a_fallback_does_not_use_up_another_logical_call() -> None:
    router = make_router(
        {"groq": [http_error(500), ok("2")], "gemini": [ok("1"), ok("x")]}, max_llm_calls=2
    )
    call(router)  # two provider attempts, one logical call
    assert router.turn.calls_made == 1
    call(router)
    assert router.turn.calls_made == 2
    with pytest.raises(LlmError) as info:
        call(router)
    assert info.value.status == LlmStatus.CAP_REACHED and info.value.reason == "llm_call_cap"


def test_each_provider_is_tried_at_most_once_per_call() -> None:
    router = make_router({"a": [http_error(500)], "b": [http_error(429)], "c": [http_error(503)]})
    with pytest.raises(LlmError) as info:
        call(router)
    assert info.value.reason == "http_503"  # the last provider's error
    assert [name for name, _tools in router.log] == ["a", "b", "c"]
    assert [r.route_index for r in router.recorder.llm_records] == [0, 1, 2]
    assert router.turn.provider_attempts == 3 and router.turn.calls_made == 1


def test_the_attempt_budget_stops_requests_with_the_existing_cap_error() -> None:
    router = make_router(
        {"a": [http_error(500), http_error(500)], "b": [http_error(500)]}, max_provider_attempts=3
    )
    with pytest.raises(LlmError):
        call(router)  # attempts 1 and 2
    with pytest.raises(LlmError) as info:
        call(router)  # attempt 3 (a), then the budget stops it before b
    assert (info.value.status, info.value.reason) == (LlmStatus.CAP_REACHED, "provider_attempt_cap")
    assert [name for name, _tools in router.log] == ["a", "b", "a"]
    with pytest.raises(LlmError) as again:
        call(router)  # the budget is spent: nothing is requested at all
    assert again.value.status == LlmStatus.CAP_REACHED
    assert len(router.log) == 3 and router.turn.provider_attempts == 3
    assert router.turn.calls_made == 2  # a refused call is not counted


def test_a_provider_with_a_long_limiter_wait_is_a_fallback_not_a_sleep() -> None:
    router = make_router(
        {"groq": [ok("first"), ok("never")], "gemini": [ok("from gemini")]},
        per_provider={"groq": {"requests_per_minute": 1}},
    )
    assert call(router).content == "first"
    assert call(router).content == "from gemini"  # groq's limiter would make this wait 60 s
    assert router.clock.sleeps == []
    skipped = router.recorder.llm_records[1]
    assert (skipped.provider, skipped.status, skipped.internal_reason) == (
        "groq", LlmStatus.RATE_LIMITED, "limiter_wait_too_long",
    )  # fmt: skip
    assert (skipped.attempts, skipped.fallback_reason) == (0, FallbackReason.RATE_LIMITED)
    assert router.log == [("groq", True), ("gemini", True)]  # groq made no second request


def test_every_provider_has_its_own_limiter() -> None:
    router = make_router({"groq": [ok()], "gemini": [ok()]}, per_provider={"groq": {"requests_per_minute": 1}})
    groq, gemini = router.candidates["groq"], router.candidates["gemini"]
    assert groq.with_retries._limiter is groq.without_retries._limiter  # one budget per provider
    assert groq.with_retries._limiter is not gemini.with_retries._limiter
    for _ in range(5):  # a full Groq limiter never throttles Gemini
        gemini.with_retries._limiter.acquire(0)
    groq.with_retries._limiter.acquire(0)
    with pytest.raises(LlmError):
        groq.with_retries._limiter.acquire(0)


def test_the_two_steps_share_one_limiter_per_provider() -> None:
    router = make_router({"groq": [ok()], "gemini": [ok()]})
    investigate = {c.name: c for c in router.client.route_for("investigate")}
    respond = {c.name: c for c in router.client.route_for("respond")}
    assert investigate["groq"] is respond["groq"]


def test_steps_can_have_different_routes() -> None:
    router = make_router(
        {"groq": [http_error(500), ok("r")], "gemini": [ok("i")]},
        routes={"investigate": ["gemini", "groq"], "respond": ["groq"]},
    )
    assert call(router, "investigate").content == "i"
    with pytest.raises(LlmError):  # respond has only groq: no fallback target
        call(router, "respond", with_tools=False)
    assert router.log == [("gemini", True), ("groq", False)]


# ---------- records and the turn's numbers ----------


def test_turn_numbers_for_the_summary() -> None:
    router = make_router({"groq": [http_error(429)], "gemini": [ok()]})
    assert (router.turn.provider_attempts, router.turn.fallbacks) == (0, 0)
    assert router.turn.final_provider is None and router.turn.final_model is None
    call(router)
    assert router.turn.provider_attempts == 2
    assert router.turn.fallbacks == 1
    assert (router.turn.final_provider, router.turn.final_model) == ("gemini", "gemini-model")


def test_records_hold_no_key_url_or_provider_text() -> None:
    router = make_router(
        {"a": [http_error(500)], "b": [http_error(401)], "c": [ok("secret model answer")]}
    )
    call(router)
    assert len(router.recorder.llm_records) == 3
    for record in router.recorder.llm_records:
        text = repr(asdict(record))
        for forbidden in (KEY, "https://", "api.example", "provider-secret", "secret model answer", "hello"):
            assert forbidden not in text
    for shown in (repr(router.client), str(router.client)):
        assert KEY not in shown and "https://" not in shown
    assert "groq" not in repr(router.client)  # only the configured names are shown
    assert "a:a-model" in repr(router.client)


def test_a_final_error_holds_no_key_or_provider_text() -> None:
    router = make_router({"a": [http_error(500)], "b": [http_error(502)]})
    with pytest.raises(LlmError) as info:
        call(router)
    assert KEY not in str(info.value) and "https://" not in str(info.value)


def test_capture_400_is_switched_on_for_the_inner_clients() -> None:
    router = make_router({"groq": [bad_request()], "gemini": [ok()]})
    assert router.client.capture_400 is False
    router.client.capture_400 = True
    with pytest.raises(LlmError):
        call(router)
    ((session, node, detail),) = router.client.captured_400
    assert (session, node) == ("sess-1", "investigate") and "bad thing" in detail
    assert KEY not in detail


def test_the_client_validates_its_inputs() -> None:
    router = make_router({"groq": [ok()]})
    with pytest.raises(ValueError):
        RoutedLlmClient({}, router.client.settings, router.breaker, max_provider_attempts=1)
    with pytest.raises(ValueError):
        RoutedLlmClient({"investigate": []}, router.client.settings, router.breaker, max_provider_attempts=1)
    with pytest.raises(ValueError):
        RoutedLlmClient(
            {"investigate": [router.candidates["groq"]]}, router.client.settings, router.breaker, max_provider_attempts=0
        )
    assert isinstance(router.turn, RoutedLlmTurn)


# ---------- build_llm_client ----------


def groq_spec() -> ProviderSpec:
    return ProviderSpec(name="groq", model="groq-model", api_key=KEY)


def gemini_spec() -> ProviderSpec:
    return ProviderSpec(name="gemini", model="gemini-model", api_key="AIza-test-key", base_url=URL)


def route_settings(*specs: ProviderSpec, routes: dict[str, tuple[str, ...]] | None = None) -> RouteSettings:
    names = tuple(s.name for s in specs)
    return RouteSettings(providers=tuple(specs), routes=routes or {"investigate": names, "respond": names})


def fakes(clock: Clock, log: list[tuple[str, bool]], scripts: dict[str, list[Any]]) -> Any:
    return lambda spec, settings: FakeChat(spec.name, scripts[spec.name], log, clock)


def test_one_provider_gives_a_plain_llm_client_with_todays_behaviour() -> None:
    script = [http_error(429, retry_after=1), ok("fine")]
    clock_a, log_a = Clock(), []
    built = build_llm_client(
        route_settings(groq_spec()),
        TOOL_SPECS,
        make_model=fakes(clock_a, log_a, {"groq": script}),
        clock=clock_a,
        sleep=clock_a.sleep,
        jitter=lambda: 0.0,
        now=lambda: NOW,
    )
    clock_b, log_b = Clock(), []
    direct_settings = LlmSettings(model="groq-model", api_key=KEY)
    direct = LlmClient(
        FakeChat("groq", script, log_b, clock_b),
        direct_settings,
        TOOL_SPECS,
        clock=clock_b,
        sleep=clock_b.sleep,
        jitter=lambda: 0.0,
        now=lambda: NOW,
    )
    assert type(built) is LlmClient
    assert built.settings == direct_settings

    records = []
    for client in (built, direct):
        recorder = ListRecorder()
        assert client.for_turn("s", recorder).call(MESSAGES, node="investigate").content == "fine"
        records.append([asdict(r) for r in recorder.llm_records])
    assert records[0] == records[1]  # the same records ...
    assert log_a == log_b == [("groq", True), ("groq", True)]  # ... and the same request sequence
    assert clock_a.sleeps == clock_b.sleeps == [1.0]  # the retry still waits (the only provider)
    assert records[0][0]["provider"] is None and records[0][0]["fallback_reason"] is None
    assert records[0][0]["attempts"] == 2


def test_one_groq_provider_with_the_real_factory_is_what_build_groq_client_gives() -> None:
    client = build_llm_client(route_settings(groq_spec()), TOOL_SPECS)  # builds ChatGroq; no request
    assert type(client) is LlmClient
    assert type(client._model).__name__ == "ChatGroq"  # type: ignore[union-attr]
    assert KEY not in repr(client)


def test_two_providers_give_a_routed_client_with_the_right_model_objects() -> None:
    client = build_llm_client(route_settings(groq_spec(), gemini_spec()), TOOL_SPECS, now=lambda: NOW)
    assert isinstance(client, RoutedLlmClient)
    assert [c.name for c in client.route_for("investigate")] == ["groq", "gemini"]
    assert [c.name for c in client.route_for("respond")] == ["groq", "gemini"]
    groq, gemini = client.route_for("investigate")
    assert type(groq.with_retries._model).__name__ == "ChatGroq"
    assert isinstance(gemini.with_retries._model, OpenAICompatChat)  # type: ignore[union-attr]
    assert groq.with_retries.settings.max_retries == 2 and groq.without_retries.settings.max_retries == 0
    assert client.settings.model == "groq-model"
    for shown in (repr(client), repr(groq), repr(gemini)):
        assert KEY not in shown and "AIza-test-key" not in shown and URL not in shown
    assert client.for_turn("s", ListRecorder()).calls_made == 0


def test_an_unconfigured_provider_in_a_route_is_simply_absent() -> None:
    only_groq = route_settings(groq_spec(), routes={"investigate": ("groq", "gemini"), "respond": ("groq", "gemini")})
    assert type(build_llm_client(only_groq, TOOL_SPECS)) is LlmClient
    gemini_only = route_settings(gemini_spec(), routes={"investigate": ("gemini",), "respond": ("gemini",)})
    client = build_llm_client(gemini_only, TOOL_SPECS, now=lambda: NOW)
    assert type(client) is LlmClient and isinstance(client._model, OpenAICompatChat)  # type: ignore[union-attr]
    assert client.settings.model == "gemini-model"


def test_a_provider_that_no_route_uses_does_not_make_the_client_routed() -> None:
    both = route_settings(
        groq_spec(), gemini_spec(), routes={"investigate": ("groq",), "respond": ("groq",)}
    )
    assert type(build_llm_client(both, TOOL_SPECS)) is LlmClient


def test_no_provider_at_all_raises_without_a_value() -> None:
    with pytest.raises(RuntimeError, match="GROQ_API_KEY") as info:
        build_llm_client(route_settings(), TOOL_SPECS)
    assert KEY not in str(info.value)


def test_a_routed_client_built_from_settings_falls_back() -> None:
    clock, log = Clock(), []
    scripts = {"groq": [http_error(429)], "gemini": [ok("from gemini")]}
    client = build_llm_client(
        route_settings(groq_spec(), gemini_spec()),
        TOOL_SPECS,
        make_model=fakes(clock, log, scripts),
        clock=clock,
        sleep=clock.sleep,
        jitter=lambda: 0.0,
        now=lambda: NOW,
    )
    recorder = ListRecorder()
    assert client.for_turn("s", recorder).call(MESSAGES, node="respond", with_tools=False).content == "from gemini"
    assert log == [("groq", False), ("gemini", False)]
    assert [r.provider for r in recorder.llm_records] == ["groq", "gemini"]
