"""Unit tests for the LLM settings and wrapper. A fake model, fake clock and fake sleep:

no real Groq call, no real waiting, no .env.
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from services.agent import settings as settings_module
from services.agent.llm.groq_client import (
    LlmClient,
    LlmError,
    RateLimiter,
    build_groq_client,
    tool_schemas,
)
from services.agent.settings import DEFAULT_REQUESTS_PER_MINUTE, LlmSettings, load_llm_settings
from services.agent.tools.read_tools import TOOL_SPECS
from services.agent.tools.results import ListRecorder, LlmCallRecord, LlmStatus, ToolStatus

API_KEY = "sk-test-key-123"
LEAK = "provider-secret-text https://api.groq.example/v1 sk-LEAK"
NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)
MESSAGES = [HumanMessage(content="hello")]


# ---------- fakes ----------


class FakeClock:
    """A clock that only moves when the fake sleep is called (or advance())."""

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


class APITimeoutError(Exception):
    """Same class name as the Groq SDK's timeout error."""


class APIConnectionError(Exception):
    """Same class name as the Groq SDK's connection error."""


def http_error(status: int, retry_after: float | None = None) -> Exception:
    """A fake provider error with a status code, a Retry-After header and leaky text."""
    error = Exception(LEAK)
    headers = {} if retry_after is None else {"retry-after": str(retry_after)}
    error.status_code = status  # type: ignore[attr-defined]
    error.response = SimpleNamespace(status_code=status, headers=headers)  # type: ignore[attr-defined]
    return error


class FakeModel:
    """Plays a script of answers (AIMessage or an Exception to raise), one per request."""

    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.requests: list[bool] = []  # for each request: were tools bound?
        self.efforts: list[str | None] = []  # for each request: the per-request effort override
        self.bound_tools: Any = None

    def _next(self, tools_bound: bool, effort: str | None = None) -> Any:
        self.requests.append(tools_bound)
        self.efforts.append(effort)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def invoke(self, messages: list[Any]) -> Any:
        return self._next(False)

    def bind(self, **kwargs: Any) -> Any:
        parent = self

        class Plain:
            def invoke(self, messages: list[Any]) -> Any:
                return parent._next(False, kwargs.get("reasoning_effort"))

        return Plain()

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        if self.bound_tools is None:
            self.bound_tools = tools
        parent = self

        class Bound:
            def invoke(self, messages: list[Any]) -> Any:
                return parent._next(True, kwargs.get("reasoning_effort"))

        return Bound()


def make(script: list[Any], **overrides: Any) -> SimpleNamespace:
    """A client around a FakeModel with fake time and no jitter."""
    clock = FakeClock()
    values: dict[str, Any] = {"model": "test-model", "api_key": API_KEY}
    values.update(overrides)
    settings = LlmSettings(**values)
    model = FakeModel(script)
    client = LlmClient(
        model,
        settings,
        TOOL_SPECS,
        clock=clock,
        sleep=clock.sleep,
        jitter=lambda: 0.0,
        now=lambda: NOW,
    )
    recorder = ListRecorder()
    return SimpleNamespace(
        client=client,
        model=model,
        clock=clock,
        recorder=recorder,
        turn=client.for_turn("sess-1", recorder),
    )


def ok(text: str = "hi") -> AIMessage:
    return AIMessage(content=text)


# ---------- settings ----------


def test_llm_settings_defaults_and_hidden_key() -> None:
    settings = LlmSettings(model="m", api_key=API_KEY)
    assert settings.requests_per_minute == DEFAULT_REQUESTS_PER_MINUTE == 20
    assert settings.max_llm_calls == 8
    assert settings.max_tool_steps == 6
    assert settings.turn_deadline_s > 0
    assert API_KEY not in repr(settings) and API_KEY not in str(settings)


@pytest.mark.parametrize(
    "bad",
    [
        {"requests_per_minute": 0},
        {"max_llm_calls": 0},
        {"max_tool_steps": 0},
        {"turn_deadline_s": 0},
        {"max_retries": -1},
        {"model": ""},
    ],
)
def test_llm_settings_reject_bad_values(bad: dict[str, Any]) -> None:
    values: dict[str, Any] = {"model": "m", "api_key": API_KEY, **bad}
    with pytest.raises(ValueError):
        LlmSettings(**values)


class TestLoadLlmSettings:
    @pytest.fixture(autouse=True)
    def _no_dotenv(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings_module, "load_dotenv", lambda *a, **k: False)
        for name in ("GROQ_API_KEY", "GROQ_MODEL", "GROQ_REQUESTS_PER_MINUTE"):
            monkeypatch.delenv(name, raising=False)

    def test_reads_model_key_and_default_rpm(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GROQ_API_KEY", API_KEY)
        monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
        settings = load_llm_settings()
        assert settings.model == "openai/gpt-oss-20b"
        assert settings.requests_per_minute == 20
        assert settings.api_key == API_KEY

    def test_rpm_can_be_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GROQ_API_KEY", API_KEY)
        monkeypatch.setenv("GROQ_MODEL", "m")
        monkeypatch.setenv("GROQ_REQUESTS_PER_MINUTE", "30")
        assert load_llm_settings().requests_per_minute == 30

    def test_missing_key_raises_without_values(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GROQ_MODEL", "m")
        with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
            load_llm_settings()

    def test_missing_model_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GROQ_API_KEY", API_KEY)
        with pytest.raises(RuntimeError, match="GROQ_MODEL") as info:
            load_llm_settings()
        assert API_KEY not in str(info.value)

    @pytest.mark.parametrize("bad", ["abc", "0", "-5", "2.5"])
    def test_bad_rpm_raises_without_echoing_it(
        self, monkeypatch: pytest.MonkeyPatch, bad: str
    ) -> None:
        monkeypatch.setenv("GROQ_API_KEY", API_KEY)
        monkeypatch.setenv("GROQ_MODEL", "m")
        monkeypatch.setenv("GROQ_REQUESTS_PER_MINUTE", bad)
        with pytest.raises(RuntimeError) as info:
            load_llm_settings()
        assert bad not in str(info.value)


# ---------- rate limiter ----------


def test_limiter_allows_the_limit_then_waits_for_the_window() -> None:
    clock = FakeClock()
    limiter = RateLimiter(2, clock, clock.sleep)
    limiter.acquire(100)
    clock.advance(10)
    limiter.acquire(100)
    assert clock.sleeps == []
    limiter.acquire(100)  # window full: waits until the first request is 60 s old
    assert clock.sleeps == [50.0]


def test_limiter_window_slides() -> None:
    clock = FakeClock()
    limiter = RateLimiter(1, clock, clock.sleep)
    limiter.acquire(100)
    clock.advance(61)
    limiter.acquire(100)
    assert clock.sleeps == []


def test_limiter_refuses_a_wait_longer_than_allowed() -> None:
    clock = FakeClock()
    limiter = RateLimiter(1, clock, clock.sleep)
    limiter.acquire(100)
    with pytest.raises(LlmError) as info:
        limiter.acquire(5)
    assert info.value.status == LlmStatus.RATE_LIMITED
    assert clock.sleeps == []


def test_client_rate_limits_across_turns() -> None:
    env = make([ok(), ok()], requests_per_minute=1)
    env.turn.call(MESSAGES, node="investigate")
    other_turn = env.client.for_turn("sess-2", env.recorder)
    other_turn.call(MESSAGES, node="investigate")
    assert env.clock.sleeps == [60.0]


# ---------- normal calls ----------


def test_success_returns_message_and_records_tokens() -> None:
    reply = AIMessage(
        content="hi", usage_metadata={"input_tokens": 10, "output_tokens": 3, "total_tokens": 13}
    )
    env = make([reply])
    assert env.turn.call(MESSAGES, node="investigate") is reply
    (record,) = env.recorder.llm_records
    assert record.status == LlmStatus.OK and record.internal_reason is None
    assert record.node == "investigate" and record.model == "test-model"
    assert (record.input_tokens, record.output_tokens) == (10, 3)
    assert record.attempts == 1 and record.session_id == "sess-1" and record.started_at == NOW


def test_tools_are_bound_by_default_and_not_for_the_final_answer() -> None:
    env = make([ok(), ok()])
    env.turn.call(MESSAGES, node="investigate")
    env.turn.call(MESSAGES, node="respond", with_tools=False)
    assert env.model.requests == [True, False]
    assert env.model.bound_tools == tool_schemas(TOOL_SPECS)


def test_tool_schemas_have_names_and_no_customer_id() -> None:
    schemas = tool_schemas(TOOL_SPECS)
    assert [s["function"]["name"] for s in schemas] == [name for name, _d, _m in TOOL_SPECS]
    assert all(s["type"] == "function" for s in schemas)
    assert "customer_id" not in str(schemas)


# ---------- retries ----------


def test_retry_after_header_is_honoured() -> None:
    env = make([http_error(429, retry_after=2), ok()])
    env.turn.call(MESSAGES, node="investigate")
    assert env.clock.sleeps == [2.0]
    (record,) = env.recorder.llm_records
    assert record.status == LlmStatus.OK and record.attempts == 2
    assert record.latency_ms == 2000


def test_backoff_doubles_without_retry_after() -> None:
    env = make([http_error(429), http_error(429), ok()])
    env.turn.call(MESSAGES, node="investigate")
    assert env.clock.sleeps == [1.0, 2.0]
    assert env.recorder.llm_records[0].attempts == 3


def test_retry_on_5xx_then_success() -> None:
    env = make([http_error(503), ok()])
    env.turn.call(MESSAGES, node="investigate")
    assert env.clock.sleeps == [1.0]


@pytest.mark.parametrize("error_class", [APITimeoutError, APIConnectionError, TimeoutError])
def test_retry_on_timeout_and_connection_errors(error_class: type[Exception]) -> None:
    env = make([error_class(LEAK), ok()])
    env.turn.call(MESSAGES, node="investigate")
    assert env.clock.sleeps == [1.0]


def test_retries_run_out_with_rate_limited() -> None:
    env = make([http_error(429)] * 3)
    with pytest.raises(LlmError) as info:
        env.turn.call(MESSAGES, node="investigate")
    assert info.value.status == LlmStatus.RATE_LIMITED
    assert info.value.attempts == 3
    assert len(env.model.requests) == 3
    assert env.clock.sleeps == [1.0, 2.0]
    (record,) = env.recorder.llm_records
    assert record.status == LlmStatus.RATE_LIMITED and record.internal_reason == "http_429"


def test_5xx_that_never_clears_is_unavailable() -> None:
    env = make([http_error(500)] * 3)
    with pytest.raises(LlmError) as info:
        env.turn.call(MESSAGES, node="investigate")
    assert info.value.status == LlmStatus.UNAVAILABLE


@pytest.mark.parametrize(
    ("code", "status"),
    [
        (400, LlmStatus.BAD_REQUEST),
        (413, LlmStatus.BAD_REQUEST),
        (422, LlmStatus.BAD_REQUEST),
        (401, LlmStatus.MISCONFIGURED),
        (403, LlmStatus.MISCONFIGURED),
        (404, LlmStatus.MISCONFIGURED),
    ],
)
def test_client_errors_are_not_retried(code: int, status: LlmStatus) -> None:
    env = make([http_error(code), ok()])
    with pytest.raises(LlmError) as info:
        env.turn.call(MESSAGES, node="investigate")
    assert info.value.status == status
    assert len(env.model.requests) == 1  # no retry
    assert env.clock.sleeps == []


def test_unknown_exception_is_not_retried_and_hides_its_text() -> None:
    env = make([RuntimeError(LEAK)])
    with pytest.raises(LlmError) as info:
        env.turn.call(MESSAGES, node="investigate")
    assert info.value.status == LlmStatus.UNAVAILABLE
    assert info.value.reason == "unexpected_error"
    assert len(env.model.requests) == 1


def test_retry_after_longer_than_max_wait_fails_fast() -> None:
    env = make([http_error(429, retry_after=120), ok()])
    with pytest.raises(LlmError) as info:
        env.turn.call(MESSAGES, node="investigate")
    assert info.value.status == LlmStatus.RATE_LIMITED
    assert env.clock.sleeps == []
    assert len(env.model.requests) == 1


# ---------- caps and deadline ----------


def test_call_cap_stops_the_ninth_call() -> None:
    env = make([ok()] * 8 + [ok()])
    for _ in range(8):
        env.turn.call(MESSAGES, node="investigate")
    with pytest.raises(LlmError) as info:
        env.turn.call(MESSAGES, node="investigate")
    assert info.value.status == LlmStatus.CAP_REACHED
    assert len(env.model.requests) == 8
    assert len(env.recorder.llm_records) == 8  # the refused call made no request, no record


def test_retries_count_as_one_call_for_the_cap() -> None:
    env = make([http_error(503), ok(), ok()], max_llm_calls=2)
    env.turn.call(MESSAGES, node="investigate")
    env.turn.call(MESSAGES, node="respond")
    assert env.turn.calls_made == 2


def test_deadline_already_passed_makes_no_request() -> None:
    env = make([ok()], turn_deadline_s=5)
    env.clock.advance(6)
    with pytest.raises(LlmError) as info:
        env.turn.call(MESSAGES, node="investigate")
    assert info.value.status == LlmStatus.DEADLINE
    assert env.model.requests == []


def test_retry_wait_that_would_pass_the_deadline_is_not_taken() -> None:
    env = make([http_error(429, retry_after=10), ok()], turn_deadline_s=5)
    with pytest.raises(LlmError) as info:
        env.turn.call(MESSAGES, node="investigate")
    assert info.value.status == LlmStatus.DEADLINE
    assert env.clock.sleeps == []


def test_each_turn_has_its_own_budget() -> None:
    env = make([ok()] * 4, max_llm_calls=2)
    env.turn.call(MESSAGES, node="a")
    env.turn.call(MESSAGES, node="a")
    fresh = env.client.for_turn("sess-1", env.recorder)
    fresh.call(MESSAGES, node="a")
    assert fresh.calls_made == 1


# ---------- bad answers and safety ----------


def test_non_message_answer_is_bad_response() -> None:
    env = make(["just a string"])
    with pytest.raises(LlmError) as info:
        env.turn.call(MESSAGES, node="investigate")
    assert info.value.status == LlmStatus.BAD_RESPONSE


@pytest.mark.parametrize("code", [429, 500, 400, 401])
def test_errors_and_records_never_contain_provider_text_or_key(code: int) -> None:
    env = make([http_error(code)] * 3)
    with pytest.raises(LlmError) as info:
        env.turn.call(MESSAGES, node="investigate")
    error = info.value
    for text in (str(error), repr(error), error.reason):
        for leak in ("provider-secret", "https://", "sk-LEAK", API_KEY):
            assert leak not in text
    assert error.__cause__ is None
    for record in env.recorder.llm_records:
        for leak in ("provider-secret", "https://", "sk-LEAK", API_KEY, "X-API-Key"):
            assert leak not in repr(record)


def test_one_record_per_call_including_failures() -> None:
    env = make([ok(), http_error(401), ok()])
    env.turn.call(MESSAGES, node="investigate")
    with pytest.raises(LlmError):
        env.turn.call(MESSAGES, node="investigate")
    env.turn.call(MESSAGES, node="respond", with_tools=False)
    statuses = [r.status for r in env.recorder.llm_records]
    assert statuses == [LlmStatus.OK, LlmStatus.MISCONFIGURED, LlmStatus.OK]
    assert [r.node for r in env.recorder.llm_records] == ["investigate", "investigate", "respond"]


def test_client_repr_hides_key() -> None:
    env = make([])
    assert API_KEY not in repr(env.client)


def test_build_groq_client_makes_no_request_and_hides_key() -> None:
    settings = LlmSettings(model="openai/gpt-oss-20b", api_key=API_KEY)
    client = build_groq_client(settings, TOOL_SPECS)  # builds ChatGroq; no network call
    assert API_KEY not in repr(client)


# ---------- reasoning effort, output limit, truncated replies ----------


def truncated(limit: int = 1024, finish: str = "length") -> AIMessage:
    """An empty reply: the reasoning model spent its whole output budget thinking."""
    return AIMessage(
        content="",
        response_metadata={"finish_reason": finish},
        usage_metadata={"input_tokens": 50, "output_tokens": limit, "total_tokens": 50 + limit},
    )


def test_effort_and_token_settings_defaults_and_validation() -> None:
    settings = LlmSettings(model="m", api_key=API_KEY)
    assert settings.reasoning_effort == "low"
    assert settings.max_output_tokens == 1024
    for effort in ("low", "medium", "high"):
        assert LlmSettings(model="m", api_key=API_KEY, reasoning_effort=effort).reasoning_effort == effort
    with pytest.raises(ValueError, match="reasoning_effort must be one of low, medium, high"):
        LlmSettings(model="m", api_key=API_KEY, reasoning_effort="extreme")
    with pytest.raises(ValueError, match="max_output_tokens"):
        LlmSettings(model="m", api_key=API_KEY, max_output_tokens=0)


class TestLoadEffortSettings:
    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings_module, "load_dotenv", lambda *a, **k: False)
        for name in ("GROQ_REASONING_EFFORT", "GROQ_MAX_OUTPUT_TOKENS", "GROQ_REQUESTS_PER_MINUTE"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("GROQ_API_KEY", API_KEY)
        monkeypatch.setenv("GROQ_MODEL", "m")

    def test_defaults(self) -> None:
        settings = load_llm_settings()
        assert (settings.reasoning_effort, settings.max_output_tokens) == ("low", 1024)

    def test_values_are_read(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GROQ_REASONING_EFFORT", " Medium ")
        monkeypatch.setenv("GROQ_MAX_OUTPUT_TOKENS", "2048")
        settings = load_llm_settings()
        assert (settings.reasoning_effort, settings.max_output_tokens) == ("medium", 2048)

    def test_bad_effort_gives_a_clear_error_without_echoing_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GROQ_REASONING_EFFORT", "turbo-secret")
        with pytest.raises(RuntimeError, match="GROQ_REASONING_EFFORT must be one of: low, medium, high") as info:
            load_llm_settings()
        assert "turbo-secret" not in str(info.value)

    @pytest.mark.parametrize("bad", ["abc", "0", "-1", "1.5"])
    def test_bad_max_tokens(self, monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
        monkeypatch.setenv("GROQ_MAX_OUTPUT_TOKENS", bad)
        with pytest.raises(RuntimeError, match="GROQ_MAX_OUTPUT_TOKENS") as info:
            load_llm_settings()
        assert bad not in str(info.value)


def test_truncated_then_success_retries_once_with_low_effort() -> None:
    env = make([truncated(), ok("final")], reasoning_effort="high")
    message = env.turn.call(MESSAGES, node="respond", with_tools=False)
    assert message.content == "final"
    assert env.model.requests == [False, False]
    assert env.model.efforts == [None, "low"]  # first call: the configured effort; retry: low
    (record,) = env.recorder.llm_records
    assert record.status == LlmStatus.OK
    assert record.internal_reason == "output_truncated"
    assert record.attempts == 2
    assert env.turn.calls_made == 1  # a retry is an attempt, not another LLM call
    assert env.clock.sleeps == []


def test_truncated_with_tools_bound_retries_with_tools_and_low_effort() -> None:
    env = make([truncated(), ok("final")])
    env.turn.call(MESSAGES, node="investigate")
    assert env.model.requests == [True, True]
    assert env.model.efforts == [None, "low"]


def test_token_count_at_the_limit_also_counts_as_truncated() -> None:
    env = make([truncated(limit=500, finish="stop"), ok("final")], max_output_tokens=500)
    env.turn.call(MESSAGES, node="respond", with_tools=False)
    assert env.model.efforts == [None, "low"]


def test_truncated_twice_is_a_failure_with_a_safe_message() -> None:
    env = make([truncated(), truncated()])
    with pytest.raises(LlmError) as info:
        env.turn.call(MESSAGES, node="respond", with_tools=False)
    assert info.value.status == LlmStatus.BAD_RESPONSE
    assert info.value.reason == "output_truncated"
    assert info.value.attempts == 2
    assert len(env.model.requests) == 2  # only ONE retry
    (record,) = env.recorder.llm_records
    assert record.status == LlmStatus.BAD_RESPONSE and record.internal_reason == "output_truncated"
    assert "provider" not in str(info.value)


def test_truncation_retry_does_not_use_up_network_retries() -> None:
    env = make([truncated(), http_error(503), ok("final")])
    env.turn.call(MESSAGES, node="respond", with_tools=False)
    assert env.clock.sleeps == [1.0]  # the 503 after the truncation was still retried
    assert env.recorder.llm_records[0].attempts == 3


def test_truncation_retry_respects_the_call_cap() -> None:
    env = make([truncated(), ok("one"), ok("two")], max_llm_calls=1)
    env.turn.call(MESSAGES, node="respond", with_tools=False)  # one call, two attempts
    with pytest.raises(LlmError) as info:
        env.turn.call(MESSAGES, node="respond", with_tools=False)
    assert info.value.status == LlmStatus.CAP_REACHED


def test_empty_reply_that_is_not_truncated_is_not_retried() -> None:
    quiet = AIMessage(
        content="",
        response_metadata={"finish_reason": "stop"},
        usage_metadata={"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
    )
    env = make([quiet])
    assert env.turn.call(MESSAGES, node="respond", with_tools=False) is quiet
    assert len(env.model.requests) == 1


def test_a_tool_call_reply_is_never_treated_as_truncated() -> None:
    call = AIMessage(
        content="",
        tool_calls=[{"name": "get_order", "args": {"order_id": "DM-10001"}, "id": "c1", "type": "tool_call"}],
        response_metadata={"finish_reason": "length"},
    )
    env = make([call])
    assert env.turn.call(MESSAGES, node="investigate") is call
    assert len(env.model.requests) == 1


def test_real_groq_client_gets_effort_and_limit_and_a_low_effort_copy() -> None:
    settings = LlmSettings(model="openai/gpt-oss-20b", api_key=API_KEY, reasoning_effort="medium", max_output_tokens=777)
    client = build_groq_client(settings, TOOL_SPECS)  # no request is made
    assert client._model.reasoning_effort == "medium"
    assert client._model.max_tokens == 777
    low_plain = client._runnable(with_tools=False, low_effort=True)
    low_tools = client._runnable(with_tools=True, low_effort=True)
    assert low_plain.kwargs["reasoning_effort"] == "low"
    assert low_tools.kwargs["reasoning_effort"] == "low"
    assert "tools" in low_tools.kwargs


# ---------- turn id ----------


def test_llm_records_carry_the_turn_id_including_failures() -> None:
    env = make([ok(), http_error(401), ok()])
    turn = env.client.for_turn("sess-1", env.recorder, "turn-7")
    turn.call(MESSAGES, node="investigate")
    with pytest.raises(LlmError):
        turn.call(MESSAGES, node="investigate")
    turn.call(MESSAGES, node="respond", with_tools=False)
    assert [r.turn_id for r in env.recorder.llm_records] == ["turn-7"] * 3


def test_turn_id_defaults_to_none_and_old_constructors_still_work() -> None:
    env = make([ok()])
    env.turn.call(MESSAGES, node="investigate")  # for_turn("sess-1", recorder): no turn id
    assert env.recorder.llm_records[0].turn_id is None
    record = LlmCallRecord(
        node="n",
        model="m",
        status=LlmStatus.OK,
        internal_reason=None,
        attempts=1,
        latency_ms=0,
        input_tokens=None,
        output_tokens=None,
        session_id="s",
        started_at=NOW,
    )  # no turn_id given
    assert record.turn_id is None


# ---------- recorder compatibility ----------


def test_list_recorder_keeps_tool_and_llm_records_apart() -> None:
    recorder = ListRecorder()
    assert recorder.records == [] and recorder.llm_records == []
    assert ToolStatus.OK.value == "ok"  # tool record side is unchanged


# ---------- provider 400 diagnostics ----------


def bad_request(body: dict[str, Any] | None, status: int = 400) -> Exception:
    """A fake provider error with a Groq-shaped body."""
    error = http_error(status)
    error.body = body  # type: ignore[attr-defined]
    return error


GROQ_400 = {
    "error": {
        "message": "Failed to call a function. See failed_generation. key gsk_ABCDEF1234567890",
        "type": "invalid_request_error",
        "code": "tool_use_failed",
        "failed_generation": (
            '<function=propose_action>{"action_type":"REQUEST_REFUND","order_id":"DM-10001",'
            '"reason":"NOT_RECEIVED"} </function> '
        )
        * 6,
    }
}


def test_400_records_only_a_fixed_provider_code() -> None:
    run = make([bad_request(GROQ_400)])
    with pytest.raises(LlmError) as raised:
        run.turn.call(MESSAGES, node="investigate")
    record = run.recorder.llm_records[0]
    assert record.provider_code == "tool_use_failed"
    assert raised.value.detail is None  # capture is off by default
    assert not run.client.captured_400
    assert "gsk_" not in repr(record) and "failed_generation" not in repr(record)


def test_unknown_or_missing_codes_and_other_statuses() -> None:
    odd = {"error": {"code": "something_new_and_free_text", "message": "m"}}
    for body, status, expected in [(odd, 400, "other"), (None, 400, None), (GROQ_400, 429, None)]:
        run = make([bad_request(body, status)], max_retries=0)
        with pytest.raises(LlmError):
            run.turn.call(MESSAGES, node="n")
        assert run.recorder.llm_records[0].provider_code == expected


def test_capture_400_keeps_a_redacted_cut_body_in_memory_only() -> None:
    run = make([bad_request(GROQ_400)])
    run.client.capture_400 = True
    with pytest.raises(LlmError) as raised:
        run.turn.call(MESSAGES, node="investigate")
    detail = raised.value.detail
    assert detail is not None and "gsk_ABCDEF" not in detail and "[redacted]" in detail
    message_part, generation_part = detail.split("\nfailed_generation: ")
    assert len(generation_part) == 400
    assert '{"action_type":"REQUEST_REFUND","order_id":"DM-10001","reason":"NOT_RECEIVED"}' in generation_part
    assert run.client.captured_400[0] == ("sess-1", "investigate", detail)
    assert detail not in repr(run.recorder.llm_records[0])
    assert detail not in str(raised.value)


def test_redaction_hides_keys_and_long_runs_but_keeps_json_and_cuts_after_redacting() -> None:
    from services.agent.llm.groq_client import provider_detail

    json_part = '{"action_type":"REQUEST_REFUND","order_id":"DM-10001","reason":"NOT_RECEIVED"}'
    run_40 = "Q9" * 20  # a 40-character alphanumeric run
    filler = (json_part + " " + "a " * 200)[:389] + " "  # 390 characters, the last one a space
    body = {
        "error": {
            "message": f"key gsk_SECRET123 and Bearer abc.def-123 and sk-live_999 and AIzaSyABC_def {run_40}",
            "failed_generation": filler + run_40 + " tail",
        }
    }
    detail = provider_detail(bad_request(body))
    assert detail is not None
    message_part, generation_part = detail.split("\nfailed_generation: ")
    for secret in ("gsk_SECRET123", "abc.def-123", "sk-live_999", "AIzaSyABC_def", run_40):
        assert secret not in message_part
    assert message_part.count("[redacted]") == 5
    assert json_part in generation_part  # the JSON stays readable
    assert len(generation_part) == 400
    # redact first, then cut: the 40-character run became "[redacted]" (10 chars) at positions 390-399
    assert generation_part.endswith(" [redacted]") and "Q9" not in generation_part
