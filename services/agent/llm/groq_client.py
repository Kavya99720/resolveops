"""The LLM wrapper: one safe way to call the chat model.

It adds, around any chat model: a rate limiter, retries with backoff (honouring
Retry-After), a per-turn cap on LLM calls, a per-turn time budget, and safe error
mapping. langchain-groq is only used to make the connection (see build_groq_client);
everything else works with any object that fits the ChatModel protocol, so tests
use a fake and never call Groq.

Errors raised here carry a fixed message and a fixed internal reason. They never
contain the provider's error text, a URL, a header or the API key.
"""

from __future__ import annotations

import random
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any, Protocol

from langchain_core.messages import AIMessage, BaseMessage
from pydantic import BaseModel

from services.agent.settings import LlmSettings
from services.agent.tools.results import LlmCallRecord, LlmStatus, Recorder

RATE_WINDOW_S = 60.0
DETAIL_MAX_CHARS = 400
MAX_CAPTURED_400 = 50

# The only provider error codes/types that may be written to a record. Anything else is "other".
PROVIDER_CODES = frozenset(
    {
        "tool_use_failed",
        "json_validate_failed",
        "invalid_request_error",
        "context_length_exceeded",
        "model_not_found",
        "model_decommissioned",
        "invalid_api_key",
        "rate_limit_exceeded",
    }
)
# Known key prefixes, then any bare run of 32+ of [A-Za-z0-9_-]. Quotes, braces, colons, commas and
# spaces end a run, so a compact JSON tool call stays readable.
_KEY_LIKE = re.compile(
    r"Bearer\s+[A-Za-z0-9._~+/=-]+|gsk_[A-Za-z0-9]+|sk-[A-Za-z0-9_-]+|AIza[A-Za-z0-9_-]+|[A-Za-z0-9_-]{32,}"
)

_SAFE_MESSAGES: dict[LlmStatus, str] = {
    LlmStatus.RATE_LIMITED: "The language model is busy (rate limited).",
    LlmStatus.UNAVAILABLE: "The language model is not responding.",
    LlmStatus.MISCONFIGURED: "The language model is not set up correctly.",
    LlmStatus.BAD_REQUEST: "The language model rejected the request.",
    LlmStatus.BAD_RESPONSE: "The language model gave an unusable answer.",
    LlmStatus.CAP_REACHED: "The limit of language model calls for this turn was reached.",
    LlmStatus.DEADLINE: "The time limit for this turn was reached.",
}


class LlmError(Exception):
    """A failed LLM call. The text is fixed and safe; `reason` is for records only."""

    def __init__(
        self,
        status: LlmStatus,
        reason: str,
        attempts: int = 0,
        provider_code: str | None = None,
        detail: str | None = None,
    ) -> None:
        super().__init__(_SAFE_MESSAGES[status])
        self.status = status
        self.reason = reason
        self.attempts = attempts
        self.provider_code = provider_code  # fixed vocabulary; goes into the record
        self.detail = detail  # redacted, truncated 400 body; in memory only, never recorded


class Runnable(Protocol):
    """The one thing we need from a chat model."""

    def invoke(self, messages: list[BaseMessage]) -> Any:
        """Send messages, return the model's AIMessage."""
        ...


class ChatModel(Protocol):
    """A chat model that can also give a copy with tools bound (ChatGroq fits this)."""

    def invoke(self, messages: list[BaseMessage]) -> Any:
        """Send messages, return the model's AIMessage."""
        ...

    def bind_tools(self, tools: Sequence[dict[str, Any]], **kwargs: Any) -> Runnable:
        """Return a model that may answer with tool calls (kwargs are passed to each request)."""
        ...

    def bind(self, **kwargs: Any) -> Runnable:
        """Return the model with extra request parameters, such as reasoning_effort."""
        ...


def tool_schemas(specs: Sequence[tuple[str, str, type[BaseModel]]]) -> list[dict[str, Any]]:
    """Turn TOOL_SPECS (name, description, args model) into OpenAI-style tool schemas."""
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": model.model_json_schema(),
            },
        }
        for name, description, model in specs
    ]


# ---------- rate limiter ----------


class RateLimiter:
    """Sliding-window limiter: at most `limit` requests in any 60 seconds.

    Shared by every turn of the process. The clock and sleep are injected so tests
    do not really wait.
    """

    def __init__(
        self,
        limit: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        self._limit = limit
        self._clock = clock
        self._sleep = sleep
        self._stamps: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self, max_wait_s: float) -> None:
        """Take one request slot, waiting if the window is full.

        Raises LlmError(RATE_LIMITED) if the wait would be longer than max_wait_s
        (nothing is waited in that case).
        """
        while True:
            with self._lock:
                now = self._clock()
                while self._stamps and now - self._stamps[0] >= RATE_WINDOW_S:
                    self._stamps.popleft()
                if len(self._stamps) < self._limit:
                    self._stamps.append(now)
                    return
                wait = self._stamps[0] + RATE_WINDOW_S - now
            if wait > max_wait_s:
                raise LlmError(LlmStatus.RATE_LIMITED, "limiter_wait_too_long")
            self._sleep(wait)


# ---------- error classification ----------


def _status_code(exc: BaseException) -> int | None:
    """The HTTP status of a provider error, found without importing the provider."""
    code = getattr(exc, "status_code", None)
    if code is None:
        code = getattr(getattr(exc, "response", None), "status_code", None)
    return code if isinstance(code, int) and not isinstance(code, bool) else None


def _retry_after_s(exc: BaseException) -> float | None:
    """Seconds from a Retry-After header (numbers only), or None."""
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is None:
        return None
    try:
        raw = headers.get("retry-after")
        value = float(raw) if raw is not None else None
    except (TypeError, ValueError, AttributeError):
        return None
    return value if value is not None and value >= 0 else None


def _is_network_error(exc: BaseException) -> bool:
    """Timeouts and connection errors (checked by class name so no provider import is needed)."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    names = {cls.__name__ for cls in type(exc).__mro__}
    return bool(names & {"APITimeoutError", "APIConnectionError", "TransportError", "TimeoutException"})


def classify_error(exc: BaseException) -> tuple[LlmStatus, str, bool]:
    """Return (status, internal reason, retryable) for a provider exception."""
    code = _status_code(exc)
    if code is not None:
        if code == 429:
            return LlmStatus.RATE_LIMITED, "http_429", True
        if code >= 500:
            return LlmStatus.UNAVAILABLE, f"http_{code}", True
        if code in (401, 403, 404):
            return LlmStatus.MISCONFIGURED, f"http_{code}", False
        return LlmStatus.BAD_REQUEST, f"http_{code}", False
    if _is_network_error(exc):
        return LlmStatus.UNAVAILABLE, "network_error", True
    return LlmStatus.UNAVAILABLE, "unexpected_error", False


def _error_body(exc: BaseException) -> dict[str, Any]:
    """The provider's error object ({"message", "type", "code", "failed_generation"}) or {}."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        inner = body.get("error", body)
        if isinstance(inner, dict):
            return inner
    return {}


def provider_code(exc: BaseException) -> str | None:
    """A fixed-vocabulary code for a provider error: the body's code or type if allowed, else "other"."""
    body = _error_body(exc)
    values = [body.get("code"), body.get("type")]
    for value in values:
        if isinstance(value, str) and value in PROVIDER_CODES:
            return value
    return "other" if any(isinstance(v, str) and v for v in values) else None


def _safe_part(value: Any) -> str:
    """Redact key-like strings, then cut to DETAIL_MAX_CHARS (in this order, so no key survives a cut)."""
    text = value if isinstance(value, str) else ""
    return _KEY_LIKE.sub("[redacted]", text)[:DETAIL_MAX_CHARS]


def provider_detail(exc: BaseException) -> str | None:
    """Message and failed_generation of a provider error, redacted and cut. For --show-400 only."""
    body = _error_body(exc)
    parts = [
        f"{name}: {_safe_part(body.get(name))}"
        for name in ("message", "failed_generation")
        if isinstance(body.get(name), str) and body.get(name)
    ]
    return "\n".join(parts) or None


def _usage(message: AIMessage) -> tuple[int | None, int | None]:
    """Token counts from a message, when the provider reported them."""
    usage = getattr(message, "usage_metadata", None) or {}
    tokens_in, tokens_out = usage.get("input_tokens"), usage.get("output_tokens")
    return (
        tokens_in if isinstance(tokens_in, int) else None,
        tokens_out if isinstance(tokens_out, int) else None,
    )


def _has_text(message: AIMessage) -> bool:
    """True if the reply has any visible text."""
    content = message.content
    if isinstance(content, str):
        return bool(content.strip())
    return any(
        (isinstance(block, str) and block.strip())
        or (isinstance(block, dict) and block.get("type") == "text" and str(block.get("text", "")).strip())
        for block in content
    )


def is_truncated(message: AIMessage, max_output_tokens: int) -> bool:
    """True if the reply is empty because the output budget ran out.

    Reasoning models spend output tokens on thinking first. An empty reply with no
    tool calls is "truncated" when the provider says finish_reason is "length" or the
    output token count reached the limit.
    """
    if _has_text(message) or message.tool_calls:
        return False
    finish_reason = (getattr(message, "response_metadata", None) or {}).get("finish_reason")
    _tokens_in, tokens_out = _usage(message)
    return finish_reason == "length" or (tokens_out is not None and tokens_out >= max_output_tokens)


# ---------- the client ----------


class LlmClient:
    """Process-wide LLM client. Create ONE at startup; make an LlmTurn for every turn."""

    def __init__(
        self,
        model: ChatModel,
        settings: LlmSettings,
        tool_specs: Sequence[tuple[str, str, type[BaseModel]]],
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[], float] = random.random,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        """Bind the tools once. Tests pass a fake model, fake clock/sleep and jitter."""
        if now is None:
            from services.agent.clock import now as now  # lazy: that module loads .env at import

        self.settings = settings
        self._model = model
        self._schemas = tool_schemas(tool_specs)
        self._plain: Runnable = model
        self._with_tools: Runnable = model.bind_tools(self._schemas)
        self._low_effort: dict[bool, Runnable] = {}  # built the first time a retry needs it
        self._clock = clock
        self._sleep = sleep
        self._jitter = jitter
        self._now = now
        self._limiter = RateLimiter(settings.requests_per_minute, clock, sleep)
        # Debug only (off by default): when on, 400 bodies are kept in memory as (session, node, text).
        self.capture_400 = False
        self.captured_400: deque[tuple[str, str, str]] = deque(maxlen=MAX_CAPTURED_400)

    def __repr__(self) -> str:
        """Show the model name only; never the key."""
        return f"LlmClient(model={self.settings.model!r})"

    def for_turn(self, session_id: str, recorder: Recorder, turn_id: str | None = None) -> LlmTurn:
        """Start the call budget (call cap and deadline) for one customer turn."""
        return LlmTurn(self, session_id, recorder, turn_id)

    def _runnable(self, with_tools: bool, low_effort: bool) -> Runnable:
        """The model to call. The low-effort copy is used once, after a truncated reply."""
        if not low_effort:
            return self._with_tools if with_tools else self._plain
        if with_tools not in self._low_effort:
            self._low_effort[with_tools] = (
                self._model.bind_tools(self._schemas, reasoning_effort="low")
                if with_tools
                else self._model.bind(reasoning_effort="low")
            )
        return self._low_effort[with_tools]

    def _invoke(
        self, messages: list[BaseMessage], with_tools: bool, deadline_at: float
    ) -> tuple[AIMessage, int, str | None]:
        """Call the model with limiter and retries.

        Returns (message, attempts, note). note is "output_truncated" when the first
        reply was empty because the output budget ran out and the single low-effort
        retry then worked. That retry is one more attempt, not another LLM call, and
        it does not use up the network retries.
        """
        cfg = self.settings
        attempts = 0
        network_retries = 0
        truncated_once = False
        while True:
            remaining = deadline_at - self._clock()
            if remaining <= 0:
                raise LlmError(LlmStatus.DEADLINE, "deadline", attempts)
            try:
                self._limiter.acquire(remaining)
            except LlmError as error:
                raise LlmError(error.status, error.reason, attempts) from None
            attempts += 1
            failure: tuple[LlmStatus, str, bool, float | None] | None = None
            code: str | None = None
            detail: str | None = None
            try:
                result = self._runnable(with_tools, truncated_once).invoke(messages)
            except Exception as exc:  # noqa: BLE001 - mapped below; its text is never kept
                status, reason, retryable = classify_error(exc)
                failure = (status, reason, retryable, _retry_after_s(exc))
                if _status_code(exc) == 400:
                    code = provider_code(exc)
                    detail = provider_detail(exc) if self.capture_400 else None
            else:
                if not isinstance(result, AIMessage):
                    raise LlmError(LlmStatus.BAD_RESPONSE, "not_a_message", attempts)
                if not is_truncated(result, cfg.max_output_tokens):
                    return result, attempts, "output_truncated" if truncated_once else None
                if truncated_once:  # still empty after the low-effort retry
                    raise LlmError(LlmStatus.BAD_RESPONSE, "output_truncated", attempts)
                truncated_once = True
                continue

            status, reason, retryable, retry_after = failure
            if not retryable or network_retries >= cfg.max_retries:
                raise LlmError(status, reason, attempts, code, detail)
            wait = self._retry_wait(network_retries, retry_after)
            if wait > cfg.retry_max_wait_s:
                raise LlmError(status, f"{reason}_wait_too_long", attempts)
            if wait >= deadline_at - self._clock():
                raise LlmError(LlmStatus.DEADLINE, "deadline", attempts)
            self._sleep(wait)
            network_retries += 1

    def _retry_wait(self, retry: int, retry_after: float | None) -> float:
        """Seconds to wait before the next try: Retry-After if given, else backoff + jitter."""
        if retry_after is not None:
            return retry_after
        base = self.settings.retry_backoff_s * (2**retry)
        return base * (1 + 0.25 * self._jitter())


class LlmTurn:
    """The LLM budget of ONE customer turn: a call cap, a deadline, and one record per call."""

    def __init__(
        self, client: LlmClient, session_id: str, recorder: Recorder, turn_id: str | None = None
    ) -> None:
        self._client = client
        self._session_id = session_id
        self._turn_id = turn_id
        self._recorder = recorder
        self._deadline_at = client._clock() + client.settings.turn_deadline_s
        self.calls_made = 0

    def call(
        self, messages: list[BaseMessage], *, node: str, with_tools: bool = True
    ) -> AIMessage:
        """Make one LLM call (retries included) and record it. Raises LlmError on failure.

        with_tools=False uses the model without tools bound (for the final answer).
        A call refused by the cap or the deadline makes no request and writes no record.
        """
        client = self._client
        if self.calls_made >= client.settings.max_llm_calls:
            raise LlmError(LlmStatus.CAP_REACHED, "llm_call_cap")
        if client._clock() >= self._deadline_at:
            raise LlmError(LlmStatus.DEADLINE, "deadline")
        self.calls_made += 1

        started_at = client._now()
        started = client._clock()
        message: AIMessage | None = None
        failure: LlmError | None = None
        note: str | None = None
        attempts = 0
        try:
            message, attempts, note = client._invoke(messages, with_tools, self._deadline_at)
        except LlmError as error:
            failure, attempts = error, error.attempts

        tokens_in, tokens_out = _usage(message) if message is not None else (None, None)
        self._recorder.record_llm(
            LlmCallRecord(
                node=node,
                model=client.settings.model,
                status=failure.status if failure else LlmStatus.OK,
                internal_reason=failure.reason if failure else note,
                attempts=attempts,
                latency_ms=int((client._clock() - started) * 1000),
                input_tokens=tokens_in,
                output_tokens=tokens_out,
                session_id=self._session_id,
                started_at=started_at,
                turn_id=self._turn_id,
                provider_code=failure.provider_code if failure else None,
            )
        )
        if failure is not None:
            if failure.detail and client.capture_400:
                client.captured_400.append((self._session_id, node, failure.detail))
            raise failure
        assert message is not None
        return message


def make_chat_groq(settings: LlmSettings) -> ChatModel:
    """Create the ChatGroq model (the only place langchain-groq is used). Makes no request.

    Temperature is 0. ChatGroq's own retries are turned off (max_retries=0) so
    ours are the only ones. reasoning_effort and max_tokens are real ChatGroq fields
    (checked in the installed langchain_groq); a retry after a truncated reply
    overrides the effort per request with .bind(reasoning_effort="low").
    """
    from langchain_groq import ChatGroq
    from pydantic import SecretStr

    return ChatGroq(  # type: ignore[return-value]
        model=settings.model,
        api_key=SecretStr(settings.api_key),
        temperature=0,
        reasoning_effort=settings.reasoning_effort,
        max_tokens=settings.max_output_tokens,
        timeout=settings.request_timeout_s,
        max_retries=0,
    )


def build_groq_client(
    settings: LlmSettings, tool_specs: Sequence[tuple[str, str, type[BaseModel]]]
) -> LlmClient:
    """Create the real client: ChatGroq inside the LlmClient wrapper.

    Call this ONCE at startup. It does not call Groq.
    """
    return LlmClient(make_chat_groq(settings), settings, tool_specs)
