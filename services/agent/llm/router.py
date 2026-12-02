"""Model routing: which provider answers, and when to fall back to another one.

Building blocks: decide_fallback (the decision table) and CircuitBreaker. On top of them:
RoutedLlmClient / RoutedLlmTurn (same public surface as LlmClient / LlmTurn, so the graph needs
no change) and build_llm_client. Each provider attempt runs through the existing
LlmClient._invoke (retries, truncated-retry, error classification).

Nothing here can authorise an action: it only decides which provider answers. The same messages
and the same tools go to every provider, and a fallback never changes what the model may do.

PRIVACY: free-tier providers may log prompts (unpaid Gemini usage may be used by Google to
improve its products and be reviewed by humans). Only fictional demo data may ever be sent to
them, never real customer data.

Records hold provider and model names, indexes and fixed reasons only: no prompt or answer text,
no keys, no URLs.
"""

from __future__ import annotations

import dataclasses
import random
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

from langchain_core.messages import AIMessage, BaseMessage
from pydantic import BaseModel

from services.agent.llm.groq_client import (
    MAX_CAPTURED_400,
    ChatModel,
    LlmClient,
    LlmError,
    RateLimiter,
    _usage,
    build_groq_client,
    make_chat_groq,
)
from services.agent.llm.openai_compat import OpenAICompatChat
from services.agent.settings import (
    DEFAULT_REASONING_EFFORT,
    REASONING_EFFORTS,
    ROUTE_NODES,
    LlmSettings,
    ProviderSpec,
    RouteSettings,
)
from services.agent.tools.results import (
    FallbackReason,
    LlmCallRecord,
    LlmStatus,
    Recorder,
)

# A non-last provider may wait at most this long for its own rate limiter; a longer wait is a
# rate_limited fallback instead of a sleep (the next provider answers now).
FALLBACK_MAX_LIMITER_WAIT_S = 2.0


def decide_fallback(error: LlmError) -> FallbackReason | None:
    """Should a failed attempt move on to the next provider? Returns the reason, or None (no).

    Works on the error the wrapper already raised after that provider's own retries.
    Our own bad requests, the call cap and the deadline never fall back.
    """
    status, reason = error.status, error.reason
    if status == LlmStatus.RATE_LIMITED:
        return FallbackReason.RATE_LIMITED
    if status == LlmStatus.UNAVAILABLE:
        if reason.startswith("http_"):
            return FallbackReason.SERVER_ERROR
        if reason.startswith("network_error"):
            return FallbackReason.TIMEOUT_OR_NETWORK
        return None  # "unexpected_error": we do not know what it was
    if status == LlmStatus.BAD_REQUEST:
        return FallbackReason.TOOL_CALL_REJECTED if error.provider_code == "tool_use_failed" else None
    if status == LlmStatus.BAD_RESPONSE:
        return FallbackReason.EMPTY_OUTPUT if reason == "output_truncated" else None
    if status == LlmStatus.MISCONFIGURED:
        return FallbackReason.MISCONFIGURED
    return None  # CAP_REACHED, DEADLINE, OK


@dataclass
class _ProviderState:
    """What the breaker remembers about one provider."""

    failures: int = 0  # consecutive fallback-eligible failures
    opened_at: float | None = None  # set while the breaker is open
    probe_since: float | None = None  # set while the one half-open probe is out


class CircuitBreaker:
    """A tiny in-memory circuit breaker, one state per provider name. Thread-safe.

    After `failure_threshold` consecutive failures a provider is skipped for `cooldown_s`.
    When the cooldown ends, ONE probe call is allowed (half-open): a success closes the
    breaker, a failure opens it again for another cooldown. A probe that never reports back
    expires after one cooldown, so a provider cannot stay blocked forever.
    """

    def __init__(
        self,
        failure_threshold: int,
        cooldown_s: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1")
        if cooldown_s <= 0:
            raise ValueError("cooldown_s must be positive")
        self._threshold = failure_threshold
        self._cooldown = cooldown_s
        self._clock = clock
        self._states: dict[str, _ProviderState] = {}
        self._lock = threading.Lock()

    def _state(self, provider: str) -> _ProviderState:
        return self._states.setdefault(provider, _ProviderState())

    def is_open(self, provider: str) -> bool:
        """True while the provider is blocked. Does not start a probe."""
        with self._lock:
            state = self._state(provider)
            if state.opened_at is None:
                return False
            now = self._clock()
            if now - state.opened_at < self._cooldown:
                return True
            return state.probe_since is not None and now - state.probe_since < self._cooldown

    def allow(self, provider: str) -> bool:
        """May this provider be called now? After the cooldown the first caller becomes the probe."""
        with self._lock:
            state = self._state(provider)
            if state.opened_at is None:
                return True
            now = self._clock()
            if now - state.opened_at < self._cooldown:
                return False
            if state.probe_since is not None and now - state.probe_since < self._cooldown:
                return False  # a probe is already out
            state.probe_since = now
            return True

    def record_success(self, provider: str) -> None:
        """A good answer: close the breaker and forget past failures."""
        with self._lock:
            self._states[provider] = _ProviderState()

    def record_failure(self, provider: str, *, trip_now: bool = False) -> None:
        """A fallback-eligible failure. trip_now opens the breaker at once (a wrong key or model)."""
        with self._lock:
            state = self._state(provider)
            now = self._clock()
            if state.probe_since is not None:  # the half-open probe failed: open again
                state.opened_at, state.probe_since = now, None
                return
            state.failures += 1
            if trip_now or state.failures >= self._threshold:
                state.opened_at, state.probe_since = now, None


# ---------- candidates ----------

ToolSpecs = Sequence[tuple[str, str, type[BaseModel]]]
ModelFactory = Callable[[ProviderSpec, LlmSettings], ChatModel]


@dataclass(frozen=True)
class Candidate:
    """One provider in a route: its name, model and two ready LlmClients.

    Both clients wrap the same model object and share ONE rate limiter, so a provider has a
    single request budget however it is reached. `with_retries` keeps today's retry count (used
    when no later provider can take over); `without_retries` has max_retries=0 so a provider
    that is not the last does not sit in 429 backoff while another provider could answer now.
    """

    name: str
    model: str
    settings: LlmSettings
    with_retries: LlmClient
    without_retries: LlmClient


def make_candidate(
    name: str,
    chat: ChatModel,
    settings: LlmSettings,
    tool_specs: ToolSpecs,
    *,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    jitter: Callable[[], float],
    now: Callable[[], datetime],
) -> Candidate:
    """Wrap one chat model as a Candidate with its OWN rate limiter (never shared with another provider)."""
    limiter = RateLimiter(settings.requests_per_minute, clock, sleep)
    clients = []
    for variant in (settings, dataclasses.replace(settings, max_retries=0)):
        client = LlmClient(chat, variant, tool_specs, clock=clock, sleep=sleep, jitter=jitter, now=now)
        client._limiter = limiter  # one limiter per provider, shared by both variants
        clients.append(client)
    return Candidate(name, settings.model, settings, clients[0], clients[1])


# ---------- the routed client ----------


class RoutedLlmClient:
    """Process-wide routed client. Create ONE at startup; make a RoutedLlmTurn for every turn.

    Same public surface as LlmClient: .settings, .for_turn(), .capture_400 (and .captured_400).
    `routes` maps a graph step ("investigate", "respond") to its ordered candidates.
    """

    def __init__(
        self,
        routes: Mapping[str, Sequence[Candidate]],
        settings: LlmSettings,
        breaker: CircuitBreaker,
        *,
        max_provider_attempts: int,
        fallback_limiter_wait_s: float = FALLBACK_MAX_LIMITER_WAIT_S,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[], float] = random.random,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        """`settings` carries the per-turn caps (calls, tool steps, deadline) and the primary model."""
        if not routes or any(not candidates for candidates in routes.values()):
            raise ValueError("every route needs at least one candidate")
        if max_provider_attempts < 1:
            raise ValueError("max_provider_attempts must be at least 1")
        if now is None:
            from services.agent.clock import now as now  # lazy: that module loads .env at import
        self.settings = settings
        self.breaker = breaker
        self.max_provider_attempts = max_provider_attempts
        self.fallback_limiter_wait_s = fallback_limiter_wait_s
        self._routes = {node: tuple(candidates) for node, candidates in routes.items()}
        self._clock = clock
        self._sleep = sleep
        self._jitter = jitter
        self._now = now
        self._capture_400 = False
        # Debug only (off by default): 400 bodies kept in memory as (session, node, text).
        self.captured_400: deque[tuple[str, str, str]] = deque(maxlen=MAX_CAPTURED_400)

    def __repr__(self) -> str:
        """Provider and model names per step; never a key or a URL."""
        shown = {
            node: [f"{c.name}:{c.model}" for c in candidates] for node, candidates in self._routes.items()
        }
        return f"RoutedLlmClient(routes={shown!r})"

    @property
    def capture_400(self) -> bool:
        """Debug switch: keep redacted 400 bodies in memory (never in records)."""
        return self._capture_400

    @capture_400.setter
    def capture_400(self, value: bool) -> None:
        self._capture_400 = value
        for candidates in self._routes.values():
            for candidate in candidates:  # the inner clients are the ones that read the 400 body
                candidate.with_retries.capture_400 = value
                candidate.without_retries.capture_400 = value

    def route_for(self, node: str) -> tuple[Candidate, ...]:
        """The ordered candidates of a step. An unknown step uses the investigate route."""
        return self._routes.get(node) or self._routes.get("investigate") or next(iter(self._routes.values()))

    def for_turn(self, session_id: str, recorder: Recorder, turn_id: str | None = None) -> RoutedLlmTurn:
        """Start the budgets (call cap, attempt budget, deadline) for one customer turn."""
        return RoutedLlmTurn(self, session_id, recorder, turn_id)


class RoutedLlmTurn:
    """The LLM budget of ONE customer turn, with routing: same .call() and .calls_made as LlmTurn.

    calls_made counts LOGICAL calls (toward MAX_LLM_CALLS); a fallback is not another logical call.
    provider_attempts counts every provider tried (toward the attempt budget).
    """

    def __init__(
        self, client: RoutedLlmClient, session_id: str, recorder: Recorder, turn_id: str | None = None
    ) -> None:
        self._client = client
        self._session_id = session_id
        self._turn_id = turn_id
        self._recorder = recorder
        self._deadline_at = client._clock() + client.settings.turn_deadline_s
        self.calls_made = 0
        self.provider_attempts = 0
        self.fallbacks = 0  # attempts made after an earlier provider failed in the same call
        self.final_provider: str | None = None  # provider of the last attempt (fixed name)
        self.final_model: str | None = None  # model of the last attempt

    def call(
        self, messages: list[BaseMessage], *, node: str, with_tools: bool = True
    ) -> AIMessage:
        """Make one logical LLM call, trying providers in route order. Raises LlmError on failure.

        Each provider is tried at most once. A refusal by the cap, the attempt budget or the
        deadline makes no request for that step. One record is written per provider attempt.
        """
        client = self._client
        if self.calls_made >= client.settings.max_llm_calls:
            raise LlmError(LlmStatus.CAP_REACHED, "llm_call_cap")
        self._check_room()
        self.calls_made += 1

        route = client.route_for(node)
        # If every provider is blocked we still try each once, in order, rather than refuse.
        ignore_breaker = all(client.breaker.is_open(c.name) for c in route)
        route_index = 0  # 0 = the first provider tried for this logical call
        last_error: LlmError | None = None
        for position, candidate in enumerate(route):
            if last_error is not None:
                self._check_room()  # a deadline or the attempt budget may have ended the call
            if not ignore_breaker and not client.breaker.allow(candidate.name):
                continue  # skipped: no request, no record
            later = route[position + 1 :]
            has_next = (
                bool(later)
                if ignore_breaker
                else any(not client.breaker.is_open(c.name) for c in later)
            )
            error, message = self._attempt(candidate, messages, node, with_tools, route_index, has_next)
            if error is None:
                assert message is not None
                return message
            last_error = error
            reason = decide_fallback(error)
            if reason is None:
                raise error  # our own bad request, or a cap or deadline: the same error as today
            route_index += 1
        if last_error is None:  # only possible if another thread took every half-open probe
            raise LlmError(LlmStatus.UNAVAILABLE, "no_provider_available")
        raise last_error

    # ---------- helpers ----------

    def _check_room(self) -> None:
        """Refuse to start another attempt when the deadline passed or the attempt budget is used."""
        client = self._client
        if client._clock() >= self._deadline_at:
            raise LlmError(LlmStatus.DEADLINE, "deadline")
        if self.provider_attempts >= client.max_provider_attempts:
            raise LlmError(LlmStatus.CAP_REACHED, "provider_attempt_cap")

    def _attempt(
        self,
        candidate: Candidate,
        messages: list[BaseMessage],
        node: str,
        with_tools: bool,
        route_index: int,
        has_next: bool,
    ) -> tuple[LlmError | None, AIMessage | None]:
        """One provider attempt: run it, write its record, update the breaker."""
        client = self._client
        # A provider with a successor waits at most FALLBACK_MAX_LIMITER_WAIT_S for its limiter
        # and does not retry; the last provider gets the whole remaining turn and today's retries.
        inner = candidate.without_retries if has_next else candidate.with_retries
        deadline_at = self._deadline_at
        if has_next:
            deadline_at = min(deadline_at, client._clock() + client.fallback_limiter_wait_s)

        self.provider_attempts += 1
        if route_index > 0:
            self.fallbacks += 1
        self.final_provider, self.final_model = candidate.name, candidate.model
        started_at = client._now()
        started = client._clock()
        message: AIMessage | None = None
        failure: LlmError | None = None
        note: str | None = None
        attempts = 0
        try:
            message, attempts, note = inner._invoke(messages, with_tools, deadline_at)
        except LlmError as error:
            failure, attempts = error, error.attempts

        reason = decide_fallback(failure) if failure is not None else None
        tokens_in, tokens_out = _usage(message) if message is not None else (None, None)
        self._recorder.record_llm(
            LlmCallRecord(
                node=node,
                model=candidate.model,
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
                provider=candidate.name,
                route_index=route_index,
                fallback_reason=reason,  # set when the failure was fallback-eligible
            )
        )
        self._update_breaker(candidate.name, failure, reason)
        if failure is not None and failure.detail and client.capture_400:
            client.captured_400.append((self._session_id, node, failure.detail))
        return failure, message

    def _update_breaker(
        self, name: str, failure: LlmError | None, reason: FallbackReason | None
    ) -> None:
        """A good answer closes the breaker; an eligible failure counts (a wrong key or model at once)."""
        breaker = self._client.breaker
        if failure is None:
            breaker.record_success(name)
        elif reason is not None:
            breaker.record_failure(name, trip_now=reason == FallbackReason.MISCONFIGURED)
        elif failure.status == LlmStatus.BAD_REQUEST:
            breaker.record_success(name)  # it answered; the request was ours to blame


# ---------- building the client ----------


def _llm_settings(spec: ProviderSpec) -> LlmSettings:
    """The LlmSettings for one provider (the same values load_llm_settings builds for Groq)."""
    effort = spec.reasoning_effort if spec.reasoning_effort in REASONING_EFFORTS else DEFAULT_REASONING_EFFORT
    return LlmSettings(
        model=spec.model,
        api_key=spec.api_key,
        requests_per_minute=spec.requests_per_minute,
        reasoning_effort=effort,  # only ChatGroq reads this field
        max_output_tokens=spec.max_output_tokens,
    )


def default_model_factory(spec: ProviderSpec, settings: LlmSettings) -> ChatModel:
    """Groq keeps ChatGroq; every other provider uses the generic OpenAI-compatible adapter."""
    if spec.name == "groq":
        return make_chat_groq(settings)
    return OpenAICompatChat(
        spec, timeout_s=settings.request_timeout_s, max_output_tokens=settings.max_output_tokens
    )


def build_llm_client(
    route_settings: RouteSettings,
    tool_specs: ToolSpecs,
    *,
    make_model: ModelFactory | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    jitter: Callable[[], float] = random.random,
    now: Callable[[], datetime] | None = None,
) -> LlmClient | RoutedLlmClient:
    """Build the LLM client for the configured routes. Makes no request.

    Exactly one provider in use: returns a plain LlmClient (for Groq exactly what
    build_groq_client gives today). Two or more: a RoutedLlmClient. A provider that is not
    configured (no key or no model) is simply absent. With no provider at all this raises
    RuntimeError (naming the setting, never a value).
    """
    specs = {spec.name: spec for spec in route_settings.providers}
    route_names = {
        node: [name for name in route_settings.routes.get(node, ()) if name in specs]
        for node in ROUTE_NODES
    }
    used = list(dict.fromkeys(name for node in ROUTE_NODES for name in route_names[node]))
    if not used:
        raise RuntimeError(
            "No language model provider is configured: set GROQ_API_KEY and GROQ_MODEL "
            "(see .env.example)."
        )
    factory = make_model or default_model_factory

    if len(used) == 1:
        spec = specs[used[0]]
        settings = _llm_settings(spec)
        if spec.name == "groq" and make_model is None:
            return build_groq_client(settings, tool_specs)
        return LlmClient(
            factory(spec, settings), settings, tool_specs, clock=clock, sleep=sleep, jitter=jitter, now=now
        )

    if now is None:
        from services.agent.clock import now as now  # lazy: that module loads .env at import
    candidates: dict[str, Candidate] = {}
    for name in used:
        spec = specs[name]
        settings = _llm_settings(spec)
        candidates[name] = make_candidate(
            name, factory(spec, settings), settings, tool_specs, clock=clock, sleep=sleep, jitter=jitter, now=now
        )
    return RoutedLlmClient(
        {node: [candidates[name] for name in names] for node, names in route_names.items() if names},
        candidates[used[0]].settings,
        CircuitBreaker(route_settings.breaker_failures, route_settings.breaker_cooldown_s, clock),
        max_provider_attempts=route_settings.max_provider_attempts,
        clock=clock,
        sleep=sleep,
        jitter=jitter,
        now=now,
    )
