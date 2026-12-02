"""Routing building blocks: when to fall back to another provider, and the circuit breaker.

M7-0 task 1 only. The adapter and the router itself come later. Nothing here makes a request,
and nothing here can authorise an action: it only decides which provider to try next.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from services.agent.llm.groq_client import LlmError
from services.agent.tools.results import FallbackReason, LlmStatus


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
