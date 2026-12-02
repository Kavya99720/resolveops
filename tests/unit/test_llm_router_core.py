"""Unit tests for decide_fallback, CircuitBreaker and the new record fields. No network, fake clock."""

from __future__ import annotations

from dataclasses import fields
from datetime import UTC, datetime

import pytest

from services.agent.llm.groq_client import LlmError
from services.agent.llm.router import CircuitBreaker, decide_fallback
from services.agent.tools.results import (
    FallbackReason,
    LlmCallRecord,
    LlmStatus,
    TurnSummary,
)

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)


class Clock:
    """A clock that only moves when told."""

    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


# ---------- decide_fallback: the decision table ----------


@pytest.mark.parametrize(
    ("status", "reason", "code", "expected"),
    [
        (LlmStatus.RATE_LIMITED, "http_429", None, FallbackReason.RATE_LIMITED),
        (LlmStatus.RATE_LIMITED, "limiter_wait_too_long", None, FallbackReason.RATE_LIMITED),
        (LlmStatus.RATE_LIMITED, "http_429_wait_too_long", None, FallbackReason.RATE_LIMITED),
        (LlmStatus.UNAVAILABLE, "http_500", None, FallbackReason.SERVER_ERROR),
        (LlmStatus.UNAVAILABLE, "http_503_wait_too_long", None, FallbackReason.SERVER_ERROR),
        (LlmStatus.UNAVAILABLE, "network_error", None, FallbackReason.TIMEOUT_OR_NETWORK),
        (
            LlmStatus.UNAVAILABLE,
            "network_error_wait_too_long",
            None,
            FallbackReason.TIMEOUT_OR_NETWORK,
        ),
        (LlmStatus.BAD_REQUEST, "http_400", "tool_use_failed", FallbackReason.TOOL_CALL_REJECTED),
        (LlmStatus.BAD_RESPONSE, "output_truncated", None, FallbackReason.EMPTY_OUTPUT),
        (LlmStatus.MISCONFIGURED, "http_401", None, FallbackReason.MISCONFIGURED),
        (LlmStatus.MISCONFIGURED, "http_404", None, FallbackReason.MISCONFIGURED),
    ],
)
def test_decide_fallback_falls_back(
    status: LlmStatus, reason: str, code: str | None, expected: FallbackReason
) -> None:
    assert decide_fallback(LlmError(status, reason, 1, code)) == expected


@pytest.mark.parametrize(
    ("status", "reason", "code"),
    [
        (LlmStatus.BAD_REQUEST, "http_400", "invalid_request_error"),  # our own bad request
        (LlmStatus.BAD_REQUEST, "http_400", "context_length_exceeded"),
        (LlmStatus.BAD_REQUEST, "http_400", None),
        (LlmStatus.BAD_REQUEST, "http_422", "other"),
        (LlmStatus.BAD_RESPONSE, "not_a_message", None),
        (LlmStatus.BAD_RESPONSE, "empty_reply", None),
        (LlmStatus.UNAVAILABLE, "unexpected_error", None),
        (LlmStatus.CAP_REACHED, "llm_call_cap", None),
        (LlmStatus.DEADLINE, "deadline", None),
    ],
)
def test_decide_fallback_does_not_fall_back(
    status: LlmStatus, reason: str, code: str | None
) -> None:
    assert decide_fallback(LlmError(status, reason, 1, code)) is None


def test_fallback_reasons_are_a_fixed_vocabulary() -> None:
    assert {r.value for r in FallbackReason} == {
        "rate_limited",
        "server_error",
        "timeout_or_network",
        "tool_call_rejected",
        "empty_output",
        "misconfigured",
    }


# ---------- circuit breaker ----------


def make_breaker(threshold: int = 3, cooldown: float = 60.0) -> tuple[CircuitBreaker, Clock]:
    clock = Clock()
    return CircuitBreaker(threshold, cooldown, clock), clock


def test_breaker_starts_closed_and_opens_after_n_consecutive_failures() -> None:
    breaker, _clock = make_breaker(threshold=3)
    for _ in range(2):
        breaker.record_failure("groq")
        assert breaker.allow("groq") is True
    breaker.record_failure("groq")
    assert breaker.allow("groq") is False
    assert breaker.is_open("groq") is True


def test_a_success_resets_the_failure_count() -> None:
    breaker, _clock = make_breaker(threshold=3)
    breaker.record_failure("groq")
    breaker.record_failure("groq")
    breaker.record_success("groq")
    breaker.record_failure("groq")
    breaker.record_failure("groq")
    assert breaker.allow("groq") is True  # only 2 in a row


def test_providers_are_independent() -> None:
    breaker, _clock = make_breaker(threshold=1)
    breaker.record_failure("groq")
    assert breaker.allow("groq") is False
    assert breaker.allow("gemini") is True


def test_trip_now_opens_at_once() -> None:
    breaker, _clock = make_breaker(threshold=5)
    breaker.record_failure("gemini", trip_now=True)
    assert breaker.allow("gemini") is False


def test_open_breaker_stays_open_until_the_cooldown_ends() -> None:
    breaker, clock = make_breaker(threshold=1, cooldown=60)
    breaker.record_failure("groq")
    clock.t += 59.9
    assert breaker.allow("groq") is False
    clock.t += 0.2
    assert breaker.is_open("groq") is False  # asking does not start the probe
    assert breaker.allow("groq") is True


def test_half_open_allows_exactly_one_probe_and_success_closes_it() -> None:
    breaker, clock = make_breaker(threshold=1, cooldown=60)
    breaker.record_failure("groq")
    clock.t += 61
    assert breaker.allow("groq") is True  # the probe
    assert breaker.allow("groq") is False  # a second caller waits
    assert breaker.is_open("groq") is True
    breaker.record_success("groq")
    assert breaker.allow("groq") is True
    assert breaker.allow("groq") is True  # fully closed again


def test_half_open_failure_opens_again_for_a_full_cooldown() -> None:
    breaker, clock = make_breaker(threshold=1, cooldown=60)
    breaker.record_failure("groq")
    clock.t += 61
    assert breaker.allow("groq") is True
    breaker.record_failure("groq")  # the probe failed
    clock.t += 30
    assert breaker.allow("groq") is False  # not yet: the cooldown restarted
    clock.t += 31
    assert breaker.allow("groq") is True


def test_a_probe_that_never_reports_back_expires() -> None:
    breaker, clock = make_breaker(threshold=1, cooldown=60)
    breaker.record_failure("groq")
    clock.t += 61
    assert breaker.allow("groq") is True  # probe goes out, nobody reports
    clock.t += 61
    assert breaker.allow("groq") is True  # a new probe is allowed; the provider is not stuck


def test_breaker_rejects_bad_settings() -> None:
    with pytest.raises(ValueError):
        CircuitBreaker(0, 60)
    with pytest.raises(ValueError):
        CircuitBreaker(3, 0)


# ---------- record fields ----------


def test_llm_call_record_new_fields_default_so_old_callers_work() -> None:
    record = LlmCallRecord(
        node="investigate",
        model="m",
        status=LlmStatus.OK,
        internal_reason=None,
        attempts=1,
        latency_ms=5,
        input_tokens=1,
        output_tokens=1,
        session_id="s",
        started_at=NOW,
    )
    assert record.provider is None
    assert record.route_index == 0
    assert record.fallback_reason is None


def test_llm_call_record_carries_the_route() -> None:
    record = LlmCallRecord(
        node="respond",
        model="m",
        status=LlmStatus.RATE_LIMITED,
        internal_reason="http_429",
        attempts=1,
        latency_ms=5,
        input_tokens=None,
        output_tokens=None,
        session_id="s",
        started_at=NOW,
        provider="groq",
        route_index=0,
        fallback_reason=FallbackReason.RATE_LIMITED,
    )
    assert (record.provider, record.route_index) == ("groq", 0)
    assert record.fallback_reason == "rate_limited"


def test_records_have_no_field_for_text_keys_or_urls() -> None:
    names = {f.name for f in fields(LlmCallRecord)} | {f.name for f in fields(TurnSummary)}
    forbidden = {"prompt", "response", "text", "content", "api_key", "key", "url", "base_url", "headers"}
    assert not names & forbidden


def test_turn_summary_new_fields_default() -> None:
    summary = TurnSummary(
        turn_id="t",
        session_id="s",
        ended_reason="answered",
        llm_calls=2,
        tool_steps=1,
        tool_calls=1,
        latency_ms=10,
        started_at=NOW,
    )
    assert (summary.provider_attempts, summary.fallbacks) == (0, 0)
    assert summary.final_provider is None and summary.final_model is None
