"""The action smoke's one-line LLM failure diagnostic: categories and numbers only."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import pytest

from scripts.action_smoke import (
    llm_category,
    llm_diagnostic_line,
    session_llm_records,
    session_tool_records,
    trace_lines,
)
from services.agent.tools.results import LlmCallRecord, LlmStatus, ToolCallRecord, ToolStatus


def record(
    status: LlmStatus, reason: str | None, attempts: int = 1, latency_ms: int = 1500, session: str = "s1"
) -> LlmCallRecord:
    return LlmCallRecord(
        node="investigate",
        model="m",
        status=status,
        internal_reason=reason,
        attempts=attempts,
        latency_ms=latency_ms,
        input_tokens=None,
        output_tokens=None,
        session_id=session,
        started_at=datetime(2026, 1, 1),
    )


@pytest.mark.parametrize(
    ("reason", "status", "expected"),
    [
        ("http_429", "rate_limited", "429 rate_limit"),
        ("http_429_wait_too_long", "rate_limited", "429 rate_limit (wait_too_long)"),
        ("http_503", "unavailable", "503 server_error"),
        ("http_401", "misconfigured", "401 auth"),
        ("http_400", "bad_request", "400 bad_request"),
        ("network_error", "unavailable", "timeout"),
        ("output_truncated", "bad_response", "output_truncated"),
        ("deadline", "deadline", "deadline"),
        (None, "ok", "ok"),
    ],
)
def test_category_is_a_fixed_short_label(reason, status, expected) -> None:
    assert llm_category(reason, status) == expected


def test_the_line_has_category_attempts_and_seconds_only() -> None:
    line = llm_diagnostic_line(
        [record(LlmStatus.RATE_LIMITED, "http_429", attempts=3, latency_ms=12340)]
    )
    assert line == "investigate: 429 rate_limit, attempts=3, elapsed=12.3s"


def test_several_calls_are_joined_and_none_is_explained() -> None:
    line = llm_diagnostic_line(
        [record(LlmStatus.OK, None), record(LlmStatus.UNAVAILABLE, "network_error", attempts=2)]
    )
    assert line.count("|") == 1 and "timeout, attempts=2" in line
    assert "no LLM call" in llm_diagnostic_line([])


def test_only_this_sessions_records_are_picked() -> None:
    mine, other = record(LlmStatus.OK, None, session="s1"), record(LlmStatus.OK, None, session="s2")
    recorder = SimpleNamespace(llm_records=[mine, other])
    state = SimpleNamespace(runner=SimpleNamespace(_recorder=recorder))
    assert session_llm_records(state, "s1") == [mine]  # type: ignore[arg-type]


# ---------- --trace formatting ----------


def tool_record(name: str, status: ToolStatus) -> ToolCallRecord:
    return ToolCallRecord(
        tool_name=name,
        args={"order_id": "DM-10001", "customer_id": 99},
        status=status,
        internal_reason="secret-reason",
        latency_ms=1,
        http_calls=(),
        result={"body": "RESULT-BODY"},
        session_id="s1",
        started_at=datetime(2026, 1, 1),
    )


def test_trace_lists_tools_with_status_and_no_arguments_or_bodies() -> None:
    lines = trace_lines(
        [tool_record("get_order", ToolStatus.OK), tool_record("search_policy", ToolStatus.INVALID_INPUT)],
        llm_calls=3,
        ended_reason="answered",
        reply="Hello",
    )
    text = "\n".join(lines)
    assert "get_order=ok, search_policy=invalid_input" in text
    assert "answered, llm_calls=3" in text and "trace reply : Hello" in text
    for hidden in ("DM-10001", "customer_id", "RESULT-BODY", "secret-reason"):
        assert hidden not in text


def test_trace_with_no_tool_redacts_keys_and_cuts_the_reply() -> None:
    reply = "key gsk_SECRET123 " + "word " * 200
    lines = trace_lines([], llm_calls=1, ended_reason="answered", reply=reply)
    assert "(no tool called)" in lines[0]
    shown = lines[2].removeprefix("    trace reply : ")
    assert "gsk_SECRET123" not in shown and "[redacted]" in shown
    assert len(shown) == 400


def test_session_tool_records_picks_only_this_session() -> None:
    mine = tool_record("get_order", ToolStatus.OK)
    other = tool_record("get_order", ToolStatus.OK)
    object.__setattr__(other, "session_id", "s2")
    state = SimpleNamespace(runner=SimpleNamespace(_recorder=SimpleNamespace(records=[mine, other])))
    assert session_tool_records(state, "s1") == [mine]  # type: ignore[arg-type]
