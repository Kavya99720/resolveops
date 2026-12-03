"""Unit tests for the record-to-row mappers. No database, no network."""

from __future__ import annotations

from dataclasses import fields
from datetime import UTC, datetime

import pytest

from services.agent.ops.rows import (
    LLM_CALL_DROPPED,
    TOOL_CALL_DROPPED,
    TURN_DROPPED,
    http_status_from_reason,
    llm_call_row,
    tool_args,
    tool_call_row,
    turn_row,
)
from services.agent.tools.results import (
    FallbackReason,
    HttpCall,
    LlmCallRecord,
    LlmStatus,
    ToolCallRecord,
    ToolStatus,
    TurnSummary,
)

NOW = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
SECRET = "gsk_SECRET_KEY_123"


def _tool_record(**changes: object) -> ToolCallRecord:
    base = {
        "tool_name": "get_order",
        "args": {"order_id": "DM-1001"},
        "status": ToolStatus.OK,
        "internal_reason": None,
        "latency_ms": 12,
        "http_calls": (HttpCall("GET", "/orders/DM-1001", 200, 10),),
        "result": {"order_id": "DM-1001", "status": "delivered"},
        "session_id": "sess-1",
        "started_at": NOW,
        "turn_id": "turn-1",
    }
    return ToolCallRecord(**{**base, **changes})  # type: ignore[arg-type]


def _llm_record(**changes: object) -> LlmCallRecord:
    base = {
        "node": "investigate",
        "model": "llama-3.3-70b-versatile",
        "status": LlmStatus.RATE_LIMITED,
        "internal_reason": "http_429",
        "attempts": 2,
        "latency_ms": 900,
        "input_tokens": 100,
        "output_tokens": None,
        "session_id": "sess-1",
        "started_at": NOW,
        "turn_id": "turn-1",
        "provider_code": None,
        "provider": "groq",
        "route_index": 0,
        "fallback_reason": FallbackReason.RATE_LIMITED,
    }
    return LlmCallRecord(**{**base, **changes})  # type: ignore[arg-type]


def _summary(**changes: object) -> TurnSummary:
    base = {
        "turn_id": "turn-1",
        "session_id": "sess-1",
        "ended_reason": "answered",
        "llm_calls": 3,
        "tool_steps": 2,
        "tool_calls": 4,
        "latency_ms": 2500,
        "started_at": NOW,
    }
    return TurnSummary(**{**base, **changes})  # type: ignore[arg-type]


# ---------- every record field is mapped or deliberately dropped ----------


def test_every_record_field_is_mapped_or_listed_as_dropped() -> None:
    tool_row, llm_row, turn = (
        tool_call_row(_tool_record()),
        llm_call_row(_llm_record()),
        turn_row(_summary()),
    )
    for cls, row, dropped in (
        (ToolCallRecord, tool_row, TOOL_CALL_DROPPED),
        (LlmCallRecord, llm_row, LLM_CALL_DROPPED),
        (TurnSummary, turn, TURN_DROPPED),
    ):
        names = {f.name for f in fields(cls)}
        assert names <= set(row) | dropped, f"{cls.__name__}: unmapped {names - set(row) - dropped}"
        assert not (set(row) & dropped & names), "a dropped field must not also be in the row"


def test_a_row_has_no_result_or_http_paths() -> None:
    row = tool_call_row(_tool_record())
    assert "result" not in row and "http_calls" not in row
    assert row["http_call_count"] == 1
    assert "/orders" not in repr(row)


# ---------- the secret never reaches a row ----------


def test_secret_never_reaches_any_row() -> None:
    tool = _tool_record(
        tool_name=f"get_order {SECRET}",
        args={
            "order_id": f"DM-1 {SECRET}",
            "api_key": SECRET,
            "customer_id": SECRET,
            "note": SECRET,
        },
        internal_reason=f"Bearer {SECRET}",
        result={"error": SECRET},
        http_calls=(HttpCall("GET", f"/orders/{SECRET}", 500, 5),),
        session_id=f"s {SECRET}",
        turn_id=f"t {SECRET}",
    )
    llm = _llm_record(
        node=f"node {SECRET}",
        model=f"model {SECRET}",
        internal_reason=f"Authorization: {SECRET}",
        provider_code=f"code {SECRET}",
        provider=f"groq {SECRET}",
        session_id=f"s {SECRET}",
        turn_id=f"t {SECRET}",
    )
    turn = _summary(
        turn_id=f"t {SECRET}",
        session_id=f"s {SECRET}",
        ended_reason=f"answered {SECRET}",
        final_provider=f"groq {SECRET}",
        final_model=f"m {SECRET}",
        gateway_decision=f"DENY {SECRET}",
    )
    for row in (tool_call_row(tool), llm_call_row(llm), turn_row(turn)):
        assert SECRET not in repr(row)


def test_secret_in_other_tool_args_is_dropped() -> None:
    args = {"order_id": "DM-1001", "customer_id": SECRET, "api_key": SECRET}
    assert tool_args("get_order", args) == {"order_id": "DM-1001"}


# ---------- tool args allow-list ----------


def test_propose_action_keeps_ids_and_codes_only() -> None:
    args = {
        "action_type": "REQUEST_REFUND",
        "order_id": "DM-1001",
        "reason": "DAMAGED",
        "refund_id": 7,
        "free_text": "my card is 4111",
    }
    assert tool_args("propose_action", args) == {
        "action_type": "REQUEST_REFUND",
        "order_id": "DM-1001",
        "reason": "DAMAGED",
        "refund_id": 7,
    }


def test_search_policy_stores_only_the_query_length() -> None:
    assert tool_args("search_policy", {"query": "refund window for shoes"}) == {"query_length": 23}
    record = _tool_record(tool_name="search_policy", args={"query": "refund window"})
    assert "refund" not in repr(tool_call_row(record))


def test_unknown_tool_stores_no_arguments_and_a_generic_name() -> None:
    assert tool_args("drop_tables", {"order_id": "DM-1"}) == {}
    row = tool_call_row(_tool_record(tool_name="drop_tables", args={"order_id": "DM-1"}))
    assert row["tool_name"] == "unknown"
    assert row["args"] == {}


@pytest.mark.parametrize("bad", [None, "text", ["a"], 5])
def test_non_dict_args_give_empty_args(bad: object) -> None:
    assert tool_args("get_order", bad) == {}


def test_long_or_non_scalar_arg_values_are_dropped() -> None:
    assert tool_args("get_order", {"order_id": "x" * 65}) == {}
    assert tool_args("get_order", {"order_id": {"a": 1}}) == {}
    assert tool_args("propose_action", {"refund_id": True}) == {}


# ---------- http_status derived from internal_reason ----------


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("http_429", 429),
        ("http_503", 503),
        ("http_429_wait_too_long", 429),
        ("timeout", None),
        ("limiter_wait_too_long", None),
        ("http_", None),
        ("http_42", None),
        ("xhttp_429", None),
        (None, None),
    ],
)
def test_http_status_from_reason(reason: str | None, expected: int | None) -> None:
    assert http_status_from_reason(reason) == expected


def test_llm_row_carries_derived_http_status_and_fixed_fields() -> None:
    row = llm_call_row(_llm_record())
    assert row["http_status"] == 429
    assert row["status"] == "rate_limited"
    assert row["fallback_reason"] == "rate_limited"
    assert row["provider"] == "groq"
    assert row["model"] == "llama-3.3-70b-versatile"


def test_llm_row_with_no_fallback_reason() -> None:
    row = llm_call_row(_llm_record(status=LlmStatus.OK, internal_reason=None, fallback_reason=None))
    assert row["fallback_reason"] is None
    assert row["http_status"] is None


# ---------- turn row ----------


def test_turn_row_keeps_gateway_decision_only_when_valid() -> None:
    valid = turn_row(_summary(gateway_decision="NEEDS_APPROVAL"))
    assert valid["gateway_decision"] == "NEEDS_APPROVAL"
    assert turn_row(_summary())["gateway_decision"] is None
    assert turn_row(_summary(gateway_decision="whatever"))["gateway_decision"] is None


def test_turn_summary_defaults_gateway_decision_to_none() -> None:
    assert _summary().gateway_decision is None
