"""DbRecorder tests. SQLite in memory ("agent" schema dropped, as in the other unit tests)."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from services.agent.db.base import Base
from services.agent.db.models import LlmCallRow, ToolCallRow, TurnRow
from services.agent.ops.recorder import DbRecorder
from services.agent.tools.results import (
    FallbackReason,
    HttpCall,
    LlmCallRecord,
    LlmStatus,
    ListRecorder,
    ToolCallRecord,
    ToolStatus,
    TurnSummary,
)

NOW = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
SECRET = "gsk_SECRET_KEY_123"


def _engine(create_tables: bool = True) -> Engine:
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    ).execution_options(schema_translate_map={"agent": None})
    if create_tables:
        Base.metadata.create_all(engine)
    return engine


def _recorder(engine: Engine, **kwargs: Any) -> tuple[DbRecorder, ListRecorder]:
    inner = ListRecorder()
    return DbRecorder(inner, lambda: Session(engine, expire_on_commit=False), **kwargs), inner


def _tool(turn: str = "turn-1", latency: int = 5, **changes: Any) -> ToolCallRecord:
    base: dict[str, Any] = {
        "tool_name": "get_order",
        "args": {"order_id": "DM-1001"},
        "status": ToolStatus.OK,
        "internal_reason": None,
        "latency_ms": latency,
        "http_calls": (HttpCall("GET", "/orders/DM-1001", 200, 4),),
        "result": {"order_id": "DM-1001"},
        "session_id": "sess-1",
        "started_at": NOW,
        "turn_id": turn,
    }
    return ToolCallRecord(**{**base, **changes})


def _llm(turn: str = "turn-1", **changes: Any) -> LlmCallRecord:
    base: dict[str, Any] = {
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
        "turn_id": turn,
        "provider": "groq",
        "route_index": 0,
        "fallback_reason": FallbackReason.RATE_LIMITED,
    }
    return LlmCallRecord(**{**base, **changes})


def _turn(turn: str = "turn-1", **changes: Any) -> TurnSummary:
    base: dict[str, Any] = {
        "turn_id": turn,
        "session_id": "sess-1",
        "ended_reason": "answered",
        "llm_calls": 2,
        "tool_steps": 1,
        "tool_calls": 2,
        "latency_ms": 2500,
        "started_at": NOW,
        "final_provider": "groq",
        "final_model": "llama-3.3-70b-versatile",
        "gateway_decision": "DENY",
    }
    return TurnSummary(**{**base, **changes})


def _all(engine: Engine, model: type) -> list[Any]:
    with Session(engine) as session:
        return list(session.scalars(select(model)).all())


class BoomError(Exception):
    """A failure whose message holds a secret and a URL, like a real driver error can."""


def _boom_factory() -> Session:
    raise BoomError(f"could not connect to postgresql://user:{SECRET}@host/db")


# ---------- one turn writes rows to all three tables ----------


def test_one_turn_writes_rows_to_all_three_tables() -> None:
    engine = _engine()
    recorder, inner = _recorder(engine)
    recorder.record_llm(_llm())
    recorder.record_llm(_llm(model="gemini-x", provider="gemini", route_index=1, status=LlmStatus.OK,
                             internal_reason=None, fallback_reason=None))  # fmt: skip
    recorder.record(_tool())
    recorder.record(_tool(tool_name="search_policy", args={"query": "refund rules"}))
    recorder.record_turn(_turn())

    llm_rows, tool_rows, turn_rows = (_all(engine, m) for m in (LlmCallRow, ToolCallRow, TurnRow))
    assert [(r.provider, r.route_index, r.http_status) for r in llm_rows] == [
        ("groq", 0, 429),
        ("gemini", 1, None),
    ]
    assert [(r.tool_name, r.args) for r in tool_rows] == [
        ("get_order", {"order_id": "DM-1001"}),
        ("search_policy", {"query_length": 12}),
    ]
    assert len(turn_rows) == 1 and turn_rows[0].gateway_decision == "DENY"
    assert turn_rows[0].created_at is not None
    assert recorder.write_failures == 0 and recorder.dropped_rows == 0
    # the in-memory view is unchanged
    assert len(inner.llm_records) == 2 and len(inner.records) == 2 and len(inner.turn_records) == 1


def test_only_the_finishing_turns_rows_are_written() -> None:
    engine = _engine()
    recorder, _inner = _recorder(engine)
    recorder.record(_tool(turn="turn-A"))
    recorder.record(_tool(turn="turn-B"))
    recorder.record_turn(_turn(turn="turn-A"))
    assert [r.turn_id for r in _all(engine, ToolCallRow)] == ["turn-A"]
    recorder.record_turn(_turn(turn="turn-B"))
    assert sorted(r.turn_id for r in _all(engine, ToolCallRow)) == ["turn-A", "turn-B"]


def test_recorder_passes_other_attributes_to_the_wrapped_recorder() -> None:
    recorder, inner = _recorder(_engine())
    recorder.record(_tool())
    assert recorder.records is inner.records
    with pytest.raises(AttributeError):
        recorder.no_such_thing  # noqa: B018


# ---------- a failing database ----------


def test_failing_database_does_not_raise_and_memory_view_still_works() -> None:
    recorder, inner = _recorder(_engine(create_tables=False))  # tables are missing
    recorder.record_llm(_llm())
    recorder.record(_tool())
    recorder.record_turn(_turn())  # must not raise
    assert recorder.write_failures == 1
    assert len(inner.llm_records) == 1 and len(inner.records) == 1 and len(inner.turn_records) == 1


def test_factory_that_raises_is_also_survived() -> None:
    inner = ListRecorder()
    recorder = DbRecorder(inner, _boom_factory)
    recorder.record(_tool())
    recorder.record_turn(_turn())
    recorder.record_turn(_turn(turn="turn-2"))
    assert recorder.write_failures == 2
    assert len(inner.turn_records) == 2


def test_failed_rows_are_not_kept_for_retry() -> None:
    recorder = DbRecorder(ListRecorder(), _boom_factory)
    for _ in range(50):
        recorder.record(_tool())
        recorder.record_turn(_turn())
    assert len(recorder._buffer) == 0


# ---------- buffer limit ----------


def test_buffer_limit_drops_oldest_and_counts() -> None:
    engine = _engine()
    recorder, _inner = _recorder(engine, max_buffered_rows=3)
    for latency in range(5):  # 0..4
        recorder.record(_tool(latency=latency))
    assert recorder.dropped_rows == 2
    recorder.record_turn(_turn())
    assert sorted(r.latency_ms for r in _all(engine, ToolCallRow)) == [2, 3, 4]


def test_buffer_limit_must_be_positive() -> None:
    with pytest.raises(ValueError):
        DbRecorder(ListRecorder(), _boom_factory, max_buffered_rows=0)


# ---------- secrets never reach a written row ----------


def test_secret_in_every_free_text_field_never_reaches_a_row() -> None:
    engine = _engine()
    recorder, _inner = _recorder(engine)
    recorder.record_llm(
        _llm(
            node=f"n {SECRET}",
            model=f"m {SECRET}",
            internal_reason=f"Bearer {SECRET}",
            provider_code=f"c {SECRET}",
            provider=f"p {SECRET}",
            session_id=f"s {SECRET}",
            turn_id="turn-1",
        )
    )
    recorder.record(
        _tool(
            tool_name=f"get_order {SECRET}",
            args={"order_id": f"DM {SECRET}", "api_key": SECRET, "customer_id": SECRET},
            internal_reason=f"Bearer {SECRET}",
            result={"error": SECRET},
            http_calls=(HttpCall("GET", f"/x/{SECRET}", 500, 1),),
            session_id=f"s {SECRET}",
        )
    )
    recorder.record_turn(
        _turn(
            session_id=f"s {SECRET}",
            ended_reason=f"a {SECRET}",
            final_provider=f"p {SECRET}",
            final_model=f"m {SECRET}",
            gateway_decision=f"DENY {SECRET}",
        )
    )
    assert recorder.write_failures == 0
    dump = []
    for model in (LlmCallRow, ToolCallRow, TurnRow):
        for row in _all(engine, model):
            dump.extend(repr(getattr(row, c.name)) for c in model.__table__.columns)  # type: ignore[attr-defined]
    assert len(dump) > 10
    assert SECRET not in " ".join(dump)


# ---------- the failure log holds the class name only ----------


def test_failure_log_contains_the_class_name_only(caplog: pytest.LogCaptureFixture) -> None:
    recorder = DbRecorder(ListRecorder(), _boom_factory)
    recorder.record(_tool())
    with caplog.at_level(logging.DEBUG, logger="services.agent.ops"):
        recorder.record_turn(_turn())
    messages = [r.getMessage() for r in caplog.records]
    assert messages == ["ops recording failed: BoomError"]
    assert all(r.exc_info is None for r in caplog.records)
    assert SECRET not in caplog.text and "postgresql://" not in caplog.text
