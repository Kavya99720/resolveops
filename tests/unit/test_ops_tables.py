"""The M7-1 table models must match the row mappers exactly. No database needed."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from services.agent.db.models import LlmCallRow, ToolCallRow, TurnRow
from services.agent.ops.rows import llm_call_row, tool_call_row, turn_row
from services.agent.tools.results import (
    HttpCall,
    LlmCallRecord,
    LlmStatus,
    ToolCallRecord,
    ToolStatus,
    TurnSummary,
)

NOW = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
BAD = "bad value with spaces!"  # fails every mapper pattern, so nullable columns become None
EXTRA_COLUMNS = {"id", "created_at"}  # added by the table, not produced by a mapper


def _good_rows() -> dict[type, dict]:
    tool = ToolCallRecord(
        "get_order", {"order_id": "DM-1"}, ToolStatus.OK, None, 5,
        (HttpCall("GET", "/orders/DM-1", 200, 4),), {}, "sess-1", NOW, "turn-1",
    )  # fmt: skip
    llm = LlmCallRecord(
        "investigate", "llama-3.3-70b", LlmStatus.OK, None, 1, 100, 10, 5, "sess-1", NOW,
        "turn-1", None, "groq", 0, None,
    )  # fmt: skip
    turn = TurnSummary("turn-1", "sess-1", "answered", 1, 1, 1, 100, NOW, final_provider="groq",
                       final_model="llama-3.3-70b", gateway_decision="DENY")  # fmt: skip
    return {ToolCallRow: tool_call_row(tool), LlmCallRow: llm_call_row(llm), TurnRow: turn_row(turn)}


def _bad_rows() -> dict[type, dict]:
    """Rows built from records whose free-text fields are all junk or missing."""
    tool = ToolCallRecord(BAD, {}, ToolStatus.OK, BAD, 0, (), {}, BAD, NOW, BAD)
    llm = LlmCallRecord(BAD, BAD, LlmStatus.OK, BAD, 1, 0, None, None, BAD, NOW, BAD, BAD, BAD, 0, None)
    turn = TurnSummary(BAD, BAD, BAD, 0, 0, 0, 0, NOW, final_provider=BAD, final_model=BAD)
    return {ToolCallRow: tool_call_row(tool), LlmCallRow: llm_call_row(llm), TurnRow: turn_row(turn)}


@pytest.mark.parametrize("model", [LlmCallRow, ToolCallRow, TurnRow])
def test_model_columns_equal_mapper_keys(model: type) -> None:
    columns = {c.name for c in model.__table__.columns}  # type: ignore[attr-defined]
    assert columns - EXTRA_COLUMNS == set(_good_rows()[model])


@pytest.mark.parametrize("model", [LlmCallRow, ToolCallRow, TurnRow])
def test_mapper_none_only_where_column_is_nullable(model: type) -> None:
    table = model.__table__  # type: ignore[attr-defined]
    for rows in (_good_rows(), _bad_rows()):
        for key, value in rows[model].items():
            if value is None:
                assert table.c[key].nullable, f"{table.name}.{key} can be None but is NOT NULL"


@pytest.mark.parametrize("model", [LlmCallRow, ToolCallRow, TurnRow])
def test_every_table_has_id_created_at_and_the_three_indexes(model: type) -> None:
    table = model.__table__  # type: ignore[attr-defined]
    assert table.c.id.primary_key
    assert table.c.created_at.server_default is not None
    assert not table.c.created_at.nullable
    indexed = {tuple(c.name for c in index.columns) for index in table.indexes}
    assert {("session_id",), ("turn_id",), ("started_at",)} <= indexed


def test_only_tool_args_is_json_and_the_schema_is_agent() -> None:
    assert ToolCallRow.__table__.schema == "agent"  # type: ignore[attr-defined]
    assert LlmCallRow.__table__.schema == "agent"  # type: ignore[attr-defined]
    assert TurnRow.__table__.schema == "agent"  # type: ignore[attr-defined]
    for model in (LlmCallRow, TurnRow):
        assert all("JSON" not in type(c.type).__name__ for c in model.__table__.columns)  # type: ignore[attr-defined]
