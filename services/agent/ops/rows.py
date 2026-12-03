"""Map trace records to plain row dicts, using allow-lists.

A row is built by naming every column we keep. A field that is not named here can never
reach storage, so a new field on a record is dropped until someone adds it on purpose.
Nothing here stores message text, tool results, headers, URLs, paths or keys.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from services.agent.gateway.models import Decision
from services.agent.tools.results import LlmCallRecord, ToolCallRecord, TurnSummary

# Fixed-vocabulary codes such as "http_429" or "invalid_args". Anything else becomes None.
_CODE = re.compile(r"^[a-z0-9_]{1,64}$")
# Provider and model names such as "groq" or "llama-3.3-70b-versatile".
_NAME = re.compile(r"^[A-Za-z0-9_.:/-]{1,100}$")
_HTTP_REASON = re.compile(r"^http_(\d{3})(?:_|$)")
_MAX_ARG_LEN = 64
_DECISIONS = frozenset(d.value for d in Decision)

# For each tool, the only argument names we keep (ids and codes, never free text).
_TOOL_ARG_ALLOW: dict[str, tuple[str, ...]] = {
    "list_my_orders": (),
    "list_my_requests": (),
    "get_order": ("order_id",),
    "get_payments": ("order_id",),
    "get_shipment_timeline": ("order_id",),
    "get_refunds": ("order_id",),
    "propose_action": ("action_type", "order_id", "reason", "refund_id"),
    "search_policy": (),  # only the query length is kept, see tool_args()
}

# Record fields that are deliberately NOT stored. A test checks that every field is either
# mapped into a row or listed here, so adding a field forces a decision.
TOOL_CALL_DROPPED = frozenset({"result", "http_calls"})  # args are re-built by tool_args()
LLM_CALL_DROPPED: frozenset[str] = frozenset()
TURN_DROPPED: frozenset[str] = frozenset()


def _code(value: object) -> str | None:
    """A short fixed-vocabulary code, or None when the value is anything else."""
    return value if isinstance(value, str) and _CODE.match(value) else None


def _name(value: object) -> str | None:
    """A provider, model or node name, or None when it does not look like one."""
    return value if isinstance(value, str) and _NAME.match(value) else None


def _enum_text(value: object) -> str | None:
    """The text of a StrEnum (or plain str) value; None for None."""
    return None if value is None else str(value.value if hasattr(value, "value") else value)


def http_status_from_reason(internal_reason: str | None) -> int | None:
    """The HTTP status in a reason such as "http_429" or "http_429_wait_too_long"; else None."""
    if not isinstance(internal_reason, str):
        return None
    match = _HTTP_REASON.match(internal_reason)
    return int(match.group(1)) if match else None


def _safe_value(value: object) -> str | int | None:
    """Keep a short string or a plain int; drop everything else (bool counts as not an int)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and 0 < len(value) <= _MAX_ARG_LEN:
        return value
    return None


def tool_args(tool_name: str, args: object) -> dict[str, Any]:
    """The storable arguments of a tool call: allow-listed ids and codes only.

    search_policy keeps only the query length. An unknown tool keeps nothing.
    """
    if not isinstance(args, dict):
        return {}
    if tool_name == "search_policy":
        query = args.get("query")
        return {"query_length": len(query)} if isinstance(query, str) else {}
    kept: dict[str, Any] = {}
    for name in _TOOL_ARG_ALLOW.get(tool_name, ()):
        value = _safe_value(args.get(name))
        if value is not None:
            kept[name] = value
    return kept


def _known_tool(tool_name: object) -> str:
    """The tool name when it is one of ours, else "unknown" (a model can send any text)."""
    return tool_name if isinstance(tool_name, str) and tool_name in _TOOL_ARG_ALLOW else "unknown"


def tool_call_row(record: ToolCallRecord) -> dict[str, Any]:
    """The row for one tool call."""
    name = _known_tool(record.tool_name)
    return {
        "turn_id": _name(record.turn_id),
        "session_id": _name(record.session_id),
        "tool_name": name,
        "args": tool_args(name, record.args),
        "status": _enum_text(record.status),
        "internal_reason": _code(record.internal_reason),
        "latency_ms": record.latency_ms,
        "http_call_count": len(record.http_calls),
        "started_at": _when(record.started_at),
    }


def llm_call_row(record: LlmCallRecord) -> dict[str, Any]:
    """The row for one LLM provider attempt."""
    return {
        "turn_id": _name(record.turn_id),
        "session_id": _name(record.session_id),
        "node": _code(record.node),
        "provider": _name(record.provider),
        "model": _name(record.model),
        "route_index": record.route_index,
        "status": _enum_text(record.status),
        "internal_reason": _code(record.internal_reason),
        "http_status": http_status_from_reason(record.internal_reason),
        "provider_code": _code(record.provider_code),
        "fallback_reason": _enum_text(record.fallback_reason),
        "attempts": record.attempts,
        "latency_ms": record.latency_ms,
        "input_tokens": record.input_tokens,
        "output_tokens": record.output_tokens,
        "started_at": _when(record.started_at),
    }


def turn_row(summary: TurnSummary) -> dict[str, Any]:
    """The row for one customer turn (counts and fixed names only)."""
    return {
        "turn_id": _name(summary.turn_id),
        "session_id": _name(summary.session_id),
        "ended_reason": _code(summary.ended_reason),
        "llm_calls": summary.llm_calls,
        "tool_steps": summary.tool_steps,
        "tool_calls": summary.tool_calls,
        "latency_ms": summary.latency_ms,
        "started_at": _when(summary.started_at),
        "promise_replaced": summary.promise_replaced,
        "decision_made": summary.decision_made,
        "provider_attempts": summary.provider_attempts,
        "fallbacks": summary.fallbacks,
        "final_provider": _name(summary.final_provider),
        "final_model": _name(summary.final_model),
        "gateway_decision": (
            summary.gateway_decision if summary.gateway_decision in _DECISIONS else None
        ),
    }


def _when(value: datetime) -> datetime:
    """The timestamp unchanged (a datetime holds no free text)."""
    return value
