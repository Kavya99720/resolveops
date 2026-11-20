"""What a tool call produces: the JSON the model sees, plus a record for tracing.

The model only ever sees `ToolResult.view`. The `ToolCallRecord` is for our own
audit log and traces: it may hold the real reason for an error, which the model
must never see (for example "not_owned" versus "missing" for an order).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any, Protocol


class ToolStatus(StrEnum):
    """How a tool call ended."""

    OK = "ok"
    ORDER_NOT_FOUND = "order_not_found"
    SERVICE_UNAVAILABLE = "service_unavailable"
    INVALID_INPUT = "invalid_input"
    POLICY_SEARCH_UNAVAILABLE = "policy_search_unavailable"


# Short, safe messages for the model. Never URLs, headers, keys or exception text.
_ERROR_VIEWS: dict[ToolStatus, dict[str, str]] = {
    # The same text for a missing order, another customer's order and a bad id.
    ToolStatus.ORDER_NOT_FOUND: {
        "error": "order_not_found",
        "message": "Order not found.",
    },
    ToolStatus.SERVICE_UNAVAILABLE: {
        "error": "service_unavailable",
        "message": (
            "The order system is not responding. Do not guess; "
            "tell the customer you cannot check right now."
        ),
    },
    ToolStatus.INVALID_INPUT: {
        "error": "invalid_input",
        "message": "The input was not valid. Check it and try again.",
    },
    ToolStatus.POLICY_SEARCH_UNAVAILABLE: {
        "error": "policy_search_unavailable",
        "message": "Policy search is not available right now. Do not guess the policy.",
    },
}


def error_view(status: ToolStatus) -> dict[str, str]:
    """Return a fresh copy of the safe error JSON for a failed tool call."""
    if status == ToolStatus.OK:
        raise ValueError("OK is not an error status")
    return dict(_ERROR_VIEWS[status])


@dataclass(frozen=True)
class HttpCall:
    """One HTTP request to the Commerce API (no headers, no key, no body)."""

    method: str
    path: str  # the path only, without the query string
    status_code: int | None  # None when there was no response (timeout, connection error)
    latency_ms: int


@dataclass(frozen=True)
class ToolCallRecord:
    """One tool call, for the audit log and traces (matches the tool_calls table)."""

    tool_name: str
    args: dict[str, Any]  # as supplied by the model
    status: ToolStatus
    internal_reason: str | None  # real reason for an error; never shown to the model
    latency_ms: int
    http_calls: tuple[HttpCall, ...]
    result: dict[str, Any]  # the same JSON the model saw
    session_id: str
    started_at: datetime


@dataclass(frozen=True)
class ToolResult:
    """What a tool method returns to the agent code."""

    view: dict[str, Any]  # the small JSON the model sees
    record: ToolCallRecord
    facts: object | None = None  # typed data for the Action Gateway evidence (Part B)

    def to_json(self) -> str:
        """The view as compact JSON text, ready to hand to the model."""
        return json.dumps(self.view, ensure_ascii=False, separators=(",", ":"))


class Recorder(Protocol):
    """Anything that can store tool call records (memory now; database and traces later)."""

    def record(self, record: ToolCallRecord) -> None:
        """Store one record."""
        ...


class ListRecorder:
    """Keeps records in a list in memory. Used in tests and for early development."""

    def __init__(self) -> None:
        self.records: list[ToolCallRecord] = []

    def record(self, record: ToolCallRecord) -> None:
        """Add a record to the list."""
        self.records.append(record)
