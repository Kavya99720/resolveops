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
    turn_id: str | None = None  # the customer turn this call belongs to (for tracing)


@dataclass(frozen=True)
class ToolResult:
    """What a tool method returns to the agent code."""

    view: dict[str, Any]  # the small JSON the model sees
    record: ToolCallRecord
    facts: object | None = None  # typed data for the Action Gateway evidence (Part B)

    def to_json(self) -> str:
        """The view as compact JSON text, ready to hand to the model."""
        return json.dumps(self.view, ensure_ascii=False, separators=(",", ":"))


class LlmStatus(StrEnum):
    """How one LLM call ended."""

    OK = "ok"
    RATE_LIMITED = "rate_limited"  # 429 that did not clear, or waiting would take too long
    UNAVAILABLE = "unavailable"  # 5xx, timeout or connection error that did not clear
    MISCONFIGURED = "misconfigured"  # 401, 403, 404: key or model name is wrong
    BAD_REQUEST = "bad_request"  # 400, 413, 422 and other rejected requests
    BAD_RESPONSE = "bad_response"  # the answer was not a chat message
    CAP_REACHED = "cap_reached"  # the per-turn LLM call cap was hit (no call was made)
    DEADLINE = "deadline"  # the per-turn time budget ran out


class FallbackReason(StrEnum):
    """Why a provider was given up on and the next one tried (fixed vocabulary, no free text)."""

    RATE_LIMITED = "rate_limited"  # 429, or the local limiter wait was too long
    SERVER_ERROR = "server_error"  # 5xx
    TIMEOUT_OR_NETWORK = "timeout_or_network"  # timeout or connection error
    TOOL_CALL_REJECTED = "tool_call_rejected"  # 400 tool_use_failed (provider tool-call validation)
    EMPTY_OUTPUT = "empty_output"  # still empty (truncated) after the low-effort retry
    MISCONFIGURED = "misconfigured"  # 401, 403, 404: this provider's key or model name is wrong


@dataclass(frozen=True)
class LlmCallRecord:
    """One LLM call (all retries of it together), for the audit log and traces.

    It holds no prompt text, no answer text, no headers, no URL and no key.
    With routing there is one record per provider attempt.
    """

    node: str  # which graph step made the call, for example "investigate"
    model: str
    status: LlmStatus
    internal_reason: str | None  # short fixed reason such as "http_429"; never shown to the model
    attempts: int  # HTTP attempts made (1 means no retry)
    latency_ms: int  # total time including waits between retries
    input_tokens: int | None
    output_tokens: int | None
    session_id: str
    started_at: datetime
    turn_id: str | None = None  # the customer turn this call belongs to (for tracing)
    provider_code: str | None = None  # fixed-vocabulary provider error code on a 400; never free text
    provider: str | None = None  # fixed provider name such as "groq"; None when not routed
    route_index: int = 0  # 0 = the first provider tried for this call, 1 = the first fallback, ...
    fallback_reason: FallbackReason | None = None  # set when this attempt was given up on


@dataclass(frozen=True)
class TurnSummary:
    """One customer turn in numbers. It holds no message text."""

    turn_id: str
    session_id: str
    ended_reason: str  # answered | clarify | step_cap | llm_cap | llm_down
    llm_calls: int
    tool_steps: int
    tool_calls: int  # tool results produced (includes the code-run policy search)
    latency_ms: int
    started_at: datetime
    promise_replaced: bool = False  # promise_check replaced the model's text (no text stored)
    decision_made: bool = False  # the gate ran ActionService this turn
    provider_attempts: int = 0  # provider attempts this turn (0 when not routed)
    fallbacks: int = 0  # times a later provider was tried after an earlier one failed
    final_provider: str | None = None  # provider of the last attempt (fixed name)
    final_model: str | None = None  # model of the last attempt
    gateway_decision: str | None = None  # EXECUTE | NEEDS_APPROVAL | DENY; None when no decision


class Recorder(Protocol):
    """Anything that can store records (memory now; database and traces later)."""

    def record(self, record: ToolCallRecord) -> None:
        """Store one tool call record."""
        ...

    def record_llm(self, record: LlmCallRecord) -> None:
        """Store one LLM call record."""
        ...

    def record_turn(self, summary: TurnSummary) -> None:
        """Store one turn summary."""
        ...


class ListRecorder:
    """Keeps records in lists in memory. Used in tests and for early development."""

    def __init__(self) -> None:
        self.records: list[ToolCallRecord] = []
        self.llm_records: list[LlmCallRecord] = []
        self.turn_records: list[TurnSummary] = []

    def record(self, record: ToolCallRecord) -> None:
        """Add a tool call record to the list."""
        self.records.append(record)

    def record_llm(self, record: LlmCallRecord) -> None:
        """Add an LLM call record to the list."""
        self.llm_records.append(record)

    def record_turn(self, summary: TurnSummary) -> None:
        """Add a turn summary to the list."""
        self.turn_records.append(summary)
