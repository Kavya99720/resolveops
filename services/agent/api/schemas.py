"""Request and response models of the Agent API. Every field is listed on purpose.

Nothing here carries a secret (ops key, Groq key, Commerce key), tool output, customer names,
contact details, or another customer's data. Requests refuse unknown fields (extra="forbid"),
so a customer id or amount sent in a body is rejected.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class _Request(BaseModel):
    """Base for request bodies: unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid")


class _Response(BaseModel):
    """Base for response bodies."""

    model_config = ConfigDict(extra="forbid")


# ---------- sessions and messages ----------


class CreateSessionIn(_Request):
    """The demo login: pick one of the demo customers."""

    customer_id: int = Field(strict=True, gt=0)


class SessionOut(_Response):
    """The new session. The id is a random bearer token for chat only."""

    session_id: str
    customer_id: int


class MessageIn(_Request):
    """One customer message. There is no customer id here: it comes from the stored session."""

    text: str = Field(max_length=5000)  # the 1000-char guard gives the friendly reply below this


class TraceLookupOut(_Response):
    """One tool lookup: the raw tool name (the UI shows a friendly label) and its public status."""

    tool: str
    status: str


class TraceProposalOut(_Response):
    """What the model proposed. The amount is the one the Gateway worked out, never the model's."""

    action_type: str
    reason: str | None
    order_id: str | None
    amount_paise: int | None


class TraceGatewayOut(_Response):
    """What the Gateway decided. Codes and statuses only; the UI maps each code to a sentence."""

    decision: str | None
    reason_codes: list[str]
    outcome_kind: str
    action_status: str | None
    auto_limit_paise: int | None


class TraceOut(_Response):
    """The decision trail of one turn. Codes, names, numbers and statuses only: no tool output,
    no model text, no internal error reasons, no request ids."""

    ended_reason: str
    llm_calls: int
    tool_steps: int
    latency_ms: int
    promise_replaced: bool
    lookups: list[TraceLookupOut]
    proposal: TraceProposalOut | None
    gateway: TraceGatewayOut | None
    audit_written: bool


class MessageOut(_Response):
    """The reply, how the turn ended (answered, clarify, step_cap, llm_cap, llm_down), and the
    evidence lines: short facts about the customer's own orders, written by code (never by the model)."""

    reply: str
    ended_reason: str
    evidence: list[str]
    trace: TraceOut | None  # None when AGENT_TRACE_ENABLED is off


class OrderRowOut(_Response):
    """One of the session customer's orders, for the "your recent orders" list.

    summary and item_name are None when the order's detail could not be read; the row stays.
    No payment, shipment, refund or contact data is here, and no model text.
    """

    order_id: str
    status: str
    placed_on: str
    total: str
    summary: str | None  # what was ordered, for display ("Steel Kettle", "Item A + 2 more")
    item_name: str | None  # the first item's name, used by the UI to fill the message box


# ---------- ops ----------


class AuditEntryOut(_Response):
    """One audit row. The payload holds codes, ids, amounts and statuses only."""

    id: int
    ts: datetime
    actor: str
    event: str
    entity: str
    action_request_id: int | None
    session_id: str | None
    turn_id: str | None
    customer_id: int | None
    payload: dict[str, Any]


class ApprovalSummaryOut(_Response):
    """One approval and the action it is about."""

    approval_id: int
    status: str
    requested_at: datetime
    decided_at: datetime | None
    decided_by: str | None
    action_request_id: int
    customer_id: int
    action_type: str
    order_id: str | None
    amount_paise: int | None
    amount: str | None
    reason: str | None
    reason_codes: list[str]
    action_status: str


class ApprovalDetailOut(ApprovalSummaryOut):
    """The summary plus what the reviewer needs: the case summary, evidence and audit history."""

    case_summary: str | None
    note: str | None
    evidence: dict[str, Any] | None  # the facts of THIS action's own order (no names, no contacts)
    audit: list[AuditEntryOut]


class DecisionIn(_Request):
    """An optional note from the operator."""

    note: str | None = Field(default=None, max_length=500)


class DecisionOut(_Response):
    """What an approve or deny did.

    already_decided: the approval had been decided before this call (nothing was changed).
    blocked: the system rules stopped the approval (both rows REJECTED).
    message is a sentence written by code.
    """

    approval_id: int
    approval_status: str
    action_status: str
    already_decided: bool
    blocked: bool
    outcome_kind: str
    reason_codes: list[str]
    message: str
