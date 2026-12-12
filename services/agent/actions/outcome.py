"""What the customer is told about an action. Every sentence here is written by code.

The model never writes these sentences. Rules:
- Money wording follows Commerce: "refunded", "credited" and "returned" never appear for
  an action unless Commerce itself says the refund is PROCESSED. Until then it is "initiated".
- Amounts use the Indian rupee format (format_rupees).
- No reference or request id is ever put in a sentence.

outcome_for_record() works only from the stored row, so a repeated request gets exactly
the same outcome as the original (no second action, no second sentence to explain).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from services.agent.db.models import ActionRequestRecord, ActionStatus
from services.agent.gateway.messages import deny_message
from services.agent.gateway.models import ActionType, Decision, ReasonCode
from services.agent.tools.formatting import format_rupees

REFUND_PROCESSED = "PROCESSED"  # the only Commerce refund status that allows "processed"

FAILED_MESSAGE = "I couldn't complete this, please contact DemoMart support."
UNAVAILABLE_MESSAGE = "I can't check that right now. Please try again in a few minutes."
IN_PROGRESS_MESSAGE = "This request is still being processed. I can't confirm the result yet."
REJECTED_MESSAGE = "The DemoMart team reviewed this request and couldn't approve it."
SENT_FOR_APPROVAL_MESSAGE = (
    "I've sent this to the DemoMart team for review. It isn't approved yet."
)
ESCALATION_SENT_MESSAGE = "I've passed this to the DemoMart team to look at."
RESHIPMENT_MESSAGE = "A replacement shipment has been set up for your order."
TICKET_MESSAGE = "I've raised a ticket with the courier about your order."
ESCALATED_MESSAGE = "The DemoMart team has taken this on."


class OutcomeKind(StrEnum):
    """The kind of result, for code that must react to it (the sentence is for the customer)."""

    SENT_FOR_APPROVAL = "SENT_FOR_APPROVAL"
    REFUND_INITIATED = "REFUND_INITIATED"
    REFUND_PROCESSED = "REFUND_PROCESSED"
    RESHIPMENT_CREATED = "RESHIPMENT_CREATED"
    TICKET_CREATED = "TICKET_CREATED"
    ESCALATED = "ESCALATED"
    DENIED = "DENIED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"
    IN_PROGRESS = "IN_PROGRESS"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass(frozen=True)
class ActionOutcome:
    """The result of an action request. `message` is the only text a customer may be shown.

    action_request_id is for logs and tests; it is never part of the message.
    """

    kind: OutcomeKind
    message: str
    status: ActionStatus | None = None
    decision: Decision | None = None
    reason_codes: tuple[ReasonCode, ...] = ()
    action_request_id: int | None = None
    amount_paise: int | None = None  # the amount the Gateway decided on (from the stored row)


def unavailable_outcome() -> ActionOutcome:
    """Nothing could be decided because Commerce could not be reached. Nothing was stored but an audit row."""
    return ActionOutcome(kind=OutcomeKind.UNAVAILABLE, message=UNAVAILABLE_MESSAGE)


def _refund_sentence(record: ActionRequestRecord) -> tuple[OutcomeKind, str]:
    """Refund wording: 'processed' only when Commerce says PROCESSED, otherwise 'initiated'."""
    result = record.commerce_result or {}
    amount = format_rupees(record.amount_paise) if record.amount_paise else None
    of_amount = f" of {amount}" if amount else ""
    if result.get("status") == REFUND_PROCESSED:
        return OutcomeKind.REFUND_PROCESSED, f"Your refund{of_amount} has been processed."
    return (
        OutcomeKind.REFUND_INITIATED,
        f"Your refund{of_amount} has been initiated. It is not completed yet.",
    )


def _executed(record: ActionRequestRecord) -> tuple[OutcomeKind, str]:
    """Kind and sentence for a request that finished."""
    action = record.action_type
    if action in (ActionType.REQUEST_REFUND, ActionType.RETRY_FAILED_REFUND):
        return _refund_sentence(record)
    if action == ActionType.REQUEST_RESHIPMENT:
        return OutcomeKind.RESHIPMENT_CREATED, RESHIPMENT_MESSAGE
    if action == ActionType.CREATE_COURIER_TICKET:
        return OutcomeKind.TICKET_CREATED, TICKET_MESSAGE
    return OutcomeKind.ESCALATED, ESCALATED_MESSAGE


def outcome_for_record(record: ActionRequestRecord) -> ActionOutcome:
    """The customer-facing outcome of a stored request, worked out from the row alone."""
    codes = tuple(ReasonCode(code) for code in (record.reason_codes or []))
    status = ActionStatus(record.status)
    kind: OutcomeKind
    if status == ActionStatus.DENIED:
        kind, message = OutcomeKind.DENIED, deny_message(codes)
    elif status == ActionStatus.PENDING_APPROVAL:
        kind = OutcomeKind.SENT_FOR_APPROVAL
        message = (
            ESCALATION_SENT_MESSAGE
            if record.action_type == ActionType.ESCALATE_TO_HUMAN
            else SENT_FOR_APPROVAL_MESSAGE
        )
    elif status == ActionStatus.REJECTED:
        kind, message = OutcomeKind.REJECTED, REJECTED_MESSAGE
    elif status == ActionStatus.FAILED:
        kind, message = OutcomeKind.FAILED, FAILED_MESSAGE
    elif status == ActionStatus.EXECUTED:
        kind, message = _executed(record)
    else:  # PROPOSED, APPROVED, EXECUTING: not finished, so nothing is promised
        kind, message = OutcomeKind.IN_PROGRESS, IN_PROGRESS_MESSAGE
    return ActionOutcome(
        kind=kind,
        message=message,
        status=status,
        decision=Decision(record.gateway_decision),
        reason_codes=codes,
        action_request_id=record.id,
        amount_paise=record.amount_paise,
    )
