"""Tests for the customer-facing outcome sentences (pure code, no database)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from services.agent.actions.outcome import (
    FAILED_MESSAGE,
    OutcomeKind,
    outcome_for_record,
    unavailable_outcome,
)
from services.agent.db.models import ActionRequestRecord, ActionStatus
from services.agent.gateway.messages import deny_message
from services.agent.gateway.models import ActionType, Decision, ReasonCode

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
RECORD_ID = 987654
BANNED = ("refunded", "credited", "returned")


def record(
    status: ActionStatus,
    action: ActionType = ActionType.REQUEST_REFUND,
    amount: int | None = 149900,
    result: dict | None = None,
    codes: tuple[str, ...] = ("OK",),
    decision: Decision = Decision.EXECUTE,
) -> ActionRequestRecord:
    """A stored request, built in memory (it never touches a database)."""
    return ActionRequestRecord(
        id=RECORD_ID,
        customer_id=1,
        action_type=action,
        order_id="DM-10001",
        amount_paise=amount,
        reason="NOT_RECEIVED",
        gateway_decision=decision,
        reason_codes=list(codes),
        status=status,
        idempotency_key="k",
        created_at=NOW,
        updated_at=NOW,
        commerce_result=result,
    )


# ---------- refunds ----------


def test_initiated_refund_says_initiated_not_completed():
    outcome = outcome_for_record(record(ActionStatus.EXECUTED, result={"status": "INITIATED"}))
    assert outcome.kind == OutcomeKind.REFUND_INITIATED
    assert "initiated" in outcome.message
    assert "not completed" in outcome.message
    assert "Rs 1,499" in outcome.message


@pytest.mark.parametrize("result", [{"status": "INITIATED"}, {"status": "ODD"}, {}, None])
def test_unless_commerce_says_processed_it_is_only_initiated(result):
    outcome = outcome_for_record(record(ActionStatus.EXECUTED, result=result))
    assert outcome.kind == OutcomeKind.REFUND_INITIATED
    assert "processed" not in outcome.message


def test_processed_refund_may_say_processed():
    outcome = outcome_for_record(record(ActionStatus.EXECUTED, result={"status": "PROCESSED"}))
    assert outcome.kind == OutcomeKind.REFUND_PROCESSED
    assert "processed" in outcome.message


def test_retry_that_found_the_refund_already_processed_says_processed():
    result = {"status": "PROCESSED", "skipped": "NOT_FAILED"}
    outcome = outcome_for_record(
        record(ActionStatus.EXECUTED, ActionType.RETRY_FAILED_REFUND, 49900, result)
    )
    assert outcome.kind == OutcomeKind.REFUND_PROCESSED
    assert "Rs 499" in outcome.message


def test_amounts_use_indian_grouping():
    outcome = outcome_for_record(
        record(ActionStatus.EXECUTED, amount=15000000, result={"status": "INITIATED"})
    )
    assert "Rs 1,50,000" in outcome.message


# ---------- the banned words ----------


@pytest.mark.parametrize("status", [s for s in ActionStatus if s != ActionStatus.DENIED])
@pytest.mark.parametrize("action", list(ActionType))
def test_no_sentence_says_refunded_credited_or_returned_unless_processed(status, action):
    message = outcome_for_record(record(status, action, result={"status": "INITIATED"})).message
    for word in BANNED:
        assert word not in message.lower()


def test_processed_sentence_also_avoids_the_banned_words():
    message = outcome_for_record(record(ActionStatus.EXECUTED, result={"status": "PROCESSED"})).message
    for word in BANNED:
        assert word not in message.lower()


# ---------- other actions and states ----------


@pytest.mark.parametrize(
    ("action", "kind"),
    [
        (ActionType.REQUEST_RESHIPMENT, OutcomeKind.RESHIPMENT_CREATED),
        (ActionType.CREATE_COURIER_TICKET, OutcomeKind.TICKET_CREATED),
        (ActionType.ESCALATE_TO_HUMAN, OutcomeKind.ESCALATED),
    ],
)
def test_executed_non_refund_kinds(action, kind):
    assert outcome_for_record(record(ActionStatus.EXECUTED, action, None)).kind == kind


def test_pending_approval_is_sent_for_review_and_not_approved():
    outcome = outcome_for_record(
        record(ActionStatus.PENDING_APPROVAL, decision=Decision.NEEDS_APPROVAL)
    )
    assert outcome.kind == OutcomeKind.SENT_FOR_APPROVAL
    assert "isn't approved yet" in outcome.message


def test_escalation_pending_has_its_own_sentence():
    refund = outcome_for_record(record(ActionStatus.PENDING_APPROVAL)).message
    escalation = outcome_for_record(
        record(ActionStatus.PENDING_APPROVAL, ActionType.ESCALATE_TO_HUMAN, None)
    ).message
    assert refund != escalation


def test_failed_uses_the_fixed_sentence():
    outcome = outcome_for_record(record(ActionStatus.FAILED))
    assert (outcome.kind, outcome.message) == (OutcomeKind.FAILED, FAILED_MESSAGE)
    assert FAILED_MESSAGE == "I couldn't complete this, please contact DemoMart support."


@pytest.mark.parametrize("status", [ActionStatus.EXECUTING, ActionStatus.APPROVED, ActionStatus.PROPOSED])
def test_unfinished_states_promise_nothing(status):
    outcome = outcome_for_record(record(status))
    assert outcome.kind == OutcomeKind.IN_PROGRESS
    assert "can't confirm" in outcome.message


def test_rejected_has_a_plain_sentence():
    assert outcome_for_record(record(ActionStatus.REJECTED)).kind == OutcomeKind.REJECTED


def test_denied_uses_the_gateway_message_for_the_stored_codes():
    codes = (ReasonCode.CLAIM_WINDOW_EXPIRED,)
    outcome = outcome_for_record(
        record(ActionStatus.DENIED, codes=("CLAIM_WINDOW_EXPIRED",), decision=Decision.DENY)
    )
    assert outcome.kind == OutcomeKind.DENIED
    assert outcome.message == deny_message(codes)
    assert outcome.reason_codes == codes


# ---------- no reference ids, and the unavailable outcome ----------


@pytest.mark.parametrize("status", list(ActionStatus))
def test_no_message_contains_the_request_id_or_order_id(status):
    message = outcome_for_record(record(status, result={"status": "INITIATED"})).message
    assert str(RECORD_ID) not in message
    assert "DM-" not in message


def test_outcome_keeps_the_id_outside_the_message():
    assert outcome_for_record(record(ActionStatus.FAILED)).action_request_id == RECORD_ID


def test_unavailable_outcome_is_safe_and_has_no_row():
    outcome = unavailable_outcome()
    assert outcome.kind == OutcomeKind.UNAVAILABLE
    assert outcome.action_request_id is None
    assert "try again" in outcome.message
