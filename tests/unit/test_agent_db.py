"""Tests for the agent database functions, using SQLite in memory.

The Postgres-only parts (JSONB, the append-only trigger) are not covered here;
the partial unique index and all the counting rules are.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError, StatementError
from sqlalchemy.orm import Session

from services.agent.db import repository as repo
from services.agent.db.base import Base
from services.agent.db.models import ActionStatus, ApprovalStatus, AuditActor, AuditLogRecord
from services.agent.gateway.models import (
    ActionRequest,
    ActionType,
    Decision,
    GatewayDecision,
    ReasonCode,
    RequestReason,
)

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def session() -> Iterator[Session]:
    """A fresh in-memory database. SQLite has no schemas, so "agent" is dropped."""
    engine = create_engine("sqlite://").execution_options(schema_translate_map={"agent": None})
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        yield db


def refund(order_id: str = "DM-10001", amount: int = 100000, **changes) -> ActionRequest:
    """A NOT_RECEIVED refund request."""
    values = {
        "action_type": ActionType.REQUEST_REFUND,
        "order_id": order_id,
        "amount_paise": amount,
        "reason": RequestReason.NOT_RECEIVED,
    }
    return ActionRequest(**{**values, **changes})


def decide(request: ActionRequest, decision: Decision = Decision.EXECUTE) -> GatewayDecision:
    """A Gateway answer for the request (the key must match the request)."""
    return GatewayDecision(decision, (ReasonCode.OK,), request.idempotency_key())


def add(
    session: Session,
    request: ActionRequest,
    decision: Decision = Decision.EXECUTE,
    customer_id: int = 1,
    now: datetime = NOW,
):
    """Store a request with the given Gateway decision."""
    return repo.create_action_request(
        session, customer_id=customer_id, request=request, decision=decide(request, decision), now=now
    )


def executed(session: Session, request: ActionRequest, **kwargs):
    """Store a request and move it to EXECUTED."""
    record = add(session, request, **kwargs)
    return repo.set_status(session, record, ActionStatus.EXECUTED, NOW)


# ---------- creating requests ----------


@pytest.mark.parametrize(
    ("decision", "expected"),
    [
        (Decision.EXECUTE, ActionStatus.EXECUTING),
        (Decision.DENY, ActionStatus.DENIED),
        (Decision.NEEDS_APPROVAL, ActionStatus.PENDING_APPROVAL),
    ],
)
def test_first_status_follows_the_decision(session, decision, expected):
    assert add(session, refund(), decision).status == expected


def test_record_keeps_request_fields(session):
    request = refund(action_type=ActionType.RETRY_FAILED_REFUND, reason=None, refund_id=5)
    record = add(session, request)
    assert record.id is not None
    assert record.refund_id == "5"
    assert record.amount_paise == 100000
    assert record.reason_codes == ["OK"]
    assert record.idempotency_key == request.idempotency_key()


def test_reshipment_requires_amount(session):
    request = ActionRequest(
        action_type=ActionType.REQUEST_RESHIPMENT, order_id="DM-10001", reason="NOT_RECEIVED"
    )
    with pytest.raises(ValueError, match="amount_paise"):
        add(session, request)


@pytest.mark.parametrize("amount", [0, -5])
def test_non_positive_amount_is_refused(session, amount):
    with pytest.raises(ValueError, match="positive"):
        add(session, refund(amount=amount))


def test_decision_for_another_request_is_refused(session):
    other = decide(refund(order_id="DM-10002"))
    with pytest.raises(ValueError, match="does not belong"):
        repo.create_action_request(
            session, customer_id=1, request=refund(), decision=other, now=NOW
        )


def test_escalation_may_omit_order_and_amount(session):
    request = ActionRequest(action_type=ActionType.ESCALATE_TO_HUMAN, order_id=None)
    assert add(session, request, Decision.NEEDS_APPROVAL).order_id is None


# ---------- idempotency (partial unique index) ----------


def test_active_duplicate_is_blocked_by_the_database(session):
    add(session, refund())
    with pytest.raises(IntegrityError):
        add(session, refund())


def test_second_request_with_same_key_is_rejected_while_first_is_executing(session):
    first = add(session, refund())
    assert first.status == ActionStatus.EXECUTING
    assert repo.find_active_by_key(session, first.idempotency_key) is first
    with pytest.raises(IntegrityError):
        add(session, refund())


def _make_denied(session: Session) -> None:
    add(session, refund(), Decision.DENY)


def _make_rejected(session: Session) -> None:
    record = add(session, refund(), Decision.NEEDS_APPROVAL)
    repo.set_status(session, record, ActionStatus.REJECTED, NOW)


def _make_failed(session: Session) -> None:
    record = add(session, refund())
    repo.set_status(session, record, ActionStatus.FAILED, NOW)


@pytest.mark.parametrize("make_first", [_make_denied, _make_rejected, _make_failed])
def test_key_is_free_again_after_denied_rejected_or_failed(session, make_first):
    make_first(session)
    assert repo.find_active_by_key(session, refund().idempotency_key()) is None
    assert add(session, refund()).status == ActionStatus.EXECUTING


def test_find_active_by_key_returns_the_original(session):
    record = add(session, refund())
    assert repo.find_active_by_key(session, record.idempotency_key) is record


def test_find_active_by_key_ignores_denied(session):
    record = add(session, refund(), Decision.DENY)
    assert repo.find_active_by_key(session, record.idempotency_key) is None


def test_active_keys_for_order(session):
    live = add(session, refund("DM-10001"))
    add(session, refund("DM-10001", amount=5), Decision.DENY)
    add(session, refund("DM-10002"))
    assert repo.active_keys_for_order(session, "DM-10001") == {live.idempotency_key}


def _reship(order_id: str = "DM-10001", **changes) -> ActionRequest:
    return refund(order_id, action_type=ActionType.REQUEST_RESHIPMENT, **changes)


def test_active_remedies_lists_active_refunds_and_reshipments(session):
    add(session, refund(), Decision.NEEDS_APPROVAL)
    add(session, _reship(reason=RequestReason.OTHER))
    assert repo.active_remedies_for_order(session, "DM-10001") == (
        ("REQUEST_REFUND", "NOT_RECEIVED"),
        ("REQUEST_RESHIPMENT", "OTHER"),
    )


def test_active_remedies_include_executed_and_approved(session):
    executed(session, refund())
    approved = add(session, _reship(reason=RequestReason.OTHER), Decision.NEEDS_APPROVAL)
    repo.set_status(session, approved, ActionStatus.APPROVED, NOW)
    assert len(repo.active_remedies_for_order(session, "DM-10001")) == 2


@pytest.mark.parametrize("make_first", [_make_denied, _make_rejected, _make_failed])
def test_active_remedies_ignore_denied_rejected_and_failed(session, make_first):
    make_first(session)
    assert repo.active_remedies_for_order(session, "DM-10001") == ()


def test_active_remedies_ignore_retries_tickets_escalations_and_other_orders(session):
    add(session, refund(action_type=ActionType.RETRY_FAILED_REFUND, reason=None, refund_id=3))
    add(
        session,
        refund(action_type=ActionType.CREATE_COURIER_TICKET, amount=None, reason=None),
    )
    add(
        session,
        refund(action_type=ActionType.ESCALATE_TO_HUMAN, amount=None, reason=None),
        Decision.NEEDS_APPROVAL,
    )
    add(session, refund("DM-10002"))
    assert repo.active_remedies_for_order(session, "DM-10001") == ()


def test_active_remedies_can_exclude_one_request(session):
    own = add(session, refund(), Decision.NEEDS_APPROVAL)
    add(session, _reship(reason=RequestReason.OTHER))
    remedies = repo.active_remedies_for_order(session, "DM-10001", own.id)
    assert remedies == (("REQUEST_RESHIPMENT", "OTHER"),)


# ---------- status changes ----------


def test_allowed_moves(session):
    pending = add(session, refund("DM-1"), Decision.NEEDS_APPROVAL)
    repo.set_status(session, pending, ActionStatus.APPROVED, NOW)
    repo.set_status(session, pending, ActionStatus.EXECUTING, NOW)
    repo.set_status(session, pending, ActionStatus.EXECUTED, NOW)
    assert pending.status == ActionStatus.EXECUTED


@pytest.mark.parametrize(
    ("decision", "target"),
    [
        (Decision.DENY, ActionStatus.EXECUTED),  # a hard deny can never run
        (Decision.NEEDS_APPROVAL, ActionStatus.EXECUTED),  # must be approved first
        (Decision.NEEDS_APPROVAL, ActionStatus.EXECUTING),  # must be approved first
        (Decision.EXECUTE, ActionStatus.APPROVED),
    ],
)
def test_forbidden_moves(session, decision, target):
    record = add(session, refund(), decision)
    with pytest.raises(repo.InvalidTransitionError):
        repo.set_status(session, record, target, NOW)


def test_executed_is_final(session):
    record = executed(session, refund())
    with pytest.raises(repo.InvalidTransitionError):
        repo.set_status(session, record, ActionStatus.FAILED, NOW)


# ---------- 30-day auto total ----------


def test_total_counts_refunds_retries_and_reshipments(session):
    executed(session, refund("DM-1", 100000))
    executed(session, refund("DM-2", 20000, action_type=ActionType.RETRY_FAILED_REFUND, reason=None, refund_id=7))
    executed(session, refund("DM-3", 30000, action_type=ActionType.REQUEST_RESHIPMENT))
    assert repo.auto_executed_total_30d(session, 1, NOW) == 150000


def test_total_ignores_other_customers_unexecuted_and_approved(session):
    executed(session, refund("DM-1", 100000), customer_id=2)  # other customer
    add(session, refund("DM-3", 100000), Decision.DENY)
    failed = add(session, refund("DM-5", 100000))
    repo.set_status(session, failed, ActionStatus.FAILED, NOW)
    pending = add(session, refund("DM-6", 100000), Decision.NEEDS_APPROVAL)
    approved = add(session, refund("DM-4", 100000), Decision.NEEDS_APPROVAL)
    repo.set_status(session, approved, ActionStatus.APPROVED, NOW)
    repo.set_status(session, approved, ActionStatus.EXECUTING, NOW)
    repo.set_status(session, approved, ActionStatus.EXECUTED, NOW)  # reviewed, not "auto"
    assert pending.status == ActionStatus.PENDING_APPROVAL
    assert repo.auto_executed_total_30d(session, 1, NOW) == 0


def test_total_includes_in_flight_executing_rows(session):
    add(session, refund("DM-2", 100000))  # EXECUTING, no money confirmed yet
    executed(session, refund("DM-3", 40000))
    assert repo.auto_executed_total_30d(session, 1, NOW) == 140000


def test_total_can_exclude_one_request(session):
    keep = executed(session, refund("DM-1", 100000))
    leave_out = executed(session, refund("DM-2", 40000))
    assert repo.auto_executed_total_30d(session, 1, NOW) == 140000
    assert repo.auto_executed_total_30d(session, 1, NOW, exclude_action_id=leave_out.id) == 100000
    assert keep.id != leave_out.id


def test_claims_can_exclude_one_request(session):
    keep = executed(session, refund("DM-1"))
    leave_out = add(session, refund("DM-2"), Decision.NEEDS_APPROVAL)
    assert repo.prior_not_received_claims(session, 1, NOW) == 2
    assert repo.prior_not_received_claims(session, 1, NOW, exclude_action_id=leave_out.id) == 1
    assert repo.prior_not_received_claims(session, 1, NOW, exclude_action_id=keep.id) == 1


def test_active_keys_can_exclude_one_request(session):
    one = add(session, refund("DM-1"))
    two = add(session, refund("DM-1", amount=5))
    assert repo.active_keys_for_order(session, "DM-1") == {one.idempotency_key, two.idempotency_key}
    assert repo.active_keys_for_order(session, "DM-1", exclude_action_id=one.id) == {
        two.idempotency_key
    }


def test_total_ignores_courier_tickets(session):
    ticket = ActionRequest(action_type=ActionType.CREATE_COURIER_TICKET, order_id="DM-1", reason="x")
    executed(session, ticket)
    assert repo.auto_executed_total_30d(session, 1, NOW) == 0


def test_total_window_edges(session):
    executed(session, refund("DM-1", 100000), now=NOW - timedelta(days=31))  # too old
    executed(session, refund("DM-2", 70000), now=NOW - timedelta(days=29))
    assert repo.auto_executed_total_30d(session, 1, NOW) == 70000


# ---------- prior NOT_RECEIVED claims ----------


def test_rejected_claims_are_counted(session):
    record = add(session, refund("DM-1"), Decision.NEEDS_APPROVAL)
    repo.set_status(session, record, ActionStatus.REJECTED, NOW)
    assert repo.prior_not_received_claims(session, 1, NOW) == 1


def test_claims_count_pending_and_executed_but_not_denied_or_failed(session):
    add(session, refund("DM-1"), Decision.NEEDS_APPROVAL)  # pending
    executed(session, refund("DM-2"))
    add(session, refund("DM-3"), Decision.DENY)
    failed = add(session, refund("DM-4"))
    repo.set_status(session, failed, ActionStatus.FAILED, NOW)
    assert repo.prior_not_received_claims(session, 1, NOW) == 2


def test_claims_only_count_not_received_for_this_customer_in_window(session):
    executed(session, refund("DM-1", reason=RequestReason.DUPLICATE_CHARGE))
    executed(session, refund("DM-2"), customer_id=2)
    executed(session, refund("DM-3"), now=NOW - timedelta(days=91))
    executed(session, refund("DM-4"), now=NOW - timedelta(days=89))
    assert repo.prior_not_received_claims(session, 1, NOW) == 1


def test_reshipment_claims_count_too(session):
    executed(session, refund("DM-1", action_type=ActionType.REQUEST_RESHIPMENT))
    assert repo.prior_not_received_claims(session, 1, NOW) == 1


# ---------- approvals and audit log ----------


# ---------- M5-5a: execution fields, refused requests, stuck rows ----------


def test_create_action_request_keeps_the_new_fields(session):
    request = refund()
    record = repo.create_action_request(
        session,
        customer_id=1,
        request=request,
        decision=decide(request),
        now=NOW,
        session_id="s1",
        policy_config_hash="h" * 64,
        evidence={"order": {"id": "DM-10001"}},
        details={"amount_basis": "DELIVERED_ITEMS"},
    )
    session.expire_all()
    assert record.session_id == "s1"
    assert record.policy_config_hash == "h" * 64
    assert record.evidence == {"order": {"id": "DM-10001"}}
    assert record.details == {"amount_basis": "DELIVERED_ITEMS"}
    assert record.commerce_result is None and record.execution_error is None


def test_new_fields_are_optional(session):
    record = add(session, refund())
    assert record.session_id is None and record.evidence is None and record.details is None


def test_refused_request_is_a_denied_row_without_an_amount(session):
    record = repo.create_refused_request(
        session,
        customer_id=1,
        action_type=ActionType.REQUEST_REFUND,
        order_id="DM-10001",
        reason="DUPLICATE_CHARGE",
        refund_id=None,
        reason_codes=(ReasonCode.NOT_A_DUPLICATE_CHARGE,),
        now=NOW,
        session_id="s1",
    )
    assert record.status == ActionStatus.DENIED
    assert record.gateway_decision == Decision.DENY
    assert record.amount_paise is None
    assert record.reason_codes == ["NOT_A_DUPLICATE_CHARGE"]
    assert record.session_id == "s1"


def test_refused_reshipment_may_have_no_amount_but_a_live_one_may_not(session):
    repo.create_refused_request(
        session,
        customer_id=1,
        action_type=ActionType.REQUEST_RESHIPMENT,
        order_id="DM-10001",
        reason="DUPLICATE_CHARGE",
        refund_id=None,
        reason_codes=(ReasonCode.INVALID_REQUEST,),
        now=NOW,
    )
    with pytest.raises(ValueError):
        add(session, refund(action_type=ActionType.REQUEST_RESHIPMENT, amount=None))


def test_refused_request_never_holds_the_key(session):
    for _ in range(2):  # two identical refusals are both stored
        repo.create_refused_request(
            session,
            customer_id=1,
            action_type=ActionType.REQUEST_REFUND,
            order_id="DM-10001",
            reason="OTHER",
            refund_id=None,
            reason_codes=(ReasonCode.ALREADY_REFUNDED,),
            now=NOW,
        )
    assert repo.active_keys_for_order(session, "DM-10001") == frozenset()
    assert repo.active_remedies_for_order(session, "DM-10001") == ()


def test_set_execution_result_stores_result_and_error_without_changing_status(session):
    record = add(session, refund())
    repo.set_execution_result(
        session, record, commerce_result={"status": "INITIATED"}, execution_error=None, now=NOW
    )
    assert record.commerce_result == {"status": "INITIATED"}
    assert record.status == ActionStatus.EXECUTING
    repo.set_execution_result(
        session, record, commerce_result=None, execution_error="RESULT_UNKNOWN", now=NOW
    )
    assert record.commerce_result is None and record.execution_error == "RESULT_UNKNOWN"


def test_list_stuck_executing_finds_only_old_executing_rows(session):
    old = add(session, refund("DM-1"), now=NOW - timedelta(hours=2))
    add(session, refund("DM-2"), now=NOW - timedelta(minutes=1))  # too recent
    done = add(session, refund("DM-3"), now=NOW - timedelta(hours=2))
    repo.set_status(session, done, ActionStatus.EXECUTED, NOW - timedelta(hours=1))
    add(session, refund("DM-4"), Decision.NEEDS_APPROVAL, now=NOW - timedelta(hours=2))
    stuck = repo.list_stuck_executing(session, NOW - timedelta(minutes=30))
    assert [r.id for r in stuck] == [old.id]


def test_list_stuck_executing_is_oldest_first_and_limited(session):
    newer = add(session, refund("DM-1"), now=NOW - timedelta(hours=1))
    older = add(session, refund("DM-2"), now=NOW - timedelta(hours=3))
    both = repo.list_stuck_executing(session, NOW)
    assert [r.id for r in both] == [older.id, newer.id]
    assert [r.id for r in repo.list_stuck_executing(session, NOW, limit=1)] == [older.id]


def test_create_approval_keeps_the_case_summary(session):
    pending = add(session, refund(), Decision.NEEDS_APPROVAL)
    approval = repo.create_approval(session, pending, NOW, "Order: DM-10001.")
    assert approval.case_summary == "Order: DM-10001."
    other = add(session, refund("DM-2"), Decision.NEEDS_APPROVAL)
    assert repo.create_approval(session, other, NOW).case_summary is None


def test_create_approval_for_pending_request(session):
    record = add(session, refund(), Decision.NEEDS_APPROVAL)
    approval = repo.create_approval(session, record, NOW)
    assert approval.status == ApprovalStatus.PENDING
    assert approval.decided_by is None


def test_approval_only_for_pending_requests(session):
    record = add(session, refund(), Decision.DENY)
    with pytest.raises(repo.InvalidTransitionError):
        repo.create_approval(session, record, NOW)


def test_one_approval_per_request(session):
    record = add(session, refund(), Decision.NEEDS_APPROVAL)
    repo.create_approval(session, record, NOW)
    with pytest.raises(IntegrityError):
        repo.create_approval(session, record, NOW)


def test_append_audit(session):
    row = repo.append_audit(
        session, actor=AuditActor.AGENT, event="action_proposed", entity="action_request:1", now=NOW
    )
    assert row.id is not None
    assert row.payload == {}
    assert row.actor == AuditActor.AGENT
    assert row.session_id is None
    assert row.action_request_id is None


def test_append_audit_with_links(session):
    record = add(session, refund())
    row = repo.append_audit(
        session,
        actor=AuditActor.GATEWAY,
        event="gateway_decided",
        entity=f"action_request:{record.id}",
        payload={"decision": "EXECUTE", "reason_codes": ["OK"], "amount_paise": 100000},
        now=NOW,
        action_request_id=record.id,
        session_id="s-1",
        turn_id="t-1",
        customer_id=1,
    )
    assert (row.action_request_id, row.session_id, row.turn_id, row.customer_id) == (
        record.id,
        "s-1",
        "t-1",
        1,
    )
    assert row.payload["amount_paise"] == 100000


@pytest.mark.parametrize("actor", ["agent", "gateway", "executor", "ops", "system"])
def test_all_five_actors_are_accepted(session, actor):
    row = repo.append_audit(session, actor=actor, event="e", entity="x:1", now=NOW)
    assert row.actor == AuditActor(actor)


def test_unknown_actor_is_rejected(session):
    with pytest.raises(ValueError):
        repo.append_audit(session, actor="hacker", event="e", entity="x:1", now=NOW)


def test_database_rejects_unknown_actor_too(session):
    session.add(AuditLogRecord(actor="hacker", event="e", entity="x:1", payload={}, ts=NOW))
    with pytest.raises(StatementError):  # IntegrityError from the CHECK is a StatementError
        session.flush()


def test_list_audit_by_session_is_newest_last_and_limited(session):
    for minute in range(5):
        repo.append_audit(
            session,
            actor=AuditActor.AGENT,
            event=f"e{minute}",
            entity="x:1",
            now=NOW + timedelta(minutes=minute),
            session_id="s-1",
        )
    repo.append_audit(
        session, actor=AuditActor.SYSTEM, event="other", entity="x:2", now=NOW, session_id="s-2"
    )
    events = [row.event for row in repo.list_audit_by_session(session, "s-1")]
    assert events == ["e0", "e1", "e2", "e3", "e4"]
    last_three = [row.event for row in repo.list_audit_by_session(session, "s-1", limit=3)]
    assert last_three == ["e2", "e3", "e4"]
    assert repo.list_audit_by_session(session, "nobody") == []
