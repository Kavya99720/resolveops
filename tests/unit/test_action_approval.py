"""Tests for ActionService.approve and reject (M5-5b): fake Commerce (MockTransport) + SQLite agent DB.

Rules under test: a human may waive REVIEW reasons only; the proposal is rebuilt from fresh
evidence on approve; a hard DENY or a changed fact blocks; the Commerce write happens after the
decision is committed; nothing happens twice.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import datetime, timedelta, timezone

import pytest
from fake_shop import (
    ORDER_ID,
    Shop,
    make_commerce,
    make_db,
    refund_json,
    shipment_json,
)
from sqlalchemy import select
from sqlalchemy.orm import Session

from services.agent.actions.evidence import EvidenceBuilder
from services.agent.actions.executor import Executor
from services.agent.actions.outcome import OutcomeKind
from services.agent.actions.proposals import ProposalInput
from services.agent.actions.service import ActionService
from services.agent.db import repository as repo
from services.agent.db.models import (
    ActionRequestRecord,
    ActionStatus,
    ApprovalRecord,
    ApprovalStatus,
)
from services.agent.gateway.messages import message_for
from services.agent.gateway.models import (
    ActionRequest,
    ActionType,
    Decision,
    GatewayDecision,
    ReasonCode,
    RequestReason,
)

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
SESSION, TURN = "sess-1", "turn-1"
OPS = "ops-user-1"


@pytest.fixture
def shop() -> Shop:
    return Shop()


@pytest.fixture
def db() -> Iterator[Session]:
    yield from make_db()


@pytest.fixture
def make_service(shop, cfg) -> Iterator[Callable[[Callable[[], datetime]], ActionService]]:
    """Build a service whose clock is the one given (evidence, executor and service share it)."""
    clients = []

    def build(clock: Callable[[], datetime]) -> ActionService:
        evidence_client, executor_client = make_commerce(shop), make_commerce(shop)
        clients.extend([evidence_client, executor_client])
        return ActionService(
            EvidenceBuilder(evidence_client, cfg, clock=clock),
            Executor(executor_client, clock),
            cfg,
            clock,
        )

    yield build
    for client in clients:
        client.close()


@pytest.fixture
def service(make_service) -> ActionService:
    return make_service(lambda: NOW)


def refund(reason: RequestReason = RequestReason.OTHER) -> ProposalInput:
    return ProposalInput(action_type=ActionType.REQUEST_REFUND, order_id=ORDER_ID, reason=reason)


def reshipment(reason: RequestReason = RequestReason.NOT_RECEIVED) -> ProposalInput:
    return ProposalInput(
        action_type=ActionType.REQUEST_RESHIPMENT, order_id=ORDER_ID, reason=reason
    )


def far_delivery() -> dict:
    """A delivery 5000 m from the address: NOT_RECEIVED claims then need a human (GPS_MISMATCH)."""
    shipment = shipment_json()
    shipment["events"][0]["gps_mismatch_m"] = 5000
    return shipment


def submit(service: ActionService, db: Session, proposal: ProposalInput):
    return service.submit(db, SESSION, TURN, 1, proposal)


def the_approval(db: Session) -> ApprovalRecord:
    return db.scalars(select(ApprovalRecord)).one()


def the_row(db: Session) -> ActionRequestRecord:
    return db.scalars(select(ActionRequestRecord).order_by(ActionRequestRecord.id)).first()


def audit_pairs(db: Session) -> list[tuple[str, str]]:
    return [(str(r.actor), r.event) for r in repo.list_audit_by_session(db, SESSION)]


def pending(service: ActionService, db: Session, proposal: ProposalInput) -> int:
    """Submit a proposal that needs a human and return the approval id."""
    outcome = submit(service, db, proposal)
    assert outcome.kind == OutcomeKind.SENT_FOR_APPROVAL
    return the_approval(db).id


def assert_blocked(db: Session, shop: Shop, outcome, code: str) -> None:
    approval, row = the_approval(db), the_row(db)
    assert outcome.kind == OutcomeKind.REJECTED
    assert (approval.status, row.status) == (ApprovalStatus.REJECTED, ActionStatus.REJECTED)
    assert approval.note.startswith("BLOCKED_BY_GATEWAY")
    assert code in approval.note
    assert approval.decided_by == OPS and approval.decided_at is not None
    assert audit_pairs(db)[-1] == ("gateway", "APPROVAL_BLOCKED")
    assert shop.writes == []


# ---------- approve: happy paths ----------


def test_approve_runs_a_refund(db, shop, service):
    approval_id = pending(service, db, refund())
    outcome = service.approve(db, approval_id, OPS, "looks fine")
    approval, row = the_approval(db), the_row(db)
    assert outcome.kind == OutcomeKind.REFUND_INITIATED
    assert (approval.status, approval.decided_by, approval.note) == (
        ApprovalStatus.APPROVED,
        OPS,
        "looks fine",
    )
    assert approval.decided_at is not None
    assert (row.status, row.gateway_decision) == (ActionStatus.EXECUTED, Decision.NEEDS_APPROVAL)
    assert row.amount_paise == 149900
    (write,) = shop.writes_to("/refunds")
    assert write["key"] == row.idempotency_key
    assert write["body"]["amount_paise"] == 149900
    assert audit_pairs(db)[-3:] == [
        ("gateway", "APPROVAL_REQUESTED"),
        ("ops", "APPROVAL_APPROVED"),
        ("executor", "EXECUTION_SUCCEEDED"),
    ]


def test_approve_runs_a_reshipment_with_items_from_fresh_evidence(db, shop, service):
    shop.shipments = [far_delivery()]
    approval_id = pending(service, db, reshipment())
    outcome = service.approve(db, approval_id, OPS)
    assert outcome.kind == OutcomeKind.RESHIPMENT_CREATED
    assert the_row(db).status == ActionStatus.EXECUTED
    (write,) = shop.writes_to("/reshipments")
    assert write["body"]["items"] == [{"sku": "EAR-101", "qty": 1}]


def test_approve_audit_has_no_note_text(db, service):
    approval_id = pending(service, db, refund())
    service.approve(db, approval_id, OPS, "secret reviewer words")
    for entry in repo.list_audit_by_session(db, SESSION):
        assert "secret reviewer words" not in str(entry.payload)


def test_the_commerce_write_happens_after_the_decision_is_committed(db, shop, service):
    approval_id = pending(service, db, refund())
    seen: list[tuple[ActionStatus, ApprovalStatus, bool]] = []

    def at_write() -> None:
        seen.append((the_row(db).status, the_approval(db).status, not db.new and not db.dirty))

    shop.on_write = at_write
    service.approve(db, approval_id, OPS)
    assert seen == [(ActionStatus.EXECUTING, ApprovalStatus.APPROVED, True)]


# ---------- approve: repeats and wrong states ----------


def test_double_approve_is_a_no_op(db, shop, service):
    approval_id = pending(service, db, refund())
    first = service.approve(db, approval_id, OPS)
    second = service.approve(db, approval_id, "ops-user-2", "again")
    assert second.kind == first.kind == OutcomeKind.REFUND_INITIATED
    assert second.message == first.message
    assert len(shop.writes) == 1
    assert the_approval(db).decided_by == OPS  # the first decision stands
    assert audit_pairs(db)[-1] == ("ops", "APPROVAL_REPEAT_IGNORED")


def test_approve_after_reject_does_nothing(db, shop, service):
    approval_id = pending(service, db, refund())
    service.reject(db, approval_id, OPS)
    outcome = service.approve(db, approval_id, OPS)
    assert outcome.kind == OutcomeKind.REJECTED
    assert shop.writes == []
    assert the_row(db).status == ActionStatus.REJECTED
    assert audit_pairs(db)[-1] == ("ops", "APPROVAL_REPEAT_IGNORED")


def test_pending_approval_on_an_action_that_is_not_waiting_does_not_execute(db, shop, service):
    approval_id = pending(service, db, refund())
    row = the_row(db)
    row.status = ActionStatus.REJECTED  # a broken state, written straight into the row
    db.commit()
    outcome = service.approve(db, approval_id, OPS)
    assert outcome.kind == OutcomeKind.REJECTED
    assert shop.writes == []
    assert the_approval(db).status == ApprovalStatus.PENDING
    assert audit_pairs(db)[-1] == ("system", "APPROVAL_STATE_MISMATCH")


def test_unknown_approval_raises_lookup_error(db, service):
    with pytest.raises(LookupError):
        service.approve(db, 999, OPS)
    with pytest.raises(LookupError):
        service.reject(db, 999, OPS)


# ---------- approve: blocked by fresh evidence ----------


def test_refund_that_now_exists_in_commerce_blocks(db, shop, service):
    approval_id = pending(service, db, refund())
    shop.refunds = [refund_json(7, "INITIATED", 149900)]  # someone refunded it meanwhile
    outcome = service.approve(db, approval_id, OPS, "please")
    assert_blocked(db, shop, outcome, "ALREADY_REFUNDED")
    assert outcome.reason_codes == (ReasonCode.ALREADY_REFUNDED,)
    assert "please" in the_approval(db).note


def test_order_no_longer_delivered_blocks(db, shop, service):
    shop.shipments = [far_delivery()]
    approval_id = pending(service, db, refund(RequestReason.NOT_RECEIVED))
    shipment = shop.shipments[0]
    shipment["status"], shipment["events"] = "IN_TRANSIT", []
    outcome = service.approve(db, approval_id, OPS)
    assert_blocked(db, shop, outcome, "NO_DELIVERY_EVENT")


def test_changed_amount_blocks(db, shop, service):
    approval_id = pending(service, db, refund())
    shop.payments = [{**shop.payments[0], "amount_paise": 120000}]  # less was captured now
    outcome = service.approve(db, approval_id, OPS)
    assert_blocked(db, shop, outcome, "APPROVAL_AMOUNT_CHANGED")
    assert the_row(db).amount_paise == 149900  # the stored amount is never rewritten


def test_changed_items_block_a_reshipment(db, shop, service):
    shop.shipments = [far_delivery()]
    approval_id = pending(service, db, reshipment())
    shop.orders[ORDER_ID]["items"][0]["sku"] = "EAR-102"  # same price, other item
    outcome = service.approve(db, approval_id, OPS)
    assert_blocked(db, shop, outcome, "APPROVAL_ITEMS_CHANGED")


def test_a_gateway_hard_deny_cannot_be_overridden_by_a_human(db, shop, service):
    shop.shipments = [far_delivery()]
    approval_id = pending(service, db, reshipment())
    # Another remedy for the same order and reason became active since (written straight to the DB).
    other = ActionRequest(ActionType.REQUEST_REFUND, ORDER_ID, 149900, "NOT_RECEIVED")
    repo.create_action_request(
        db,
        customer_id=1,
        request=other,
        decision=GatewayDecision(Decision.EXECUTE, (ReasonCode.OK,), other.idempotency_key()),
        now=NOW,
        session_id=SESSION,
    )
    db.commit()
    outcome = service.approve(db, approval_id, OPS, "I insist")
    assert_blocked(db, shop, outcome, "REMEDY_ALREADY_EXISTS")
    assert outcome.reason_codes == (ReasonCode.REMEDY_ALREADY_EXISTS,)


def test_a_delay_in_review_does_not_expire_a_valid_claim(db, shop, make_service):
    shop.shipments = [far_delivery()]  # delivered 2026-11-18; the window is 7 days
    approval_id = pending(make_service(lambda: NOW), db, reshipment())
    later = make_service(lambda: NOW + timedelta(days=30))  # ops approves a month later
    outcome = later.approve(db, approval_id, OPS)
    assert outcome.kind == OutcomeKind.RESHIPMENT_CREATED
    assert len(shop.writes_to("/reshipments")) == 1


# ---------- escalation ----------


def test_escalation_approval_only_acknowledges(db, shop, service):
    proposal = ProposalInput(action_type=ActionType.ESCALATE_TO_HUMAN)
    assert submit(service, db, proposal).kind == OutcomeKind.SENT_FOR_APPROVAL
    approval_id = the_approval(db).id
    shop.paths.clear()
    outcome = service.approve(db, approval_id, OPS)
    assert outcome.kind == OutcomeKind.ESCALATED
    assert (the_approval(db).status, the_row(db).status) == (
        ApprovalStatus.APPROVED,
        ActionStatus.EXECUTED,
    )
    assert shop.paths == [] and shop.writes == []  # no Commerce call at all


# ---------- Commerce outage ----------


def test_outage_on_approve_changes_nothing(db, shop, service):
    approval_id = pending(service, db, refund())
    shop.down = True
    outcome = service.approve(db, approval_id, OPS)
    assert outcome.kind == OutcomeKind.UNAVAILABLE
    assert (the_approval(db).status, the_row(db).status) == (
        ApprovalStatus.PENDING,
        ActionStatus.PENDING_APPROVAL,
    )
    assert the_approval(db).decided_by is None
    assert audit_pairs(db)[-1] == ("system", "EVIDENCE_UNAVAILABLE")
    db.rollback()
    assert audit_pairs(db)[-1] == ("system", "EVIDENCE_UNAVAILABLE")  # it was committed
    shop.down = False
    assert service.approve(db, approval_id, OPS).kind == OutcomeKind.REFUND_INITIATED


# ---------- reject ----------


def test_reject_makes_no_commerce_call(db, shop, service):
    approval_id = pending(service, db, refund())
    shop.paths.clear()
    outcome = service.reject(db, approval_id, OPS, "not convinced")
    approval, row = the_approval(db), the_row(db)
    assert outcome.kind == OutcomeKind.REJECTED
    assert (approval.status, approval.decided_by, approval.note) == (
        ApprovalStatus.REJECTED,
        OPS,
        "not convinced",
    )
    assert row.status == ActionStatus.REJECTED
    assert shop.paths == [] and shop.writes == []
    assert audit_pairs(db)[-1] == ("ops", "APPROVAL_REJECTED")


def test_reject_works_during_a_commerce_outage(db, shop, service):
    approval_id = pending(service, db, refund())
    shop.down = True
    assert service.reject(db, approval_id, OPS).kind == OutcomeKind.REJECTED


def test_second_reject_is_a_no_op(db, service):
    approval_id = pending(service, db, refund())
    service.reject(db, approval_id, OPS)
    service.reject(db, approval_id, "ops-user-2")
    assert the_approval(db).decided_by == OPS
    assert audit_pairs(db)[-1] == ("ops", "APPROVAL_REPEAT_IGNORED")


# ---------- validation ----------


@pytest.mark.parametrize("who", ["", "   ", "x" * 61])
@pytest.mark.parametrize("action", ["approve", "reject"])
def test_bad_decided_by_raises_and_changes_nothing(db, shop, service, who, action):
    approval_id = pending(service, db, refund())
    before = len(audit_pairs(db))
    with pytest.raises(ValueError):
        getattr(service, action)(db, approval_id, who)
    assert the_approval(db).status == ApprovalStatus.PENDING
    assert len(audit_pairs(db)) == before
    assert shop.writes == []


@pytest.mark.parametrize("action", ["approve", "reject"])
def test_long_note_raises_and_changes_nothing(db, shop, service, action):
    approval_id = pending(service, db, refund())
    with pytest.raises(ValueError):
        getattr(service, action)(db, approval_id, OPS, "n" * 501)
    assert the_approval(db).status == ApprovalStatus.PENDING
    assert shop.writes == []


def test_the_longest_allowed_label_and_note_are_accepted(db, service):
    approval_id = pending(service, db, refund())
    service.approve(db, approval_id, "a" * 60, "n" * 500)
    approval = the_approval(db)
    assert approval.decided_by == "a" * 60 and approval.note == "n" * 500


# ---------- wording ----------


def test_already_refunded_sentence_does_not_say_completed():
    sentence = message_for(ReasonCode.ALREADY_REFUNDED)
    assert "completed" not in sentence.lower()
    assert sentence == "A refund for this order has already been started."
