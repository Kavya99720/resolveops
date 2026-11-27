"""Tests for ActionService.submit: a fake Commerce (MockTransport) and the SQLite agent DB.

approve() and reject() are M5-5b and are not tested here.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from datetime import datetime, timezone

import pytest
from fake_shop import ORDER_ID, OTHER_ORDER_ID, Shop, make_commerce, make_db, shipment_json
from sqlalchemy import select
from sqlalchemy.orm import Session

from services.agent.actions.evidence import EvidenceBuilder
from services.agent.actions.executor import Executor
from services.agent.actions.outcome import OutcomeKind
from services.agent.actions.proposals import ProposalInput
from services.agent.actions.service import (
    ActionService,
    evidence_snapshot,
    policy_config_hash,
)
from services.agent.db import repository as repo
from services.agent.db.models import ActionRequestRecord, ActionStatus, ApprovalRecord
from services.agent.gateway.messages import deny_message
from services.agent.gateway.models import (
    ActionType,
    Decision,
    Evidence,
    ReasonCode,
    RequestReason,
)

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
SESSION, TURN = "sess-1", "turn-1"


@pytest.fixture
def shop() -> Shop:
    return Shop()


@pytest.fixture
def db() -> Iterator[Session]:
    yield from make_db()


@pytest.fixture
def builder(shop, cfg) -> Iterator[EvidenceBuilder]:
    commerce = make_commerce(shop)
    yield EvidenceBuilder(commerce, cfg, clock=lambda: NOW)
    commerce.close()


@pytest.fixture
def service(builder, shop, cfg) -> Iterator[ActionService]:
    commerce = make_commerce(shop)
    yield ActionService(builder, Executor(commerce, lambda: NOW), cfg, lambda: NOW)
    commerce.close()


def refund(reason: RequestReason = RequestReason.NOT_RECEIVED, **changes) -> ProposalInput:
    values = {"action_type": ActionType.REQUEST_REFUND, "order_id": ORDER_ID, "reason": reason}
    return ProposalInput(**{**values, **changes})


def submit(service: ActionService, db: Session, proposal: ProposalInput, customer_id: int = 1):
    return service.submit(db, SESSION, TURN, customer_id, proposal)


def rows(db: Session) -> list[ActionRequestRecord]:
    return list(db.scalars(select(ActionRequestRecord).order_by(ActionRequestRecord.id)))


def audit(db: Session) -> list:
    return repo.list_audit_by_session(db, SESSION)


def audit_pairs(db: Session) -> list[tuple[str, str]]:
    return [(str(r.actor), r.event) for r in audit(db)]


# ---------- EXECUTE ----------


def test_execute_runs_the_refund_and_stores_the_row(db, shop, service):
    outcome = submit(service, db, refund())
    (row,) = rows(db)
    assert outcome.kind == OutcomeKind.REFUND_INITIATED
    assert (row.status, row.gateway_decision) == (ActionStatus.EXECUTED, Decision.EXECUTE)
    assert row.amount_paise == 149900
    assert row.reason_codes == ["OK"]
    assert row.commerce_result["status"] == "INITIATED"
    assert (row.customer_id, row.session_id, row.turn_id) == (1, SESSION, TURN)
    assert row.details["amount_basis"] == "DELIVERED_ITEMS"
    (write,) = shop.writes_to("/refunds")
    assert write["key"] == row.idempotency_key


def test_execute_row_is_stored_as_executing_before_the_commerce_write(db, shop, service):
    seen: list[tuple[ActionStatus, bool]] = []

    def at_write() -> None:
        row = rows(db)[0]
        seen.append((row.status, not db.new and not db.dirty))

    shop.on_write = at_write
    submit(service, db, refund())
    assert seen == [(ActionStatus.EXECUTING, True)]


def test_execute_audit_events_in_order_with_links(db, service):
    submit(service, db, refund())
    assert audit_pairs(db) == [
        ("agent", "PROPOSAL_RECEIVED"),
        ("gateway", "GATEWAY_DECIDED"),
        ("gateway", "EXECUTION_QUEUED"),
        ("executor", "EXECUTION_SUCCEEDED"),
    ]
    row = rows(db)[0]
    for entry in audit(db):
        assert (entry.session_id, entry.turn_id, entry.customer_id) == (SESSION, TURN, 1)
    assert [e.action_request_id for e in audit(db)] == [None, row.id, row.id, row.id]


def test_stored_policy_hash_and_evidence_snapshot(db, service, cfg):
    submit(service, db, refund())
    row = rows(db)[0]
    assert row.policy_config_hash == policy_config_hash(cfg)
    assert len(row.policy_config_hash) == 64
    assert row.evidence["order"]["id"] == ORDER_ID
    assert row.evidence["order"]["total_paise"] == 149900
    text = json.dumps(row.evidence).lower()
    for private in ("earbuds", "swiftkart", "customer address", "dmx0000001"):
        assert private not in text  # no product names, courier names, places or tracking numbers


def test_evidence_snapshot_is_plain_json():
    snapshot = evidence_snapshot(Evidence(session_customer_id=1, order=None))
    assert json.loads(json.dumps(snapshot)) == snapshot


def test_policy_hash_changes_when_a_limit_changes(cfg):
    assert policy_config_hash(cfg) != policy_config_hash(replace(cfg, auto_limit_per_action_paise=1))


# ---------- NEEDS_APPROVAL ----------


def test_needs_approval_stores_a_pending_row_and_an_approval(db, shop, service):
    outcome = submit(service, db, refund(RequestReason.OTHER))
    (row,) = rows(db)
    (approval,) = db.scalars(select(ApprovalRecord)).all()
    assert outcome.kind == OutcomeKind.SENT_FOR_APPROVAL
    assert (row.status, row.gateway_decision) == (ActionStatus.PENDING_APPROVAL, Decision.NEEDS_APPROVAL)
    assert row.reason_codes == ["REASON_NEEDS_REVIEW"]
    assert approval.action_request_id == row.id
    assert approval.status == "PENDING" and approval.decided_by is None
    assert "Order: DM-10001" in approval.case_summary
    assert shop.writes == []


def test_needs_approval_audit_events(db, service):
    submit(service, db, refund(RequestReason.OTHER))
    assert audit_pairs(db) == [
        ("agent", "PROPOSAL_RECEIVED"),
        ("gateway", "GATEWAY_DECIDED"),
        ("gateway", "APPROVAL_REQUESTED"),
    ]


def test_case_summary_has_no_personal_data(db, service):
    submit(service, db, refund(RequestReason.OTHER))
    summary = db.scalars(select(ApprovalRecord)).one().case_summary.lower()
    for private in ("earbuds", "swiftkart", "customer address", "dmx0000001", "@"):
        assert private not in summary


# ---------- DENY ----------


def test_gateway_deny_stores_a_denied_row(db, shop, service):
    shop.shipments = [shipment_json("2026-10-01T10:00:00+00:00")]  # delivered long ago
    outcome = submit(service, db, refund())
    (row,) = rows(db)
    assert outcome.kind == OutcomeKind.DENIED
    assert (row.status, row.gateway_decision) == (ActionStatus.DENIED, Decision.DENY)
    assert row.reason_codes == ["CLAIM_WINDOW_EXPIRED"]
    assert row.amount_paise == 149900
    assert outcome.message == deny_message((ReasonCode.CLAIM_WINDOW_EXPIRED,))
    assert shop.writes == []
    assert audit_pairs(db) == [
        ("agent", "PROPOSAL_RECEIVED"),
        ("gateway", "GATEWAY_DECIDED"),
        ("gateway", "ACTION_DENIED"),
    ]


def test_builder_refusal_still_stores_a_denied_row_and_audit(db, shop, service):
    outcome = submit(service, db, refund(RequestReason.DUPLICATE_CHARGE))  # only one payment
    (row,) = rows(db)
    assert outcome.kind == OutcomeKind.DENIED
    assert row.status == ActionStatus.DENIED
    assert row.amount_paise is None
    assert row.reason_codes == ["NOT_A_DUPLICATE_CHARGE"]
    assert (row.customer_id, row.session_id, row.turn_id) == (1, SESSION, TURN)
    assert shop.writes == []
    assert audit_pairs(db) == [
        ("agent", "PROPOSAL_RECEIVED"),
        ("gateway", "PROPOSAL_REFUSED"),
        ("gateway", "ACTION_DENIED"),
    ]


def test_refused_reshipment_without_an_amount_can_be_stored(db, service):
    proposal = ProposalInput(
        action_type=ActionType.REQUEST_RESHIPMENT,
        order_id=ORDER_ID,
        reason=RequestReason.DUPLICATE_CHARGE,
    )
    outcome = submit(service, db, proposal)
    (row,) = rows(db)
    assert outcome.kind == OutcomeKind.DENIED
    assert (row.status, row.amount_paise, row.reason_codes) == (
        ActionStatus.DENIED,
        None,
        ["INVALID_REQUEST"],
    )


def test_another_customers_order_looks_exactly_like_a_missing_one(db, shop, service):
    other = submit(service, db, refund(order_id=OTHER_ORDER_ID))
    missing = submit(service, db, refund(order_id="DM-99999"))
    assert other.message == missing.message
    assert other.reason_codes == missing.reason_codes == (ReasonCode.ORDER_NOT_FOUND,)
    assert shop.writes == []
    foreign_row = rows(db)[0]
    assert foreign_row.evidence["order"] is None  # nothing about the other customer's order is kept


# ---------- duplicates ----------


def reshipment(reason: RequestReason = RequestReason.NOT_RECEIVED) -> ProposalInput:
    return ProposalInput(
        action_type=ActionType.REQUEST_RESHIPMENT, order_id=ORDER_ID, reason=reason
    )


def test_repeat_returns_the_original_outcome_and_runs_nothing_twice(db, shop, service):
    first = submit(service, db, reshipment())
    second = submit(service, db, reshipment())
    assert len(rows(db)) == 1
    assert len(shop.writes) == 1
    assert second.kind == first.kind == OutcomeKind.RESHIPMENT_CREATED
    assert second.message == first.message
    assert second.action_request_id == first.action_request_id
    assert ("system", "DUPLICATE_RETURNED") in audit_pairs(db)


def test_repeat_of_an_executed_refund_is_denied_because_nothing_is_left_to_refund(db, shop, service):
    """Current behaviour: once Commerce shows the refund, the builder's amount is 0, so it never
    reaches the key check. Noted for review; no second refund is ever made."""
    submit(service, db, refund())
    again = submit(service, db, refund())
    assert again.kind == OutcomeKind.DENIED
    assert again.reason_codes == (ReasonCode.ALREADY_REFUNDED,)
    assert len(shop.writes_to("/refunds")) == 1


def test_repeat_of_a_pending_request_returns_the_pending_outcome(db, service):
    first = submit(service, db, refund(RequestReason.OTHER))
    second = submit(service, db, refund(RequestReason.OTHER))
    assert len(rows(db)) == 1
    assert len(db.scalars(select(ApprovalRecord)).all()) == 1
    assert second.kind == first.kind == OutcomeKind.SENT_FOR_APPROVAL
    assert audit_pairs(db)[-1] == ("system", "DUPLICATE_RETURNED")


def test_concurrent_insert_returns_the_original(db, shop, builder, service):
    first = submit(service, db, reshipment())

    class Blind:
        """An evidence builder that read the keys just BEFORE the other request committed."""

        def build(self, session, customer_id, order_id):
            evidence = builder.build(session, customer_id, order_id)
            return replace(evidence, existing_idempotency_keys=frozenset(), active_remedies=())

    racing = ActionService(Blind(), service._executor, service._config, lambda: NOW)
    second = racing.submit(db, SESSION, "turn-2", 1, reshipment())
    assert len(rows(db)) == 1  # the unique index stopped the second insert
    assert len(shop.writes) == 1
    assert second.action_request_id == first.action_request_id
    assert second.kind == first.kind
    assert audit_pairs(db)[-1] == ("system", "DUPLICATE_RETURNED")


def test_a_denied_request_can_be_asked_again(db, shop, service):
    shop.shipments = [shipment_json("2026-10-01T10:00:00+00:00")]
    submit(service, db, refund())
    shop.shipments = [shipment_json()]  # now the delivery is recent
    again = submit(service, db, refund())
    assert again.kind == OutcomeKind.REFUND_INITIATED
    assert [r.status for r in rows(db)] == [ActionStatus.DENIED, ActionStatus.EXECUTED]


# ---------- Commerce outage while building evidence ----------


def test_outage_stores_only_an_audit_row_and_gives_a_safe_outcome(db, shop, service):
    shop.down = True
    outcome = submit(service, db, refund())
    assert outcome.kind == OutcomeKind.UNAVAILABLE
    assert outcome.action_request_id is None
    assert rows(db) == []
    assert audit_pairs(db) == [("agent", "PROPOSAL_RECEIVED"), ("system", "EVIDENCE_UNAVAILABLE")]
    assert audit(db)[-1].payload["error"] == "CommerceUnavailable"


def test_outage_does_not_lose_the_audit_row(db, shop, service):
    shop.down = True
    submit(service, db, refund())
    db.rollback()  # nothing else is pending: the audit rows were committed
    assert len(audit(db)) == 2


def test_after_an_outage_the_same_request_can_be_made_again(db, shop, service):
    shop.down = True
    submit(service, db, refund())
    shop.down = False
    assert submit(service, db, refund()).kind == OutcomeKind.REFUND_INITIATED


# ---------- other action types ----------


def test_courier_ticket_executes(db, shop, service):
    proposal = ProposalInput(action_type=ActionType.CREATE_COURIER_TICKET, order_id=ORDER_ID)
    outcome = submit(service, db, proposal)
    assert outcome.kind == OutcomeKind.TICKET_CREATED
    assert len(shop.writes_to("/courier-tickets")) == 1


def test_reshipment_stores_items_and_executes(db, shop, service):
    proposal = ProposalInput(
        action_type=ActionType.REQUEST_RESHIPMENT,
        order_id=ORDER_ID,
        reason=RequestReason.NOT_RECEIVED,
    )
    outcome = submit(service, db, proposal)
    (row,) = rows(db)
    assert outcome.kind == OutcomeKind.RESHIPMENT_CREATED
    assert row.details["items"] == [["EAR-101", 1]]
    assert row.amount_paise == 149900
    (write,) = shop.writes_to("/reshipments")
    assert write["body"]["items"] == [{"sku": "EAR-101", "qty": 1}]


def test_second_remedy_for_the_same_reason_is_denied(db, shop, service):
    submit(service, db, refund())
    reship = ProposalInput(
        action_type=ActionType.REQUEST_RESHIPMENT,
        order_id=ORDER_ID,
        reason=RequestReason.NOT_RECEIVED,
    )
    outcome = submit(service, db, reship)
    assert outcome.kind == OutcomeKind.DENIED
    assert ReasonCode.REMEDY_ALREADY_EXISTS in outcome.reason_codes
    assert shop.writes_to("/reshipments") == []


def test_commerce_failure_after_execute_gives_the_failed_sentence(db, shop, service):
    shop.force_write_status = 422
    outcome = submit(service, db, refund())
    assert outcome.kind == OutcomeKind.FAILED
    assert rows(db)[0].status == ActionStatus.FAILED
    assert audit_pairs(db)[-1] == ("executor", "EXECUTION_FAILED")
