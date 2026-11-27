"""Tests for the Executor: a fake Commerce (MockTransport) and the SQLite agent DB."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timezone

import pytest
from fake_shop import (
    ORDER_ID,
    OTHER_ORDER_ID,
    Shop,
    make_commerce,
    make_db,
    refund_json,
)
from sqlalchemy.orm import Session

from services.agent.actions.executor import Executor, ticket_text
from services.agent.actions.outcome import OutcomeKind
from services.agent.db import repository as repo
from services.agent.db.models import ActionStatus
from services.agent.gateway.models import (
    ActionRequest,
    ActionType,
    Decision,
    GatewayDecision,
    ReasonCode,
)

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def shop() -> Shop:
    return Shop()


@pytest.fixture
def db() -> Iterator[Session]:
    yield from make_db()


@pytest.fixture
def executor(shop: Shop) -> Iterator[Executor]:
    commerce = make_commerce(shop)
    yield Executor(commerce, clock=lambda: NOW)
    commerce.close()


def queue(
    db: Session,
    action: ActionType = ActionType.REQUEST_REFUND,
    *,
    order_id: str = ORDER_ID,
    amount: int | None = 149900,
    reason: str | None = "NOT_RECEIVED",
    refund_id: int | None = None,
    customer_id: int = 1,
    decision: Decision = Decision.EXECUTE,
    details: dict | None = None,
):
    """Store a request the way the service does (EXECUTE -> EXECUTING)."""
    request = ActionRequest(action, order_id, amount, reason, refund_id)
    decided = GatewayDecision(decision, (ReasonCode.OK,), request.idempotency_key())
    record = repo.create_action_request(
        db,
        customer_id=customer_id,
        request=request,
        decision=decided,
        now=NOW,
        turn_id="t1",
        session_id="s1",
        details=details,
    )
    db.commit()
    return record


def events(db: Session) -> list[str]:
    return [row.event for row in repo.list_audit_by_session(db, "s1")]


# ---------- the three keyed writes ----------


def test_refund_is_written_with_the_actions_own_key(db, shop, executor):
    record = queue(db)
    outcome = executor.execute(db, record.id)
    (write,) = shop.writes_to("/refunds")
    assert write["key"] == record.idempotency_key
    assert write["body"] == {
        "order_id": ORDER_ID,
        "amount_paise": 149900,
        "reason_code": "NOT_RECEIVED",
    }
    assert record.status == ActionStatus.EXECUTED
    assert record.commerce_result["status"] == "INITIATED"
    assert record.execution_error is None
    assert outcome.kind == OutcomeKind.REFUND_INITIATED


def test_audit_row_is_written_with_the_result_and_the_links(db, shop, executor):
    record = queue(db)
    executor.execute(db, record.id)
    (row,) = repo.list_audit_by_session(db, "s1")
    assert (row.actor, row.event) == ("executor", "EXECUTION_SUCCEEDED")
    assert row.action_request_id == record.id
    assert (row.session_id, row.turn_id, row.customer_id) == ("s1", "t1", 1)
    assert row.payload["status"] == "INITIATED"
    assert row.payload["amount_paise"] == 149900


def test_reshipment_sends_the_stored_items_with_the_key(db, shop, executor):
    record = queue(
        db,
        ActionType.REQUEST_RESHIPMENT,
        details={"items": [["EAR-101", 1]]},
    )
    outcome = executor.execute(db, record.id)
    (write,) = shop.writes_to("/reshipments")
    assert write["key"] == record.idempotency_key
    assert write["body"] == {"order_id": ORDER_ID, "items": [{"sku": "EAR-101", "qty": 1}]}
    assert record.status == ActionStatus.EXECUTED
    assert outcome.kind == OutcomeKind.RESHIPMENT_CREATED


def test_reshipment_without_items_fails_and_writes_nothing(db, shop, executor):
    record = queue(db, ActionType.REQUEST_RESHIPMENT, details={})
    executor.execute(db, record.id)
    assert shop.writes == []
    assert (record.status, record.execution_error) == (ActionStatus.FAILED, "MISSING_ITEMS")


def test_courier_ticket_text_comes_from_the_template(db, shop, executor):
    record = queue(db, ActionType.CREATE_COURIER_TICKET, amount=None)
    outcome = executor.execute(db, record.id)
    (write,) = shop.writes_to("/courier-tickets")
    assert write["body"]["reason"] == ticket_text("NOT_RECEIVED")
    assert "NOT_RECEIVED" in write["body"]["reason"]
    assert write["key"] == record.idempotency_key
    assert outcome.kind == OutcomeKind.TICKET_CREATED


def test_escalation_makes_no_commerce_call(db, shop, executor):
    record = queue(db, ActionType.ESCALATE_TO_HUMAN, order_id=None, amount=None, reason=None)
    executor.execute(db, record.id)
    assert shop.paths == []
    assert record.status == ActionStatus.EXECUTED


# ---------- only EXECUTING rows run, and only once ----------


@pytest.mark.parametrize("decision", [Decision.NEEDS_APPROVAL, Decision.DENY])
def test_a_row_that_is_not_executing_is_not_run(db, shop, executor, decision):
    record = queue(db, decision=decision)
    executor.execute(db, record.id)
    assert shop.paths == []
    assert record.status != ActionStatus.EXECUTED


def test_executing_twice_writes_once(db, shop, executor):
    record = queue(db)
    first = executor.execute(db, record.id)
    second = executor.execute(db, record.id)
    assert len(shop.writes) == 1
    assert second.kind == first.kind


def test_unknown_id_raises(db, executor):
    with pytest.raises(LookupError):
        executor.execute(db, 12345)


# ---------- ownership is re-checked on fresh data ----------


def test_another_customers_order_is_refused_without_a_write(db, shop, executor):
    record = queue(db, order_id=OTHER_ORDER_ID)  # the order belongs to customer 2
    outcome = executor.execute(db, record.id)
    assert shop.writes == []
    assert (record.status, record.execution_error) == (ActionStatus.FAILED, "OWNERSHIP_RECHECK_FAILED")
    assert outcome.kind == OutcomeKind.FAILED
    assert "EXECUTION_FAILED" in events(db)


def test_a_missing_order_is_refused_without_a_write(db, shop, executor):
    record = queue(db, order_id="DM-99999")
    executor.execute(db, record.id)
    assert shop.writes == []
    assert record.execution_error == "OWNERSHIP_RECHECK_FAILED"


def test_retry_of_a_refund_not_in_the_owned_order_is_refused(db, shop, executor):
    shop.refunds = []  # refund 5 does not belong to this order
    record = queue(db, ActionType.RETRY_FAILED_REFUND, amount=49900, reason=None, refund_id=5)
    executor.execute(db, record.id)
    assert shop.writes == []
    assert (record.status, record.execution_error) == (ActionStatus.FAILED, "OWNERSHIP_RECHECK_FAILED")


def test_a_read_outage_during_the_recheck_leaves_the_row_executing(db, shop, executor):
    record = queue(db)
    shop.down = True
    outcome = executor.execute(db, record.id)
    assert shop.writes == []
    assert record.status == ActionStatus.EXECUTING
    assert outcome.kind == OutcomeKind.IN_PROGRESS
    assert "EXECUTION_UNKNOWN" in events(db)


# ---------- timeouts on keyed writes replay with the SAME key ----------


def test_a_timeout_before_the_write_is_retried_with_the_same_key(db, shop, executor):
    shop.fail_writes = 1
    record = queue(db)
    executor.execute(db, record.id)
    keys = [w["key"] for w in shop.writes_to("/refunds")]
    assert keys == [record.idempotency_key, record.idempotency_key]
    assert len(shop.refunds) == 1
    assert record.status == ActionStatus.EXECUTED


def test_a_lost_reply_does_not_make_a_second_refund(db, shop, executor):
    shop.lose_replies = 1  # applied by Commerce, but the answer never arrives
    record = queue(db)
    executor.execute(db, record.id)
    keys = {w["key"] for w in shop.writes_to("/refunds")}
    assert keys == {record.idempotency_key}
    assert len(shop.refunds) == 1
    assert record.status == ActionStatus.EXECUTED


def test_a_write_that_stays_unknown_leaves_executing_and_can_be_replayed(db, shop, executor):
    shop.fail_writes = 5
    record = queue(db)
    outcome = executor.execute(db, record.id)
    assert record.status == ActionStatus.EXECUTING
    assert record.execution_error == "RESULT_UNKNOWN"
    assert outcome.kind == OutcomeKind.IN_PROGRESS
    unknown = [r for r in repo.list_audit_by_session(db, "s1") if r.event == "EXECUTION_UNKNOWN"]
    assert unknown[0].payload["stage"] == "WRITE"

    shop.fail_writes = 0  # Commerce is back: replay the same row by hand
    replay = executor.execute(db, record.id)
    assert replay.kind == OutcomeKind.REFUND_INITIATED
    assert record.status == ActionStatus.EXECUTED
    assert record.execution_error is None
    assert {w["key"] for w in shop.writes_to("/refunds")} == {record.idempotency_key}
    assert len(shop.refunds) == 1


@pytest.mark.parametrize(
    ("status", "error"), [(409, "COMMERCE_CONFLICT"), (422, "COMMERCE_REJECTED"), (401, "COMMERCE_AUTH")]
)
def test_a_definite_refusal_from_commerce_is_failed(db, shop, executor, status, error):
    shop.force_write_status = status
    record = queue(db)
    outcome = executor.execute(db, record.id)
    assert (record.status, record.execution_error) == (ActionStatus.FAILED, error)
    assert outcome.kind == OutcomeKind.FAILED
    assert len(shop.writes) == 1  # never retried


# ---------- retry_refund has no key ----------


def queue_retry(db: Session):
    return queue(db, ActionType.RETRY_FAILED_REFUND, amount=49900, reason=None, refund_id=5)


def retry_calls(shop: Shop) -> list[dict]:
    return [w for w in shop.writes if w["path"].endswith("/retry")]


def test_retry_runs_once_for_a_failed_refund(db, shop, executor):
    shop.refunds = [refund_json(5, "FAILED")]
    record = queue_retry(db)
    outcome = executor.execute(db, record.id)
    assert len(retry_calls(shop)) == 1
    assert record.status == ActionStatus.EXECUTED
    assert record.commerce_result["status"] == "INITIATED"
    assert outcome.kind == OutcomeKind.REFUND_INITIATED


@pytest.mark.parametrize("status", ["INITIATED", "PROCESSED"])
def test_retry_is_skipped_when_the_refund_is_no_longer_failed(db, shop, executor, status):
    shop.refunds = [refund_json(5, status)]
    record = queue_retry(db)
    outcome = executor.execute(db, record.id)
    assert shop.writes == []
    assert record.status == ActionStatus.EXECUTED
    assert record.commerce_result["skipped"] == "NOT_FAILED"
    assert "EXECUTION_SKIPPED" in events(db)
    assert outcome.kind == (
        OutcomeKind.REFUND_PROCESSED if status == "PROCESSED" else OutcomeKind.REFUND_INITIATED
    )


def test_unknown_retry_is_never_repeated_and_the_refund_is_read_again(db, shop, executor):
    shop.refunds = [refund_json(5, "FAILED")]
    shop.lose_replies = 1  # Commerce applied the retry, the reply was lost
    record = queue_retry(db)
    executor.execute(db, record.id)
    assert len(retry_calls(shop)) == 1  # no second POST
    assert record.status == ActionStatus.EXECUTED
    assert record.commerce_result["recovered"] is True


def test_unknown_retry_that_did_not_happen_is_failed(db, shop, executor):
    shop.refunds = [refund_json(5, "FAILED")]
    shop.fail_writes = 1  # the retry never reached Commerce
    record = queue_retry(db)
    executor.execute(db, record.id)
    assert len(retry_calls(shop)) == 1
    assert (record.status, record.execution_error) == (ActionStatus.FAILED, "RETRY_NOT_APPLIED")


def test_unknown_retry_with_a_failed_reread_stays_executing(db, shop, executor):
    shop.refunds = [refund_json(5, "FAILED")]
    shop.fail_writes = 1
    shop.down_after_write = True  # the re-read fails too
    record = queue_retry(db)
    executor.execute(db, record.id)
    assert len(retry_calls(shop)) == 1
    assert record.status == ActionStatus.EXECUTING
    unknown = [r for r in repo.list_audit_by_session(db, "s1") if r.event == "EXECUTION_UNKNOWN"]
    assert unknown[0].payload["stage"] == "RETRY_REREAD"
