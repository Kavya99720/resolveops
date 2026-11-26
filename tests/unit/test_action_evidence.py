"""Tests for the evidence builder: a fake Commerce (MockTransport) and the SQLite agent DB.

No server, no Postgres. The "shop" below answers requests by path and records them,
so the tests can check what was read (and what was NOT read).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from services.agent.actions.evidence import EvidenceBuilder
from services.agent.db import repository as repo
from services.agent.db.base import Base
from services.agent.db.models import ActionStatus
from services.agent.gateway.gateway import evaluate
from services.agent.gateway.models import (
    ActionRequest,
    ActionType,
    Decision,
    Evidence,
    GatewayDecision,
    ReasonCode,
    RequestReason,
)
from services.agent.settings import AgentSettings
from services.agent.tools.commerce_client import CommerceClient, CommerceUnavailable

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
ORDER_ID = "DM-10001"


# ---------- a fake Commerce ----------


def order_json(order_id: str = ORDER_ID, customer_id: int = 1) -> dict:
    """One delivered order with one item carried by shipment 1."""
    return {
        "id": order_id,
        "customer_id": customer_id,
        "payment_method": "UPI",
        "total_paise": 149900,
        "status": "DELIVERED",
        "placed_at": "2026-11-10T09:00:00+00:00",
        "items": [
            {
                "sku": "EAR-101",
                "name": "Wireless Earbuds",
                "qty": 1,
                "unit_price_paise": 149900,
                "shipment_id": 1,
            }
        ],
    }


SHIPMENT = {
    "id": 1,
    "courier": "SwiftKart Logistics",
    "awb": "DMX0000001",
    "status": "DELIVERED",
    "promised_date": "2026-11-18",
    "events": [
        {
            "type": "DELIVERED",
            "at": "2026-11-18T10:00:00+00:00",
            "location": "Customer address",
            "otp_verified": False,
            "gps_mismatch_m": 120,
            "note": None,
        }
    ],
}
PAYMENT = {"id": 1, "amount_paise": 149900, "status": "CAPTURED", "at": "2026-11-10T09:01:00+00:00"}


class Shop:
    """A fake Commerce API. Serves JSON by path and records every path it was asked for."""

    def __init__(self) -> None:
        self.orders = {ORDER_ID: order_json(), "DM-20001": order_json("DM-20001", customer_id=2)}
        self.payments = [PAYMENT]
        self.refunds: list[dict] = []
        self.shipments = [SHIPMENT]
        self.paths: list[str] = []
        self.down = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.paths.append(path)
        if self.down:
            return httpx.Response(503)
        parts = path.strip("/").split("/")  # ["orders", "DM-10001", "payments"]
        order = self.orders.get(parts[1]) if len(parts) >= 2 else None
        if order is None:
            return httpx.Response(404)
        if len(parts) == 2:
            return httpx.Response(200, json=order)
        data = {"payments": self.payments, "refunds": self.refunds, "shipments": self.shipments}
        return httpx.Response(200, json=data[parts[2]])


@pytest.fixture
def shop() -> Shop:
    return Shop()


@pytest.fixture
def commerce(shop: Shop) -> Iterator[CommerceClient]:
    settings = AgentSettings(commerce_base_url="http://commerce.test", commerce_api_key="k")
    client = CommerceClient(settings, transport=httpx.MockTransport(shop), sleep=lambda _s: None)
    yield client
    client.close()


@pytest.fixture
def db() -> Iterator[Session]:
    """A fresh in-memory agent database ("agent" schema dropped for SQLite)."""
    engine = create_engine("sqlite://").execution_options(schema_translate_map={"agent": None})
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield session


@pytest.fixture
def builder(commerce, cfg) -> EvidenceBuilder:
    return EvidenceBuilder(commerce, cfg, clock=lambda: NOW)


def store(
    db: Session,
    order_id: str,
    amount: int,
    *,
    customer_id: int = 1,
    reason: str | None = "NOT_RECEIVED",
    decision: Decision = Decision.EXECUTE,
    days_ago: int = 1,
    action_type: ActionType = ActionType.REQUEST_REFUND,
):
    """Store a request in the agent DB. An EXECUTE decision is moved on to EXECUTED."""
    request = ActionRequest(action_type, order_id, amount, reason)
    decided = GatewayDecision(decision, (ReasonCode.OK,), request.idempotency_key())
    record = repo.create_action_request(
        db,
        customer_id=customer_id,
        request=request,
        decision=decided,
        now=NOW - timedelta(days=days_ago),
    )
    if record.status == ActionStatus.EXECUTING:
        repo.set_status(db, record, ActionStatus.EXECUTED, NOW)
    return record


# ---------- fresh reads ----------


def test_evidence_is_built_from_commerce_reads(builder, db):
    evidence = builder.build(db, 1, ORDER_ID)
    assert evidence.session_customer_id == 1
    assert evidence.order.id == ORDER_ID and evidence.order.total_paise == 149900
    assert [(i.sku, i.shipment_status) for i in evidence.items] == [("EAR-101", "DELIVERED")]
    assert [(p.amount_paise, p.status) for p in evidence.payments] == [(149900, "CAPTURED")]
    assert evidence.refunds == ()
    assert [(e.type, e.gps_mismatch_m) for e in evidence.shipment_events] == [("DELIVERED", 120)]
    assert evidence.auto_executed_refund_total_30d_paise == 0
    assert evidence.prior_not_received_claims_90d == 0
    assert evidence.existing_idempotency_keys == frozenset()


def test_every_build_reads_commerce_again(builder, shop, db):
    assert builder.build(db, 1, ORDER_ID).refunds == ()
    shop.refunds = [
        {
            "id": 7,
            "payment_id": 1,
            "amount_paise": 49900,
            "status": "FAILED",
            "rrn": None,
            "initiated_at": "2026-11-19T09:00:00+00:00",
            "processed_at": None,
            "reason_code": "NOT_RECEIVED",
        }
    ]
    evidence = builder.build(db, 1, ORDER_ID)
    assert [(r.id, r.status) for r in evidence.refunds] == [(7, "FAILED")]
    assert shop.paths.count(f"/orders/{ORDER_ID}") == 2  # nothing was cached


def test_order_id_is_cleaned_before_reading(builder, db):
    assert builder.build(db, 1, " dm-10001 ").order.id == ORDER_ID


def test_customer_id_in_the_evidence_is_the_one_passed_in(builder, db):
    assert builder.build(db, 1, ORDER_ID).session_customer_id == 1


def test_commerce_outage_is_not_swallowed(builder, shop, db):
    shop.down = True
    with pytest.raises(CommerceUnavailable):
        builder.build(db, 1, ORDER_ID)


# ---------- not found: no facts, no leak ----------


def test_other_customers_missing_and_bad_orders_give_the_same_empty_evidence(builder, shop, db):
    foreign = builder.build(db, 1, "DM-20001")  # exists, belongs to customer 2
    missing = builder.build(db, 1, "DM-99999")
    bad_format = builder.build(db, 1, "../etc/passwd")
    empty = Evidence(session_customer_id=1, order=None)
    assert foreign == missing == bad_format == empty


def test_other_customers_order_reads_nothing_beyond_the_order(builder, shop, db):
    builder.build(db, 1, "DM-20001")
    assert shop.paths == ["/orders/DM-20001"]  # no payments, refunds or shipments


def test_bad_order_id_makes_no_request_at_all(builder, shop, db):
    builder.build(db, 1, "not an order")
    assert shop.paths == []


def test_other_customers_history_is_not_returned_for_their_order(builder, db):
    store(db, "DM-20001", 64900, customer_id=2)
    evidence = builder.build(db, 1, "DM-20001")
    assert evidence.existing_idempotency_keys == frozenset()
    assert evidence.auto_executed_refund_total_30d_paise == 0


def test_gateway_answers_order_not_found_on_empty_evidence(builder, cfg, db):
    evidence = builder.build(db, 1, "DM-20001")
    request = ActionRequest(ActionType.REQUEST_REFUND, "DM-20001", 64900, "NOT_RECEIVED")
    decision = evaluate(request, evidence, cfg, NOW)
    assert decision.decision == Decision.DENY
    assert decision.reason_codes == (ReasonCode.ORDER_NOT_FOUND,)


# ---------- history from the agent DB ----------


def test_history_counts_use_the_policy_windows(builder, db):
    store(db, "DM-10002", 100000, days_ago=1)  # 30d total and a claim
    store(db, "DM-10003", 50000, days_ago=31, reason="DUPLICATE_CHARGE")  # outside 30 days
    store(db, "DM-10004", 70000, days_ago=89)  # a claim, outside 30 days
    store(db, "DM-10005", 70000, days_ago=91)  # outside 90 days
    store(db, "DM-10006", 70000, customer_id=2)  # someone else
    evidence = builder.build(db, 1, ORDER_ID)
    assert evidence.auto_executed_refund_total_30d_paise == 100000
    assert evidence.prior_not_received_claims_90d == 2


def test_windows_come_from_the_policy_config(commerce, cfg, db):
    short = replace(cfg, customer_window_days=10, prior_claims_window_days=5)
    store(db, "DM-10002", 100000, days_ago=1)
    store(db, "DM-10004", 70000, days_ago=8)
    evidence = EvidenceBuilder(commerce, short, clock=lambda: NOW).build(db, 1, ORDER_ID)
    assert evidence.auto_executed_refund_total_30d_paise == 170000  # both inside 10 days
    assert evidence.prior_not_received_claims_90d == 1  # only one inside 5 days


def test_total_includes_reshipments_by_goods_value(builder, db):
    store(db, "DM-10002", 30000, action_type=ActionType.REQUEST_RESHIPMENT)
    store(db, "DM-10003", 20000, reason=None, action_type=ActionType.RETRY_FAILED_REFUND)
    assert builder.build(db, 1, ORDER_ID).auto_executed_refund_total_30d_paise == 50000


def test_clock_is_injected(commerce, cfg, db):
    store(db, "DM-10002", 100000, days_ago=1)
    later = NOW + timedelta(days=40)  # the refund is now older than 30 days
    evidence = EvidenceBuilder(commerce, cfg, clock=lambda: later).build(db, 1, ORDER_ID)
    assert evidence.auto_executed_refund_total_30d_paise == 0


def test_active_keys_for_the_order_are_included_but_denied_ones_are_not(builder, db):
    live = store(db, ORDER_ID, 149900, decision=Decision.NEEDS_APPROVAL)
    store(db, ORDER_ID, 5000, decision=Decision.DENY)
    store(db, "DM-10002", 149900)  # another order
    assert builder.build(db, 1, ORDER_ID).existing_idempotency_keys == {live.idempotency_key}


def test_active_remedies_are_filled_from_the_agent_db(builder, db):
    store(db, ORDER_ID, 149900, decision=Decision.NEEDS_APPROVAL)
    store(db, ORDER_ID, 149900, reason="OTHER", action_type=ActionType.REQUEST_RESHIPMENT)
    store(db, ORDER_ID, 5000, decision=Decision.DENY)  # not active
    store(db, "DM-10002", 149900)  # another order
    evidence = builder.build(db, 1, ORDER_ID)
    assert evidence.active_remedies == (
        ("REQUEST_REFUND", "NOT_RECEIVED"),
        ("REQUEST_RESHIPMENT", "OTHER"),
    )


def test_active_remedies_exclude_the_requests_own_id(builder, db):
    pending = store(db, ORDER_ID, 149900, decision=Decision.NEEDS_APPROVAL)
    store(db, ORDER_ID, 149900, reason="OTHER", action_type=ActionType.REQUEST_RESHIPMENT)
    evidence = builder.build(db, 1, ORDER_ID, exclude_action_id=pending.id)
    assert evidence.active_remedies == (("REQUEST_RESHIPMENT", "OTHER"),)


# ---------- exclude_action_id (re-check on approval) ----------


def test_without_exclusion_a_pending_request_collides_with_itself(builder, cfg, db):
    pending = store(db, ORDER_ID, 149900, decision=Decision.NEEDS_APPROVAL)
    evidence = builder.build(db, 1, ORDER_ID)
    request = ActionRequest(ActionType.REQUEST_REFUND, ORDER_ID, 149900, "NOT_RECEIVED")
    assert pending.idempotency_key in evidence.existing_idempotency_keys
    assert evidence.prior_not_received_claims_90d == 1
    assert evaluate(request, evidence, cfg, NOW).reason_codes == (ReasonCode.DUPLICATE_ACTION,)


def test_exclusion_removes_its_own_key_and_claim(builder, cfg, db):
    pending = store(db, ORDER_ID, 149900, decision=Decision.NEEDS_APPROVAL)
    evidence = builder.build(db, 1, ORDER_ID, exclude_action_id=pending.id)
    request = ActionRequest(ActionType.REQUEST_REFUND, ORDER_ID, 149900, RequestReason.NOT_RECEIVED)
    assert evidence.existing_idempotency_keys == frozenset()
    assert evidence.prior_not_received_claims_90d == 0
    reasons = evaluate(request, evidence, cfg, NOW).reason_codes
    assert ReasonCode.DUPLICATE_ACTION not in reasons
    assert ReasonCode.PRIOR_CLAIMS not in reasons


def test_exclusion_keeps_other_requests_in_the_history(builder, db):
    pending = store(db, ORDER_ID, 149900, decision=Decision.NEEDS_APPROVAL)
    other = store(db, "DM-10002", 100000)  # an executed claim on another order
    evidence = builder.build(db, 1, ORDER_ID, exclude_action_id=pending.id)
    assert evidence.prior_not_received_claims_90d == 1
    assert evidence.auto_executed_refund_total_30d_paise == 100000
    assert other.id != pending.id
