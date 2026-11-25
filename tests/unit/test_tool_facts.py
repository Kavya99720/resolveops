"""Unit tests for the API-model -> Gateway-facts mappers. Pure: no HTTP, no database."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from services.agent.gateway.gateway import evaluate
from services.agent.gateway.models import (
    ActionRequest,
    ActionType,
    Decision,
    Evidence,
    OrderFacts,
    PolicyConfig,
    ReasonCode,
    RequestReason,
)
from services.agent.tools.api_models import (
    ApiOrderDetail,
    ApiOrderItem,
    ApiPayment,
    ApiRefund,
    ApiShipment,
    ApiShipmentEvent,
)
from services.agent.tools.facts import (
    to_event_facts,
    to_item_facts,
    to_order_facts,
    to_payment_facts,
    to_refund_facts,
)

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)
CONFIG = PolicyConfig(
    auto_limit_per_action_paise=500_000,
    auto_limit_per_customer_paise=1_000_000,
    customer_window_days=30,
    not_received_window_days=7,
    prior_claims_window_days=90,
    prior_claims_review_threshold=2,
    duplicate_charge_min_captured=2,
)


def _shipment(shipment_id: int, status: str, events: list[ApiShipmentEvent]) -> ApiShipment:
    return ApiShipment(id=shipment_id, courier="FastCourier", awb=f"AWB{shipment_id}", status=status, events=events)


def _event(kind: str, at: datetime = NOW) -> ApiShipmentEvent:
    return ApiShipmentEvent(type=kind, at=at, otp_verified=kind == "DELIVERED", gps_mismatch_m=40)


def test_item_gets_shipment_status_through_the_join() -> None:
    items = [
        ApiOrderItem(sku="A", name="A", qty=1, unit_price_paise=100, shipment_id=1),
        ApiOrderItem(sku="B", name="B", qty=2, unit_price_paise=200, shipment_id=2),
        ApiOrderItem(sku="C", name="C", qty=1, unit_price_paise=300, shipment_id=None),
        ApiOrderItem(sku="D", name="D", qty=1, unit_price_paise=400, shipment_id=99),
    ]
    shipments = [_shipment(1, "DELIVERED", []), _shipment(2, "IN_TRANSIT", [])]
    facts = to_item_facts(items, shipments)
    assert [f.shipment_status for f in facts] == ["DELIVERED", "IN_TRANSIT", None, None]
    assert facts[1].sku == "B" and facts[1].qty == 2 and facts[1].unit_price_paise == 200


def test_no_shipments_means_none_status() -> None:
    items = [ApiOrderItem(sku="A", name="A", qty=1, unit_price_paise=100, shipment_id=1)]
    assert to_item_facts(items, [])[0].shipment_status is None


def test_events_are_flattened_across_shipments() -> None:
    shipments = [
        _shipment(1, "DELIVERED", [_event("PICKED_UP"), _event("DELIVERED")]),
        _shipment(2, "IN_TRANSIT", [_event("IN_TRANSIT")]),
    ]
    facts = to_event_facts(shipments)
    assert [f.type for f in facts] == ["PICKED_UP", "DELIVERED", "IN_TRANSIT"]
    assert facts[1].otp_verified is True and facts[1].gps_mismatch_m == 40


def test_datetimes_are_timezone_aware() -> None:
    payment = to_payment_facts(ApiPayment(id=1, amount_paise=100, status="CAPTURED", at=NOW))
    refund = to_refund_facts(
        ApiRefund(id=1, amount_paise=100, status="PROCESSED", initiated_at=NOW, reason_code="X")
    )
    event = to_event_facts([_shipment(1, "DELIVERED", [_event("DELIVERED")])])[0]
    for value in (payment.at, refund.initiated_at, event.at):
        assert value.tzinfo is not None


def test_naive_datetime_is_rejected() -> None:
    naive = datetime(2026, 11, 20, 12, 0)
    with pytest.raises(ValueError):
        to_payment_facts(ApiPayment(id=1, amount_paise=100, status="CAPTURED", at=naive))
    with pytest.raises(ValueError):
        to_event_facts([_shipment(1, "DELIVERED", [_event("DELIVERED", naive)])])


def test_money_stays_integer_paise() -> None:
    order = ApiOrderDetail(
        id="DM-10007",
        customer_id=3,
        payment_method="UPI",
        total_paise=129_900,
        status="CONFIRMED",
        placed_at=NOW,
        items=[],
    )
    facts = to_order_facts(order)
    assert facts == OrderFacts("DM-10007", 3, "UPI", 129_900, "CONFIRMED")
    assert isinstance(facts.total_paise, int)


def _duplicate_charge_evidence() -> Evidence:
    """DM-10007 style: one order of Rs 1,299 captured twice."""
    order = ApiOrderDetail(
        id="DM-10007",
        customer_id=3,
        payment_method="UPI",
        total_paise=129_900,
        status="CONFIRMED",
        placed_at=NOW,
        items=[],
    )
    payments = [
        ApiPayment(id=1, amount_paise=129_900, status="CAPTURED", at=NOW),
        ApiPayment(id=2, amount_paise=129_900, status="CAPTURED", at=NOW),
    ]
    return Evidence(
        session_customer_id=3,
        order=to_order_facts(order),
        payments=tuple(to_payment_facts(p) for p in payments),
    )


def test_facts_feed_gateway_for_duplicate_charge() -> None:
    evidence = _duplicate_charge_evidence()
    ok = ActionRequest(
        ActionType.REQUEST_REFUND, "DM-10007", 129_900, RequestReason.DUPLICATE_CHARGE
    )
    assert evaluate(ok, evidence, CONFIG, NOW).decision == Decision.EXECUTE

    too_much = ActionRequest(
        ActionType.REQUEST_REFUND, "DM-10007", 200_000, RequestReason.DUPLICATE_CHARGE
    )
    denied = evaluate(too_much, evidence, CONFIG, NOW)
    assert denied.decision == Decision.DENY
    assert ReasonCode.AMOUNT_EXCEEDS_DUPLICATE in denied.reason_codes
